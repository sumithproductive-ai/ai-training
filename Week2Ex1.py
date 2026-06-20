#!/usr/bin/env python3
"""Extract structured data from an unstructured document using Anthropic Claude.

Supports HTML, Markdown, and plain text input. The file type is detected from
the extension. HTML is converted to Markdown first so structure (headings,
lists, links, tables) is preserved instead of being flattened. The model is
forced to return data that conforms to a user-supplied JSON schema by passing
the schema as a tool's `input_schema` and using `tool_choice` to require the
tool call.

Install:
    pip install anthropic markdownify

Usage:
    export ANTHROPIC_API_KEY=...
    python extract.py path/to/doc.html path/to/schema.json
    python extract.py page.html '{"type":"object","properties":{...}}'
    python extract.py notes.md schema.json -o out.json --model claude-sonnet-4-6
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from anthropic import Anthropic
from markdownify import markdownify


HTML_EXTS = {".html", ".htm", ".xhtml"}
MARKDOWN_EXTS = {".md", ".markdown", ".mdown", ".mkd"}

DEFAULT_MODEL = "claude-sonnet-4-6"

SYSTEM_PROMPT = (
    "You extract structured data from unstructured documents. "
    "Read the document carefully and pull out every piece of information that "
    "fits the schema of the `record_extracted_data` tool. Use only facts "
    "explicitly supported by the document — do not invent, infer, or hallucinate "
    "values. If a field is optional and not present, omit it; if a required "
    "field is missing, use null. Always respond by calling the tool."
)


def detect_kind(path: Path) -> str:
    """Return 'html', 'markdown', or 'text' based on the file extension."""
    ext = path.suffix.lower()
    if ext in HTML_EXTS:
        return "html"
    if ext in MARKDOWN_EXTS:
        return "markdown"
    return "text"


def html_to_markdown(html: str) -> str:
    """Convert HTML to Markdown, keeping as much structure as possible."""
    md = markdownify(
        html,
        heading_style="ATX",      # use # headings
        bullets="-",              # consistent bullets
        strip=["script", "style"], # drop noise
        code_language="",         # don't guess fenced-code languages
    )
    # Trim trailing whitespace on each line and collapse runs of blank lines.
    lines = [line.rstrip() for line in md.splitlines()]
    out: list[str] = []
    blank = 0
    for line in lines:
        if line == "":
            blank += 1
            if blank <= 2:
                out.append(line)
        else:
            blank = 0
            out.append(line)
    return "\n".join(out).strip() + "\n"


def load_document(path: Path) -> tuple[str, str]:
    """Read the document and normalise it to Markdown or plain text.

    Returns (kind, content) where kind is the detected input type and content
    is what we'll hand to the model.
    """
    kind = detect_kind(path)
    raw = path.read_text(encoding="utf-8", errors="replace")
    content = html_to_markdown(raw) if kind == "html" else raw
    return kind, content


def load_schema(schema_arg: str) -> dict[str, Any]:
    """Load a JSON schema from a file path or an inline JSON string."""
    p = Path(schema_arg)
    if p.is_file():
        text = p.read_text(encoding="utf-8")
    else:
        text = schema_arg
    schema = json.loads(text)
    if not isinstance(schema, dict):
        raise ValueError("Schema must be a JSON object.")
    if schema.get("type") != "object":
        raise ValueError(
            "Top-level schema type must be 'object' so it can serve as a "
            "tool input_schema."
        )
    return schema


def extract(
    content: str,
    schema: dict[str, Any],
    model: str,
    api_key: str | None = None,
    max_tokens: int = 4096,
) -> dict[str, Any]:
    """Call Claude with the schema as a tool and return the extracted dict."""
    client = Anthropic(api_key=api_key) if api_key else Anthropic()

    tool = {
        "name": "record_extracted_data",
        "description": (
            "Record the data extracted from the document. Populate every field "
            "you can find evidence for in the source text."
        ),
        "input_schema": schema,
    }

    user_message = (
        "Extract data from the document below according to the schema of the "
        "`record_extracted_data` tool, then call the tool with your result.\n\n"
        "<document>\n"
        f"{content}\n"
        "</document>"
    )

    response = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        system=SYSTEM_PROMPT,
        tools=[tool],
        tool_choice={"type": "tool", "name": "record_extracted_data"},
        messages=[{"role": "user", "content": user_message}],
    )

    for block in response.content:
        if getattr(block, "type", None) == "tool_use" and block.name == "record_extracted_data":
            # block.input is already a dict matching the schema.
            return block.input  # type: ignore[return-value]

    raise RuntimeError(
        "Model did not return a tool_use block. Stop reason: "
        f"{response.stop_reason!r}."
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Extract structured data from an HTML, Markdown, or plain-text "
            "document using Anthropic Claude."
        )
    )
    parser.add_argument("input", help="Path to the input document.")
    parser.add_argument(
        "schema",
        help="Path to a JSON schema file, or an inline JSON schema string.",
    )
    parser.add_argument(
        "-o", "--output",
        help="Write extracted JSON to this path (default: stdout).",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Anthropic model to use (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="Anthropic API key (defaults to the ANTHROPIC_API_KEY env var).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=4096,
        help="Maximum tokens in the model's response (default: 4096).",
    )
    parser.add_argument(
        "--show-markdown",
        action="store_true",
        help="Print the HTML→Markdown conversion to stderr for inspection.",
    )
    args = parser.parse_args(argv)

    in_path = Path(args.input)
    if not in_path.is_file():
        print(f"Input file not found: {in_path}", file=sys.stderr)
        return 1

    try:
        schema = load_schema(args.schema)
    except (json.JSONDecodeError, ValueError) as e:
        print(f"Failed to load schema: {e}", file=sys.stderr)
        return 1

    kind, content = load_document(in_path)
    if args.show_markdown and kind == "html":
        print("---- converted markdown ----", file=sys.stderr)
        print(content, file=sys.stderr)
        print("---- end ----", file=sys.stderr)

    try:
        data = extract(
            content=content,
            schema=schema,
            model=args.model,
            api_key=args.api_key,
            max_tokens=args.max_tokens,
        )
    except Exception as e:
        print(f"Extraction failed: {e}", file=sys.stderr)
        return 1

    out_json = json.dumps(data, indent=2, ensure_ascii=False)
    if args.output:
        Path(args.output).write_text(out_json + "\n", encoding="utf-8")
    else:
        print(out_json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
