"""Docling parsing + structure-aware chunking of HDB policy docs into
indexable text. See app/rag/index.py for what happens to these chunks next."""

from __future__ import annotations

import re
from pathlib import Path

CHUNK_SIZE = 800
MIN_CHUNK_CONTENT_CHARS = 40  # skip chunks that are mostly whitespace/layout noise


def _normalize_whitespace(text: str) -> str:
    """Collapses Docling's markdown export, which is mostly blank layout padding."""
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n[ \t]*\n(?:[ \t]*\n)+", "\n\n", text)
    return text.strip()


# Flags Docling's left-nav link list, which is boilerplate repeated across docs.
_NAV_LINE_RE = re.compile(r"^\s*-\s*\[[^\]]*\]\(https?://\S+\)\s*$")
_NAV_CHUNK_RATIO = 0.6


def _is_nav_boilerplate(chunk: str) -> bool:
    lines = [ln for ln in chunk.split("\n") if ln.strip()]
    if not lines:
        return False
    nav_lines = sum(1 for ln in lines if _NAV_LINE_RE.match(ln))
    return nav_lines / len(lines) >= _NAV_CHUNK_RATIO


# Flags chunks that are almost entirely table-separator dashes, not content.
_DASH_RUN_RE = re.compile(r"-{5,}")
_DASH_CHUNK_RATIO = 0.95


def _is_separator_noise(chunk: str) -> bool:
    non_ws = re.sub(r"\s", "", chunk)
    if not non_ws:
        return False
    dash_chars = sum(len(m.group()) for m in _DASH_RUN_RE.finditer(non_ws))
    return dash_chars / len(non_ws) >= _DASH_CHUNK_RATIO


def _split_table_rows(table_lines: list[str], chunk_size: int) -> list[str]:
    """Packs a table's rows into chunks without ever splitting a row.
    Docling's own separator row is dropped and rebuilt short."""
    if len(table_lines) < 2:
        return [line for line in ("\n".join(table_lines),) if line.strip()]
    header = table_lines[0]
    n_cols = max(header.count("|") - 1, 1)
    separator = "|" + "|".join(["---"] * n_cols) + "|"
    data_rows = table_lines[2:]

    chunks = []
    current_rows: list[str] = []
    base_len = len(header) + len(separator)
    current_len = base_len
    for row in data_rows:
        if current_rows and current_len + len(row) > chunk_size:
            chunks.append("\n".join([header, separator] + current_rows))
            current_rows = []
            current_len = base_len
        current_rows.append(row)
        current_len += len(row)
    if current_rows:
        chunks.append("\n".join([header, separator] + current_rows))
    return chunks


def _split_into_blocks(text: str) -> list[dict]:
    """Splits markdown into headings, paragraphs, and table row-groups,
    each tagged with its governing heading."""
    lines = text.split("\n")
    blocks: list[dict] = []
    current_heading = ""
    paragraph_lines: list[str] = []
    i = 0

    def flush_paragraph():
        nonlocal paragraph_lines
        if paragraph_lines:
            content = "\n".join(paragraph_lines).strip()
            if content:
                blocks.append({"heading": current_heading, "text": content})
            paragraph_lines = []

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if stripped.startswith("|"):
            flush_paragraph()
            start = i
            while i < len(lines) and lines[i].strip().startswith("|"):
                i += 1
            for table_chunk in _split_table_rows(lines[start:i], CHUNK_SIZE):
                blocks.append({"heading": current_heading, "text": table_chunk, "is_table": True})
            continue

        if stripped.startswith("#"):
            flush_paragraph()
            current_heading = stripped.lstrip("#").strip()
            blocks.append({"heading": current_heading, "text": line})
            i += 1
            continue

        if stripped == "":
            flush_paragraph()
            i += 1
            continue

        paragraph_lines.append(line)
        i += 1

    flush_paragraph()
    return blocks


def _chunk_text(text: str, chunk_size: int = CHUNK_SIZE) -> list[str]:
    """Packs headings/paragraphs by character count, but never slices
    through a table - tables are chunked by whole row instead."""
    text = _normalize_whitespace(text)
    if not text:
        return []

    blocks = _split_into_blocks(text)
    chunks: list[str] = []
    current_parts: list[str] = []
    current_len = 0
    current_heading: str | None = None

    def heading_prefix(heading: str, body: str) -> str:
        if heading and heading != current_heading and not body.lstrip().startswith("#"):
            return f"[{heading}]\n"
        return ""

    def flush():
        nonlocal current_parts, current_len, current_heading
        if current_parts:
            chunks.append("\n\n".join(current_parts).strip())
        current_parts = []
        current_len = 0
        current_heading = None

    for block in blocks:
        body = block["text"]
        heading = block["heading"]

        if block.get("is_table"):
            # table row-groups are already sized for chunk_size - stand alone
            flush()
            current_parts = [heading_prefix(heading, body) + body]
            current_heading = heading
            flush()
            continue

        prefix = heading_prefix(heading, body)
        piece = prefix + body
        if current_parts and current_len + len(piece) > chunk_size:
            flush()
            piece = heading_prefix(heading, body) + body

        current_parts.append(piece)
        current_len += len(piece)
        current_heading = heading

    flush()

    return [
        c for c in chunks
        if len(re.sub(r"\s", "", c)) >= MIN_CHUNK_CONTENT_CHARS
        and not _is_nav_boilerplate(c)
        and not _is_separator_noise(c)
    ]


def _parse_doc(path: Path) -> str:
    """Parse a single HTML/PDF doc with Docling, return markdown (tables preserved)."""
    from docling.document_converter import DocumentConverter

    converter = DocumentConverter()
    result = converter.convert(str(path))
    return result.document.export_to_markdown()
