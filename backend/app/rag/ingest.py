"""Docling parsing + structure-aware chunking of HDB policy docs into
indexable text. See app/rag/index.py for what happens to these chunks next."""

from __future__ import annotations

import re
from pathlib import Path

CHUNK_SIZE = 800
MIN_CHUNK_CONTENT_CHARS = 40  # skip chunks that are mostly whitespace/layout noise


def _normalize_whitespace(text: str) -> str:
    """Docling's markdown export for these pages is mostly blank layout padding
    (e.g. one real HDB page was 674K chars of which only ~15K were words) -
    collapse it so chunking operates on actual content."""
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n[ \t]*\n(?:[ \t]*\n)+", "\n\n", text)
    return text.strip()


# Docling preserves each HDB page's left-nav sidebar as a literal markdown
# link list at the top of the export; it's identical boilerplate across most
# of the 10 docs, so it adds no retrievable content and just pollutes
# matches with shared vocabulary (confirmed empirically: at this threshold,
# every chunk this flags is 100% nav links with no unique prose lost).
_NAV_LINE_RE = re.compile(r"^\s*-\s*\[[^\]]*\]\(https?://\S+\)\s*$")
_NAV_CHUNK_RATIO = 0.6


def _is_nav_boilerplate(chunk: str) -> bool:
    lines = [ln for ln in chunk.split("\n") if ln.strip()]
    if not lines:
        return False
    nav_lines = sum(1 for ln in lines if _NAV_LINE_RE.match(ln))
    return nav_lines / len(lines) >= _NAV_CHUNK_RATIO


# Docling renders some of these pages' wide eligibility/criteria tables with
# markdown separator rows hundreds of characters long - at CHUNK_SIZE=800,
# a run of those separators alone fills multiple whole chunks with nothing
# but dashes (confirmed: ~23% of the pre-filter corpus). Flag only near-pure
# runs (>=0.95) - a table's real header/label text can itself sit next to a
# long separator and still read as mostly "-", so a looser threshold risked
# dropping the few words of unique content those chunks carry.
_DASH_RUN_RE = re.compile(r"-{5,}")
_DASH_CHUNK_RATIO = 0.95


def _is_separator_noise(chunk: str) -> bool:
    non_ws = re.sub(r"\s", "", chunk)
    if not non_ws:
        return False
    dash_chars = sum(len(m.group()) for m in _DASH_RUN_RE.finditer(non_ws))
    return dash_chars / len(non_ws) >= _DASH_CHUNK_RATIO


def _split_table_rows(table_lines: list[str], chunk_size: int) -> list[str]:
    """Pack a markdown table's header + data rows into chunks by whole row,
    never slicing through one. These tables can run tens of thousands of
    characters across just a dozen rows (one eligibility table measured at
    27K chars / 13 rows - Docling pads the separator row to the widest
    cell), so treating the whole table as one atomic unit isn't safe either;
    row-by-row packing is. Docling's own separator row is dropped (it can
    itself run hundreds of chars and carries no content) in favour of a
    short one, generated from the header's column count."""
    if len(table_lines) < 2:
        return [l for l in ("\n".join(table_lines),) if l.strip()]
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
    """Split normalized markdown into logical blocks - headings, paragraphs,
    and table row-groups - each tagged with the heading that governs it, so
    a chunk built from deep in a table or section isn't orphaned from what
    it's actually about."""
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
    """Structure-aware chunking: pack headings/paragraphs by character count
    like before, but never slice through a markdown table - tables are
    chunked by whole row instead (see _split_table_rows). A fixed character
    window doesn't know a table from prose, so at CHUNK_SIZE=800 it used to
    cut tables into arbitrary fragments - sometimes losing the one row with
    the fact a query actually needed, sometimes producing nothing but a
    table's separator dashes (the _is_nav_boilerplate/_is_separator_noise
    filters below are kept as a defensive backstop, but should now rarely
    fire since nothing is being sliced mid-structure anymore)."""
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
