"""Structure-aware Markdown chunking and fixed-window baseline chunker."""

from __future__ import annotations

import re
from dataclasses import dataclass

from cite_rag.models import ChunkRecord

_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*#*\s*$")
_FENCE_RE = re.compile(r"^\s*```")
_WORD_SPAN_RE = re.compile(r"\S+")


def slugify_section(text: str) -> str:
    """Convert a heading string into a clean citation-safe slug."""
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "-", text.strip().lower()).strip("-")
    return cleaned[:48] or "overview"


@dataclass(slots=True)
class _SectionBlock:
    section: str
    heading_path: str
    text: str
    char_start: int
    char_end: int


def _split_word_windows(
    text: str,
    base_offset: int,
    max_words: int,
    overlap_words: int,
) -> list[tuple[str, int, int, int]]:
    """Split text on strict word boundaries with configurable word overlap.

    Returns tuples of (chunk_text, char_start, char_end, word_count).
    """
    matches = list(_WORD_SPAN_RE.finditer(text))
    if not matches:
        return []
    if len(matches) <= max_words:
        start = matches[0].start()
        end = matches[-1].end()
        return [(text[start:end].strip(), base_offset + start, base_offset + end, len(matches))]

    step = max(1, max_words - min(overlap_words, max_words - 1))
    windows: list[tuple[str, int, int, int]] = []
    idx = 0
    total = len(matches)
    while idx < total:
        end_idx = min(total, idx + max_words)
        c_start = matches[idx].start()
        c_end = matches[end_idx - 1].end()
        snippet = text[c_start:c_end].strip()
        if snippet:
            windows.append((snippet, base_offset + c_start, base_offset + c_end, end_idx - idx))
        if end_idx >= total:
            break
        idx += step
    return windows


def _extract_markdown_sections(content: str, doc_title: str) -> list[_SectionBlock]:
    """Parse Markdown into logical sections preserving heading hierarchy and char offsets."""
    lines = content.splitlines(keepends=True)
    sections: list[_SectionBlock] = []
    heading_stack: list[tuple[int, str]] = []

    current_lines: list[str] = []
    current_start = 0
    cursor = 0
    in_fence = False

    def flush(end_pos: int) -> None:
        raw = "".join(current_lines)
        stripped = raw.strip()
        if not stripped:
            return
        leading_ws = len(raw) - len(raw.lstrip())
        trailing_ws = len(raw) - len(raw.rstrip())
        c_start = current_start + leading_ws
        c_end = max(c_start, end_pos - trailing_ws)
        if heading_stack:
            path_parts = [h[1] for h in heading_stack]
            # Avoid duplicating the doc title if H1 equals title
            if path_parts[0].lower() != doc_title.lower():
                full_path = " > ".join([doc_title, *path_parts])
            else:
                full_path = " > ".join(path_parts)
            # Use the deepest heading (or H2 if H1 is the only heading) for the section slug
            section_slug = slugify_section(heading_stack[-1][1])
            if len(heading_stack) == 1 and heading_stack[0][0] == 1:
                section_slug = "overview"
        else:
            full_path = doc_title
            section_slug = "overview"
        sections.append(
            _SectionBlock(
                section=section_slug,
                heading_path=full_path,
                text=stripped,
                char_start=c_start,
                char_end=c_end,
            )
        )

    for line in lines:
        line_len = len(line)
        if _FENCE_RE.match(line):
            in_fence = not in_fence
            current_lines.append(line)
            cursor += line_len
            continue

        if not in_fence:
            heading_match = _HEADING_RE.match(line)
            if heading_match:
                flush(cursor)
                level = len(heading_match.group(1))
                title = heading_match.group(2).strip()
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, title))
                current_lines = [line]
                current_start = cursor
                cursor += line_len
                continue

        current_lines.append(line)
        cursor += line_len

    flush(cursor)
    return sections


def _split_section_preserving_blocks(
    block: _SectionBlock,
    max_words: int,
    overlap_words: int,
) -> list[tuple[str, int, int, int]]:
    """Split a Markdown section on blank-line paragraph/table blocks first, then word windows."""
    total_words = len(_WORD_SPAN_RE.findall(block.text))
    if total_words <= max_words:
        return [(block.text, block.char_start, block.char_end, total_words)]

    # Identify paragraph / table / code blocks separated by blank lines (outside fences)
    paragraphs: list[tuple[str, int, int]] = []
    para_lines: list[str] = []
    para_start = 0
    cursor = 0
    in_fence = False

    def flush_para(end_pos: int) -> None:
        raw = "".join(para_lines)
        stripped = raw.strip()
        if stripped:
            lead = len(raw) - len(raw.lstrip())
            trail = len(raw) - len(raw.rstrip())
            paragraphs.append((stripped, para_start + lead, max(para_start + lead, end_pos - trail)))

    for line in block.text.splitlines(keepends=True):
        if _FENCE_RE.match(line):
            in_fence = not in_fence
        if not in_fence and not line.strip():
            flush_para(cursor)
            para_lines = []
            cursor += len(line)
            para_start = cursor
            continue
        if not para_lines:
            para_start = cursor
        para_lines.append(line)
        cursor += len(line)
    flush_para(cursor)

    # Greedily pack paragraphs into chunks up to max_words with overlap from trailing words
    results: list[tuple[str, int, int, int]] = []
    buffer_paras: list[tuple[str, int, int]] = []
    buffer_words = 0

    def emit_buffer() -> None:
        if not buffer_paras:
            return
        combined = "\n\n".join(p[0] for p in buffer_paras)
        has_body = any(
            ln.strip() and not _HEADING_RE.match(ln) for ln in combined.splitlines()
        )
        if not has_body:
            return
        c_start = block.char_start + buffer_paras[0][1]
        c_end = block.char_start + buffer_paras[-1][2]
        w_count = len(_WORD_SPAN_RE.findall(combined))
        results.append((combined, c_start, c_end, w_count))

    for para_text, p_start, p_end in paragraphs:
        p_words = len(_WORD_SPAN_RE.findall(para_text))
        if p_words > max_words:
            emit_buffer()
            buffer_paras = []
            buffer_words = 0
            results.extend(
                _split_word_windows(
                    para_text,
                    base_offset=block.char_start + p_start,
                    max_words=max_words,
                    overlap_words=overlap_words,
                )
            )
            continue

        if buffer_words + p_words > max_words and buffer_paras:
            emit_buffer()
            # Keep trailing overlap words from last paragraph as context prefix if small enough
            last_text, last_s, last_e = buffer_paras[-1]
            last_matches = list(_WORD_SPAN_RE.finditer(last_text))
            if overlap_words > 0 and len(last_matches) > 0:
                keep_n = min(overlap_words, len(last_matches))
                ov_start = last_matches[-keep_n].start()
                ov_text = last_text[ov_start:].strip()
                if ov_text and keep_n + p_words <= max_words:
                    buffer_paras = [(ov_text, last_s + ov_start, last_e), (para_text, p_start, p_end)]
                    buffer_words = keep_n + p_words
                    continue
            buffer_paras = [(para_text, p_start, p_end)]
            buffer_words = p_words
        else:
            buffer_paras.append((para_text, p_start, p_end))
            buffer_words += p_words

    emit_buffer()
    return results


class StructureAwareMarkdownChunker:
    """Markdown chunker that preserves heading provenance and respects section/word boundaries."""

    def __init__(self, max_words: int = 140, overlap_words: int = 25) -> None:
        if max_words < 10:
            raise ValueError("max_words must be at least 10")
        if overlap_words < 0 or overlap_words >= max_words:
            raise ValueError("overlap_words must satisfy 0 <= overlap_words < max_words")
        self.max_words = max_words
        self.overlap_words = overlap_words

    def chunk_document(
        self,
        doc_id: str,
        title: str,
        content: str,
        doc_version: int = 1,
    ) -> list[ChunkRecord]:
        """Split a Markdown document into chunks with heading provenance."""
        sections = _extract_markdown_sections(content, title)
        if not sections:
            return []

        records: list[ChunkRecord] = []
        section_counts: dict[str, int] = {}
        chunk_index = 0

        for block in sections:
            # Skip standalone title-only heading blocks with no body text
            non_heading_lines = [
                ln for ln in block.text.splitlines() if ln.strip() and not _HEADING_RE.match(ln)
            ]
            if not non_heading_lines:
                continue

            pieces = _split_section_preserving_blocks(block, self.max_words, self.overlap_words)
            for piece_text, c_start, c_end, word_count in pieces:
                base_slug = block.section
                seen = section_counts.get(base_slug, 0)
                section_counts[base_slug] = seen + 1
                section_label = base_slug if seen == 0 else f"{base_slug}-{seen + 1}"

                records.append(
                    ChunkRecord(
                        chunk_id=f"{doc_id}::v{doc_version}::c{chunk_index}",
                        doc_id=doc_id,
                        doc_title=title,
                        chunk_index=chunk_index,
                        section=section_label,
                        heading_path=block.heading_path,
                        content=piece_text,
                        token_count=word_count,
                        char_start=c_start,
                        char_end=c_end,
                        doc_version=doc_version,
                    )
                )
                chunk_index += 1

        return records


class FixedWindowChunker:
    """Structure-agnostic sliding word-window baseline chunker (used in ablations)."""

    def __init__(self, max_words: int = 120, overlap_words: int = 20) -> None:
        if max_words < 10:
            raise ValueError("max_words must be at least 10")
        if overlap_words < 0 or overlap_words >= max_words:
            raise ValueError("overlap_words must satisfy 0 <= overlap_words < max_words")
        self.max_words = max_words
        self.overlap_words = overlap_words

    def chunk_document(
        self,
        doc_id: str,
        title: str,
        content: str,
        doc_version: int = 1,
    ) -> list[ChunkRecord]:
        """Split document content into uniform word windows without Markdown structure."""
        windows = _split_word_windows(
            content,
            base_offset=0,
            max_words=self.max_words,
            overlap_words=self.overlap_words,
        )
        records: list[ChunkRecord] = []
        for idx, (text, c_start, c_end, word_count) in enumerate(windows):
            records.append(
                ChunkRecord(
                    chunk_id=f"{doc_id}::v{doc_version}::c{idx}",
                    doc_id=doc_id,
                    doc_title=title,
                    chunk_index=idx,
                    section=f"chunk-{idx + 1}",
                    heading_path=title,
                    content=text,
                    token_count=word_count,
                    char_start=c_start,
                    char_end=c_end,
                    doc_version=doc_version,
                )
            )
        return records
