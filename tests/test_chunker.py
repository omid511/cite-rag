"""Tests for structure-aware Markdown chunking and fixed-window baseline chunking."""

from __future__ import annotations

import pytest

from cite_rag.chunker import FixedWindowChunker, StructureAwareMarkdownChunker, slugify_section


def test_slugify_section_normalizes_headings() -> None:
    assert slugify_section("Severity Classification Matrix") == "severity-classification-matrix"
    assert slugify_section("  RPO & RTO (Tier 0)!! ") == "rpo-rto-tier-0"
    assert slugify_section("!!!") == "overview"


def test_structure_aware_preserves_heading_hierarchy_and_ignores_code_fences() -> None:
    md = """# Security Policy

Introductory overview paragraph for the security policy.

## Authentication

Use FIDO2 hardware keys for SSO.

```bash
# This comment inside a code fence is NOT a heading
nsctl auth verify --strict
```

### Key Rotation

Rotate database master credentials every 90 days.
"""
    chunker = StructureAwareMarkdownChunker(max_words=120, overlap_words=20)
    chunks = chunker.chunk_document("security-policy", "Security Policy", md, doc_version=2)

    assert len(chunks) == 3
    assert chunks[0].section == "overview"
    assert chunks[0].heading_path == "Security Policy"
    assert chunks[1].section == "authentication"
    assert chunks[1].heading_path == "Security Policy > Authentication"
    assert "nsctl auth verify" in chunks[1].content
    assert chunks[2].section == "key-rotation"
    assert chunks[2].heading_path == "Security Policy > Authentication > Key Rotation"
    assert all(c.doc_version == 2 for c in chunks)
    assert all(c.char_end > c.char_start for c in chunks)


def test_structure_aware_word_boundary_overlap_never_splits_words() -> None:
    words = [f"token{i:03d}" for i in range(95)]
    md = "# Long Policy\n\n## Details\n\n" + " ".join(words)
    chunker = StructureAwareMarkdownChunker(max_words=40, overlap_words=10)
    chunks = chunker.chunk_document("long-doc", "Long Policy", md)

    assert len(chunks) >= 3
    assert chunks[0].section == "details"
    assert chunks[1].section == "details-2"

    # Verify every emitted token is intact and consecutive chunks overlap on word boundaries
    c0_words = [w for w in chunks[0].content.split() if w.startswith("token")]
    c1_words = [w for w in chunks[1].content.split() if w.startswith("token")]
    assert len(c0_words) > 0 and len(c1_words) > 0
    assert set(c0_words[-10:]) & set(c1_words[:12])


def test_fixed_window_chunker_and_validation() -> None:
    text = " ".join(f"word{i}" for i in range(65))
    chunker = FixedWindowChunker(max_words=30, overlap_words=5)
    chunks = chunker.chunk_document("doc1", "Doc One", text)

    assert len(chunks) == 3
    assert [c.section for c in chunks] == ["chunk-1", "chunk-2", "chunk-3"]
    assert all(c.heading_path == "Doc One" for c in chunks)

    with pytest.raises(ValueError):
        StructureAwareMarkdownChunker(max_words=5, overlap_words=1)
    with pytest.raises(ValueError):
        FixedWindowChunker(max_words=20, overlap_words=20)
