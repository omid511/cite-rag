"""Tests for hybrid retrieval, RRF, cross-signal reranking, and query expansion."""

from __future__ import annotations

from pathlib import Path

from cite_rag.embeddings import LocalSemanticEmbedder
from cite_rag.retrieval import HybridRetriever, expand_query
from cite_rag.store import CiteRAGStore


def _build_corpus_store(tmp_path: Path) -> CiteRAGStore:
    corpus_dir = Path(__file__).resolve().parents[1] / "data" / "corpus"
    store = CiteRAGStore(tmp_path / "retrieval.db", embedder=LocalSemanticEmbedder(dim=192))
    store.ingest_directory(corpus_dir, fit_embedder=True)
    return store


def test_query_expansion_adds_domain_bridges() -> None:
    expanded = expand_query("How do we handle a 429 throttle?")
    assert "rate-limit" in expanded
    assert "retry-after" in expanded
    assert expand_query("plain text without synonyms") == "plain text without synonyms"


def test_all_retrieval_modes_find_expected_document(tmp_path: Path) -> None:
    store = _build_corpus_store(tmp_path)
    retriever = HybridRetriever(store)
    try:
        query = "What are the RPO and RTO targets for Tier 0 core databases?"
        for mode in ("dense", "bm25", "hybrid_rrf", "hybrid_rerank"):
            res = retriever.retrieve(query, mode=mode, top_k=5, query_expansion=True)
            assert len(res.chunks) > 0
            assert res.chunks[0].chunk.doc_id == "backup-disaster-recovery"
    finally:
        store.close()


def test_fts5_sanitization_handles_punctuation_and_special_characters(tmp_path: Path) -> None:
    store = _build_corpus_store(tmp_path)
    retriever = HybridRetriever(store)
    try:
        tricky_query = "SEV-1? (429/timeout): 'status.northstar.example' -- $5,000!"
        res = retriever.retrieve(tricky_query, mode="hybrid_rerank", top_k=5)
        assert len(res.chunks) > 0
    finally:
        store.close()
