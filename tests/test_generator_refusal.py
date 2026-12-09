"""Tests for citation-grounded answer generation and strict refusal gating."""

from __future__ import annotations

from pathlib import Path

from cite_rag.api import CiteRAGService
from cite_rag.config import Settings
from cite_rag.generator import CITATION_TAG_RE, verify_citations
from cite_rag.models import ChunkRecord, QueryRequest, RetrievedChunk


def _build_service(tmp_path: Path) -> CiteRAGService:
    corpus_dir = Path(__file__).resolve().parents[1] / "data" / "corpus"
    settings = Settings(
        db_path=tmp_path / "gen.db",
        corpus_dir=corpus_dir,
        auto_ingest=True,
        openai_embed_api_key=None,
        openai_llm_api_key=None,
    )
    svc = CiteRAGService(settings)
    svc.ensure_corpus_loaded()
    return svc


def test_answerable_query_produces_verified_inline_citations(tmp_path: Path) -> None:
    svc = _build_service(tmp_path)
    try:
        resp = svc.query(
            QueryRequest(
                query="What canary metric thresholds automatically halt a progressive production rollout?",
                mode="hybrid_rerank",
                top_k=5,
            )
        )
        assert resp.refused is False
        assert resp.grounded_ratio == 1.0
        assert len(resp.citations) >= 1
        assert any(c.doc_id == "deployment-rollback-runbook" for c in resp.citations)
        # Nested sub-bullets under lead-in colon should be preserved
        assert "0.5 percentage points" in resp.answer or "35%" in resp.answer

        # Every inline [doc_id:section] tag must match a returned Citation object
        emitted_tags = set(CITATION_TAG_RE.findall(resp.answer))
        returned_tags = {c.tag for c in resp.citations}
        assert emitted_tags == returned_tags
    finally:
        svc.close()


def test_refusal_gate_rejects_out_of_scope_queries(tmp_path: Path) -> None:
    svc = _build_service(tmp_path)
    try:
        out_of_scope = [
            "What is the company policy for employee pet insurance reimbursement?",
            "Can enterprise customers pay annual invoices using Bitcoin or Ethereum?",
            "Does Northstar Cloud sign a HIPAA Business Associate Agreement for hospital EHR workloads?",
            "What NVIDIA H100 GPU quota limits apply to self-hosted Kubernetes training pods?",
        ]
        for q in out_of_scope:
            resp = svc.query(QueryRequest(query=q, mode="hybrid_rerank", top_k=5))
            assert resp.refused is True, f"Expected refusal for: {q}"
            assert resp.citations == []
            assert resp.refusal_reason is not None
    finally:
        svc.close()


def test_verify_citations_filters_hallucinated_tags() -> None:
    chunk = ChunkRecord(
        chunk_id="doc1::v1::c0",
        doc_id="doc1",
        doc_title="Doc 1",
        chunk_index=0,
        section="sla",
        heading_path="Doc 1 > SLA",
        content="Response SLA is 10 minutes.",
        token_count=5,
        char_start=0,
        char_end=27,
        doc_version=1,
    )
    chunk_map = {"doc1:sla": RetrievedChunk(chunk=chunk, score=0.9)}
    answer = "- Valid claim [doc1:sla]\n- Hallucinated claim [fake:section]"
    verified, ratio = verify_citations(answer, chunk_map)

    assert len(verified) == 1
    assert verified[0].tag == "doc1:sla"
    assert ratio == 0.5
