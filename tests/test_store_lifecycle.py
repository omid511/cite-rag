"""Tests for SQLite + FTS5 + dense vector store and incremental document lifecycle."""

from __future__ import annotations

from pathlib import Path

from cite_rag.chunker import StructureAwareMarkdownChunker
from cite_rag.embeddings import LocalSemanticEmbedder
from cite_rag.store import CiteRAGStore


def test_incremental_upsert_versioning_and_delete_lifecycle(tmp_path: Path) -> None:
    db_path = tmp_path / "lifecycle.db"
    embedder = LocalSemanticEmbedder(dim=128)
    store = CiteRAGStore(db_path, embedder=embedder, chunker=StructureAwareMarkdownChunker())

    try:
        # 1. Create two documents
        res_a = store.upsert_document(
            doc_id="alpha-policy",
            title="Alpha Policy",
            content="# Alpha Policy\n\n## Quotas\n\nAlpha accounts allow 42 widgets per day.",
        )
        res_b = store.upsert_document(
            doc_id="beta-policy",
            title="Beta Policy",
            content="# Beta Policy\n\n## Retention\n\nBeta archives persist for 180 days.",
        )
        assert res_a.status == "created" and res_a.version == 1
        assert res_b.status == "created" and res_b.version == 1
        assert store.counts()[0] == 2

        # 2. Idempotent re-upsert with identical content -> unchanged, version stays 1
        res_a_same = store.upsert_document(
            doc_id="alpha-policy",
            title="Alpha Policy",
            content="# Alpha Policy\n\n## Quotas\n\nAlpha accounts allow 42 widgets per day.",
        )
        assert res_a_same.status == "unchanged"
        assert res_a_same.version == 1

        # 3. Update alpha-policy -> version increments to 2, old token "42 widgets" gone, new token indexed
        res_a_v2 = store.upsert_document(
            doc_id="alpha-policy",
            title="Alpha Policy",
            content="# Alpha Policy\n\n## Quotas\n\nAlpha accounts allow 999 sprockets per day.",
        )
        assert res_a_v2.status == "updated"
        assert res_a_v2.version == 2

        # Old FTS5 entries for alpha-policy must be purged
        assert store.search_bm25("widgets", top_k=5) == []
        sprocket_hits = store.search_bm25("sprockets", top_k=5)
        assert len(sprocket_hits) == 1
        assert sprocket_hits[0][0].doc_id == "alpha-policy"
        assert sprocket_hits[0][0].doc_version == 2

        # beta-policy must remain untouched at version 1
        beta = store.get_document("beta-policy")
        assert beta is not None and beta.version == 1

        # 4. Delete alpha-policy -> chunks & FTS5 removed cleanly
        del_res = store.delete_document("alpha-policy")
        assert del_res.deleted is True
        assert del_res.removed_chunks == res_a_v2.chunk_count
        assert store.get_document("alpha-policy") is None
        assert store.search_bm25("sprockets", top_k=5) == []
        assert store.counts()[0] == 1

        # Deleting nonexistent document returns deleted=False
        missing = store.delete_document("does-not-exist")
        assert missing.deleted is False
        assert missing.removed_chunks == 0
    finally:
        store.close()


def test_store_persists_fitted_embedder_state_across_reopen(tmp_path: Path) -> None:
    db_path = tmp_path / "persist.db"
    corpus_dir = Path(__file__).resolve().parents[1] / "data" / "corpus"

    embedder1 = LocalSemanticEmbedder(dim=128)
    store1 = CiteRAGStore(db_path, embedder=embedder1)
    try:
        results = store1.ingest_directory(corpus_dir, fit_embedder=True)
        assert len(results) >= 10
        assert embedder1.is_fitted is True
    finally:
        store1.close()

    # Reopen from disk with a fresh embedder instance -> state should restore automatically
    embedder2 = LocalSemanticEmbedder(dim=128)
    store2 = CiteRAGStore(db_path, embedder=embedder2)
    try:
        assert embedder2.is_fitted is True
        q_vec = embedder2.embed_query("SEV-1 incident acknowledgment SLA")
        dense_hits = store2.search_dense(q_vec, top_k=3)
        assert dense_hits[0][0].doc_id == "incident-response-sla"
    finally:
        store2.close()
