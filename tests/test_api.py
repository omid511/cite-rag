"""End-to-end FastAPI endpoint tests covering UI, health, lifecycle CRUD, query, and eval."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from cite_rag.api import create_app
from cite_rag.config import Settings


def _make_client(tmp_path: Path, *, eval_file: Path | None = None) -> TestClient:
    corpus_dir = Path(__file__).resolve().parents[1] / "data" / "corpus"
    settings = Settings(
        db_path=tmp_path / "api.db",
        corpus_dir=corpus_dir,
        eval_results_path=eval_file or (tmp_path / "missing_results.json"),
        auto_ingest=True,
        openai_embed_api_key=None,
        openai_llm_api_key=None,
    )
    return TestClient(create_app(settings))


def test_health_and_ui_and_document_listing(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        ui = client.get("/")
        assert ui.status_code == 200
        assert "CiteRAG" in ui.text

        health = client.get("/health")
        assert health.status_code == 200
        hdata = health.json()
        assert hdata["status"] == "ok"
        assert hdata["document_count"] == 12
        assert hdata["chunk_count"] >= 40

        docs = client.get("/documents")
        assert docs.status_code == 200
        assert len(docs.json()) == 12

        missing = client.get("/documents/not-a-real-doc")
        assert missing.status_code == 404


def test_live_document_lifecycle_updates_query_answers(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        # Initially out-of-scope -> refused
        q_before = client.post(
            "/query",
            json={"query": "What is the solar microgrid battery reserve target for the Austin datacenter?"},
        )
        assert q_before.status_code == 200
        assert q_before.json()["refused"] is True

        # Create new document v1
        create_res = client.post(
            "/documents",
            json={
                "doc_id": "austin-microgrid-sop",
                "title": "Austin Datacenter Solar Microgrid SOP",
                "content": (
                    "# Austin Datacenter Solar Microgrid SOP\n\n"
                    "## Battery Reserve Target\n\n"
                    "- The Austin datacenter solar microgrid must maintain a minimum 72-hour battery reserve target.\n"
                ),
                "metadata": {"owner": "facilities"},
            },
        )
        assert create_res.status_code == 200
        assert create_res.json()["status"] == "created"
        assert create_res.json()["version"] == 1

        # Query now succeeds with citation to v1
        q_v1 = client.post(
            "/query",
            json={"query": "What is the solar microgrid battery reserve target for the Austin datacenter?"},
        )
        assert q_v1.status_code == 200
        v1_body = q_v1.json()
        assert v1_body["refused"] is False
        assert "72-hour" in v1_body["answer"]
        assert v1_body["citations"][0]["doc_id"] == "austin-microgrid-sop"
        assert v1_body["citations"][0]["doc_version"] == 1

        # Upsert v2 with updated reserve target
        update_res = client.post(
            "/documents",
            json={
                "doc_id": "austin-microgrid-sop",
                "title": "Austin Datacenter Solar Microgrid SOP",
                "content": (
                    "# Austin Datacenter Solar Microgrid SOP\n\n"
                    "## Battery Reserve Target\n\n"
                    "- The Austin datacenter solar microgrid must maintain a minimum 96-hour battery reserve target.\n"
                ),
                "metadata": {"owner": "facilities"},
            },
        )
        assert update_res.status_code == 200
        assert update_res.json()["status"] == "updated"
        assert update_res.json()["version"] == 2

        q_v2 = client.post(
            "/query",
            json={"query": "What is the solar microgrid battery reserve target for the Austin datacenter?"},
        )
        v2_body = q_v2.json()
        assert v2_body["refused"] is False
        assert "96-hour" in v2_body["answer"]
        assert "72-hour" not in v2_body["answer"]
        assert v2_body["citations"][0]["doc_version"] == 2

        # Delete document -> query refuses again
        del_res = client.delete("/documents/austin-microgrid-sop")
        assert del_res.status_code == 200
        assert del_res.json()["deleted"] is True

        q_after = client.post(
            "/query",
            json={"query": "What is the solar microgrid battery reserve target for the Austin datacenter?"},
        )
        assert q_after.json()["refused"] is True


def test_eval_latest_endpoint(tmp_path: Path) -> None:
    eval_file = tmp_path / "results.json"
    with _make_client(tmp_path, eval_file=eval_file) as client:
        assert client.get("/eval/latest").status_code == 404

        eval_file.write_text(json.dumps({"runs": [], "dataset": {"total_questions": 0}}), encoding="utf-8")
        ok = client.get("/eval/latest")
        assert ok.status_code == 200
        assert ok.json()["dataset"]["total_questions"] == 0
