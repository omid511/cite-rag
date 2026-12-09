"""Tests for the reproducible ablation evaluation harness."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval.run_eval import format_markdown_table, run_ablation_suite  # noqa: E402


def test_ablation_runner_executes_all_four_configs(tmp_path: Path) -> None:
    mini_questions = [
        {
            "id": "t1",
            "question": "What is the acknowledgment SLA and status update cadence for a SEV-1 outage?",
            "answerable": True,
            "expected_doc_id": "incident-response-sla",
            "expected_facts": ["10 minutes", "30 minutes"],
            "category": "incident",
        },
        {
            "id": "t2",
            "question": "What are the RPO and RTO targets for Tier 0 core databases?",
            "answerable": True,
            "expected_doc_id": "backup-disaster-recovery",
            "expected_facts": ["5 minutes", "30 minutes"],
            "category": "dr",
        },
        {
            "id": "t3",
            "question": "What is the company policy for employee pet insurance reimbursement?",
            "answerable": False,
            "expected_doc_id": None,
            "expected_facts": [],
            "category": "out-of-scope",
        },
    ]
    q_path = tmp_path / "questions.json"
    out_path = tmp_path / "results.json"
    q_path.write_text(json.dumps(mini_questions), encoding="utf-8")

    report = run_ablation_suite(
        questions_path=q_path,
        corpus_dir=PROJECT_ROOT / "data" / "corpus",
        output_path=out_path,
    )

    assert out_path.exists()
    assert len(report["runs"]) == 4
    names = [r["name"] for r in report["runs"]]
    assert names == [
        "dense_only",
        "bm25_only",
        "hybrid_rrf",
        "hybrid_rrf_rerank_structured",
    ]
    full_stack = report["runs"][-1]["metrics"]
    assert full_stack["recall_at_1"] == 1.0
    assert full_stack["citation_groundedness"] == 1.0
    assert full_stack["refusal_accuracy"] == 1.0
    assert full_stack["p50_latency_ms"] >= 0.0

    md_table = format_markdown_table(report)
    assert "Hybrid RRF + Rerank + Structure-Aware" in md_table
