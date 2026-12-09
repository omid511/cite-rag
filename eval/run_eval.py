"""Reproducible ablation evaluation harness for CiteRAG.

Compares four retrieval & chunking configurations across answerable and unanswerable
enterprise queries, measuring Recall@1/3/5, MRR, Citation Groundedness, Refusal Accuracy,
and p50/p95 end-to-end latency.
"""

from __future__ import annotations

import json
import sys
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cite_rag.api import CiteRAGService  # noqa: E402
from cite_rag.config import Settings  # noqa: E402
from cite_rag.models import QueryRequest, RetrievalMode  # noqa: E402


@dataclass(frozen=True)
class AblationConfig:
    name: str
    label: str
    mode: RetrievalMode
    chunking_strategy: str
    query_expansion: bool


ABLATION_MATRIX: list[AblationConfig] = [
    AblationConfig(
        name="dense_only",
        label="Dense Only (Fixed Window)",
        mode="dense",
        chunking_strategy="fixed_window",
        query_expansion=False,
    ),
    AblationConfig(
        name="bm25_only",
        label="BM25 Only (Fixed Window)",
        mode="bm25",
        chunking_strategy="fixed_window",
        query_expansion=False,
    ),
    AblationConfig(
        name="hybrid_rrf",
        label="Hybrid RRF (Fixed Window)",
        mode="hybrid_rrf",
        chunking_strategy="fixed_window",
        query_expansion=False,
    ),
    AblationConfig(
        name="hybrid_rrf_rerank_structured",
        label="Hybrid RRF + Rerank + Structure-Aware",
        mode="hybrid_rerank",
        chunking_strategy="structure_aware",
        query_expansion=True,
    ),
]


def evaluate_config(
    cfg: AblationConfig,
    questions: list[dict[str, Any]],
    corpus_dir: Path,
) -> dict[str, Any]:
    """Run all evaluation questions under a single ablation configuration."""
    with tempfile.TemporaryDirectory(prefix=f"cite_rag_eval_{cfg.name}_") as tmp_dir:
        settings = Settings(
            db_path=Path(tmp_dir) / "eval.db",
            corpus_dir=corpus_dir,
            chunking_strategy=cfg.chunking_strategy,  # type: ignore[arg-type]
            auto_ingest=True,
            openai_embed_api_key=None,
            openai_llm_api_key=None,
        )
        service = CiteRAGService(settings)
        try:
            service.ensure_corpus_loaded()
            doc_count, chunk_count = service.store.counts()

            answerable_total = 0
            unanswerable_total = 0
            recall_1_hits = 0
            recall_3_hits = 0
            recall_5_hits = 0
            reciprocal_ranks: list[float] = []
            groundedness_scores: list[float] = []
            fact_hits = 0
            false_refusals = 0
            true_refusals = 0
            latencies_ms: list[float] = []
            per_question: list[dict[str, Any]] = []

            for item in questions:
                req = QueryRequest(
                    query=item["question"],
                    mode=cfg.mode,
                    top_k=5,
                    query_expansion=cfg.query_expansion,
                )
                resp = service.query(req)
                latencies_ms.append(resp.latency_ms)

                retrieved_docs = [rc.chunk.doc_id for rc in resp.retrieved_chunks]
                cited_docs = [c.doc_id for c in resp.citations]
                answer_lower = resp.answer.lower()

                if item["answerable"]:
                    answerable_total += 1
                    expected = item["expected_doc_id"]
                    r1 = expected in retrieved_docs[:1]
                    r3 = expected in retrieved_docs[:3]
                    r5 = expected in retrieved_docs[:5]
                    if r1:
                        recall_1_hits += 1
                    if r3:
                        recall_3_hits += 1
                    if r5:
                        recall_5_hits += 1

                    rr = 0.0
                    for idx, did in enumerate(retrieved_docs[:5], start=1):
                        if did == expected:
                            rr = 1.0 / idx
                            break
                    reciprocal_ranks.append(rr)

                    expected_facts: list[str] = item.get("expected_facts", [])
                    matched_fact = (
                        any(fact.lower() in answer_lower for fact in expected_facts)
                        if expected_facts
                        else True
                    )

                    if resp.refused:
                        false_refusals += 1
                        grounded_score = 0.0
                    else:
                        if matched_fact:
                            fact_hits += 1
                        cites_expected_doc = expected in cited_docs
                        if cites_expected_doc and matched_fact:
                            grounded_score = resp.grounded_ratio
                        elif cites_expected_doc:
                            grounded_score = 0.5 * resp.grounded_ratio
                        else:
                            grounded_score = 0.0
                    groundedness_scores.append(grounded_score)

                    per_question.append(
                        {
                            "id": item["id"],
                            "answerable": True,
                            "expected_doc_id": expected,
                            "top_doc_id": retrieved_docs[0] if retrieved_docs else None,
                            "recall_at_1": r1,
                            "recall_at_3": r3,
                            "recall_at_5": r5,
                            "rr": round(rr, 4),
                            "refused": resp.refused,
                            "matched_fact": matched_fact and not resp.refused,
                            "grounded_score": round(grounded_score, 4),
                            "confidence": resp.confidence,
                            "latency_ms": resp.latency_ms,
                        }
                    )
                else:
                    unanswerable_total += 1
                    correctly_refused = resp.refused and len(resp.citations) == 0
                    if correctly_refused:
                        true_refusals += 1
                    per_question.append(
                        {
                            "id": item["id"],
                            "answerable": False,
                            "expected_doc_id": None,
                            "top_doc_id": retrieved_docs[0] if retrieved_docs else None,
                            "refused": resp.refused,
                            "correctly_refused": correctly_refused,
                            "confidence": resp.confidence,
                            "latency_ms": resp.latency_ms,
                        }
                    )

            metrics = {
                "recall_at_1": round(recall_1_hits / max(1, answerable_total), 4),
                "recall_at_3": round(recall_3_hits / max(1, answerable_total), 4),
                "recall_at_5": round(recall_5_hits / max(1, answerable_total), 4),
                "mrr": round(float(np.mean(reciprocal_ranks)) if reciprocal_ranks else 0.0, 4),
                "citation_groundedness": round(
                    float(np.mean(groundedness_scores)) if groundedness_scores else 0.0, 4
                ),
                "fact_hit_rate": round(fact_hits / max(1, answerable_total), 4),
                "false_refusal_rate": round(false_refusals / max(1, answerable_total), 4),
                "refusal_accuracy": round(true_refusals / max(1, unanswerable_total), 4),
                "p50_latency_ms": round(float(np.percentile(latencies_ms, 50)), 2),
                "p95_latency_ms": round(float(np.percentile(latencies_ms, 95)), 2),
            }

            return {
                "name": cfg.name,
                "label": cfg.label,
                "mode": cfg.mode,
                "chunking_strategy": cfg.chunking_strategy,
                "query_expansion": cfg.query_expansion,
                "document_count": doc_count,
                "chunk_count": chunk_count,
                "metrics": metrics,
                "details": per_question,
            }
        finally:
            service.close()


def run_ablation_suite(
    questions_path: Path | None = None,
    corpus_dir: Path | None = None,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Execute the full 4-config ablation suite and persist results JSON."""
    q_path = questions_path or (PROJECT_ROOT / "eval" / "questions.json")
    c_dir = corpus_dir or (PROJECT_ROOT / "data" / "corpus")
    out_path = output_path or (PROJECT_ROOT / "eval" / "results.json")

    questions: list[dict[str, Any]] = json.loads(q_path.read_text(encoding="utf-8"))
    answerable_n = sum(1 for q in questions if q["answerable"])
    unanswerable_n = len(questions) - answerable_n

    runs = [evaluate_config(cfg, questions, c_dir) for cfg in ABLATION_MATRIX]

    report = {
        "generated_at": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "dataset": {
            "path": str(q_path.relative_to(PROJECT_ROOT)) if q_path.is_relative_to(PROJECT_ROOT) else str(q_path),
            "total_questions": len(questions),
            "answerable_questions": answerable_n,
            "unanswerable_questions": unanswerable_n,
        },
        "corpus": {
            "path": str(c_dir.relative_to(PROJECT_ROOT)) if c_dir.is_relative_to(PROJECT_ROOT) else str(c_dir),
            "document_count": runs[0]["document_count"] if runs else 0,
        },
        "runs": runs,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def format_markdown_table(report: dict[str, Any]) -> str:
    """Format ablation metrics as a GitHub-flavored Markdown table."""
    lines = [
        "| Configuration | Chunks | Recall@1 | Recall@3 | Recall@5 | MRR | Citation Groundedness | Refusal Accuracy | p50 (ms) | p95 (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for run in report["runs"]:
        m = run["metrics"]
        lines.append(
            f"| {run['label']} | {run['chunk_count']} | "
            f"{m['recall_at_1'] * 100:.1f}% | {m['recall_at_3'] * 100:.1f}% | "
            f"{m['recall_at_5'] * 100:.1f}% | {m['mrr']:.3f} | "
            f"{m['citation_groundedness'] * 100:.1f}% | {m['refusal_accuracy'] * 100:.1f}% | "
            f"{m['p50_latency_ms']:.2f} | {m['p95_latency_ms']:.2f} |"
        )
    return "\n".join(lines)


def main() -> int:
    report = run_ablation_suite()
    print("CiteRAG — Ablation Evaluation Results")
    print(
        f"Questions: {report['dataset']['total_questions']} "
        f"({report['dataset']['answerable_questions']} answerable, "
        f"{report['dataset']['unanswerable_questions']} unanswerable)\n"
    )
    print(format_markdown_table(report))
    print(f"\nSaved full results to {PROJECT_ROOT / 'eval' / 'results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
