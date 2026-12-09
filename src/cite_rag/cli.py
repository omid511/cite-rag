"""Command-line interface for ingesting, querying, serving, and managing CiteRAG."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import uvicorn

from cite_rag.api import CiteRAGService
from cite_rag.config import get_settings
from cite_rag.models import QueryRequest


def _cmd_ingest(args: argparse.Namespace) -> int:
    settings = get_settings()
    if args.db:
        settings.db_path = Path(args.db)
    corpus_dir = Path(args.corpus) if args.corpus else settings.corpus_dir
    service = CiteRAGService(settings)
    try:
        results = service.store.ingest_directory(corpus_dir, fit_embedder=True)
        created = sum(1 for r in results if r.status == "created")
        updated = sum(1 for r in results if r.status == "updated")
        unchanged = sum(1 for r in results if r.status == "unchanged")
        docs, chunks = service.store.counts()
        print(
            f"Ingested {len(results)} files from {corpus_dir} "
            f"(created={created}, updated={updated}, unchanged={unchanged}) -> "
            f"total docs={docs}, chunks={chunks}"
        )
    finally:
        service.close()
    return 0


def _cmd_query(args: argparse.Namespace) -> int:
    settings = get_settings()
    if args.db:
        settings.db_path = Path(args.db)
    service = CiteRAGService(settings)
    try:
        service.ensure_corpus_loaded()
        req = QueryRequest(
            query=args.question,
            mode=args.mode,
            top_k=args.top_k,
            query_expansion=not args.no_expansion,
        )
        res = service.query(req)
        if args.json:
            print(json.dumps(res.model_dump(), indent=2))
        else:
            status_label = "REFUSED" if res.refused else "GROUNDED"
            print(
                f"[{status_label}] mode={res.mode} confidence={res.confidence:.2f} "
                f"coverage={res.lexical_coverage:.2f} latency={res.latency_ms:.1f}ms\n"
            )
            print(res.answer)
            if res.citations:
                print("\nCitations:")
                for cit in res.citations:
                    print(f"  - [{cit.tag}] {cit.heading_path} (v{cit.doc_version}, score={cit.score:.3f})")
    finally:
        service.close()
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    uvicorn.run(
        "cite_rag.api:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cite-rag",
        description="CiteRAG — Citation-First Hybrid RAG & Evaluation Engine CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="Ingest Markdown documents into the SQLite hybrid store")
    p_ingest.add_argument("--corpus", help="Path to directory of Markdown files")
    p_ingest.add_argument("--db", help="Path to SQLite database file")
    p_ingest.set_defaults(func=_cmd_ingest)

    p_query = sub.add_parser("query", help="Ask a citation-grounded question against the knowledge base")
    p_query.add_argument("question", help="Natural language question")
    p_query.add_argument(
        "--mode",
        choices=["hybrid_rerank", "hybrid_rrf", "dense", "bm25"],
        default="hybrid_rerank",
        help="Retrieval strategy",
    )
    p_query.add_argument("--top-k", type=int, default=5, help="Number of chunks to retrieve")
    p_query.add_argument("--no-expansion", action="store_true", help="Disable query expansion")
    p_query.add_argument("--db", help="Path to SQLite database file")
    p_query.add_argument("--json", action="store_true", help="Emit full JSON response")
    p_query.set_defaults(func=_cmd_query)

    p_serve = sub.add_parser("serve", help="Run the FastAPI server and web UI")
    p_serve.add_argument("--host", default="127.0.0.1", help="Bind host")
    p_serve.add_argument("--port", type=int, default=8000, help="Bind port")
    p_serve.add_argument("--reload", action="store_true", help="Enable auto-reload")
    p_serve.set_defaults(func=_cmd_serve)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
