"""FastAPI application and service layer for CiteRAG."""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, status
from fastapi.responses import HTMLResponse, JSONResponse

from cite_rag import __version__
from cite_rag.config import Settings, get_settings
from cite_rag.embeddings import build_embedder
from cite_rag.generator import GroundedGenerator
from cite_rag.models import (
    DocumentDeleteResponse,
    DocumentDetail,
    DocumentSummary,
    DocumentUpsertRequest,
    DocumentUpsertResponse,
    HealthResponse,
    QueryRequest,
    QueryResponse,
)
from cite_rag.retrieval import HybridRetriever
from cite_rag.store import CiteRAGStore, build_chunker

STATIC_DIR = Path(__file__).resolve().parent / "static"


class CiteRAGService:
    """Coordinated facade combining store, hybrid retriever, and grounded generator."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.embedder = build_embedder(self.settings)
        self.chunker = build_chunker(
            self.settings.chunking_strategy,
            max_words=self.settings.chunk_max_words,
            overlap_words=self.settings.chunk_overlap_words,
        )
        self.store = CiteRAGStore(
            db_path=self.settings.db_path,
            embedder=self.embedder,
            chunker=self.chunker,
        )
        self.retriever = HybridRetriever(store=self.store, rrf_k=self.settings.rrf_k)
        self.generator = GroundedGenerator(settings=self.settings)

    def ensure_corpus_loaded(self) -> int:
        """Auto-ingest default Markdown corpus if the store is empty and corpus_dir exists."""
        doc_count, _ = self.store.counts()
        if doc_count == 0 and self.settings.auto_ingest and self.settings.corpus_dir.exists():
            results = self.store.ingest_directory(self.settings.corpus_dir, fit_embedder=True)
            return len(results)
        return 0

    def query(self, request: QueryRequest) -> QueryResponse:
        """Run end-to-end retrieval + citation-grounded generation with latency timing."""
        t0 = time.perf_counter()
        retrieval = self.retriever.retrieve(
            request.query,
            mode=request.mode,
            top_k=request.top_k,
            query_expansion=request.query_expansion,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        response = self.generator.generate(
            retrieval,
            latency_ms=elapsed_ms,
            min_confidence=request.min_confidence,
        )
        # Include total end-to-end latency (retrieval + generation)
        response.latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return response

    def close(self) -> None:
        self.store.close()


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure a FastAPI instance (cleanly injectable for tests)."""
    resolved_settings = settings or get_settings()
    service = CiteRAGService(resolved_settings)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        service.ensure_corpus_loaded()
        try:
            yield
        finally:
            service.close()

    app = FastAPI(
        title="CiteRAG — Citation-First Hybrid RAG & Evaluation Engine",
        version=__version__,
        description=(
            "Production-shaped domain RAG API with SQLite+FTS5 hybrid retrieval, "
            "versioned document lifecycle, strict citation grounding, and refusal gating."
        ),
        lifespan=lifespan,
    )
    app.state.service = service

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def serve_ui() -> HTMLResponse:
        index_file = STATIC_DIR / "index.html"
        if not index_file.exists():
            raise HTTPException(status_code=404, detail="Web UI asset not found.")
        return HTMLResponse(index_file.read_text(encoding="utf-8"))

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        doc_count, chunk_count = service.store.counts()
        return HealthResponse(
            status="ok",
            version=__version__,
            document_count=doc_count,
            chunk_count=chunk_count,
            embedder_mode=service.embedder.mode,
            generator_mode=service.settings.generator_mode,
            chunking_strategy=service.settings.chunking_strategy,
            db_path=str(service.settings.db_path),
        )

    @app.get("/documents", response_model=list[DocumentSummary])
    def list_documents() -> list[DocumentSummary]:
        return service.store.list_documents()

    @app.get("/documents/{doc_id}", response_model=DocumentDetail)
    def get_document(doc_id: str) -> DocumentDetail:
        doc = service.store.get_document(doc_id)
        if doc is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Document '{doc_id}' not found.",
            )
        return doc

    @app.post(
        "/documents",
        response_model=DocumentUpsertResponse,
        status_code=status.HTTP_200_OK,
    )
    def upsert_document(payload: DocumentUpsertRequest) -> DocumentUpsertResponse:
        return service.store.upsert_document(
            doc_id=payload.doc_id,
            title=payload.title,
            content=payload.content,
            metadata=payload.metadata,
        )

    @app.delete("/documents/{doc_id}", response_model=DocumentDeleteResponse)
    def delete_document(doc_id: str) -> DocumentDeleteResponse:
        result = service.store.delete_document(doc_id)
        if not result.deleted:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Document '{doc_id}' not found.",
            )
        return result

    @app.post("/query", response_model=QueryResponse)
    def query_knowledge_base(payload: QueryRequest) -> QueryResponse:
        return service.query(payload)

    @app.get("/eval/latest")
    def get_latest_eval() -> JSONResponse:
        eval_path = service.settings.eval_results_path
        if not eval_path.exists():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Evaluation results not found. Run `python eval/run_eval.py` first.",
            )
        data: dict[str, Any] = json.loads(eval_path.read_text(encoding="utf-8"))
        return JSONResponse(content=data)

    return app


app = create_app()
