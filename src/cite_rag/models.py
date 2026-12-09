"""Pydantic domain models and API schemas for CiteRAG."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

RetrievalMode = Literal["hybrid_rerank", "hybrid_rrf", "dense", "bm25"]
UpsertStatus = Literal["created", "updated", "unchanged"]


class ChunkRecord(BaseModel):
    """A single indexed chunk with structural heading provenance."""

    chunk_id: str
    doc_id: str
    doc_title: str = ""
    chunk_index: int
    section: str
    heading_path: str
    content: str
    token_count: int
    char_start: int
    char_end: int
    doc_version: int = 1


class DocumentSummary(BaseModel):
    """Metadata view of a stored document."""

    doc_id: str
    title: str
    source_path: str | None = None
    content_hash: str
    version: int
    chunk_count: int
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: str
    updated_at: str


class DocumentDetail(DocumentSummary):
    """Full document record including source Markdown and indexed chunks."""

    content: str
    chunks: list[ChunkRecord] = Field(default_factory=list)


class DocumentUpsertRequest(BaseModel):
    """API request body for creating or updating a document."""

    doc_id: str = Field(..., min_length=1, max_length=120, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$")
    title: str = Field(..., min_length=1, max_length=240)
    content: str = Field(..., min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)


class DocumentUpsertResponse(BaseModel):
    """Result of an incremental document upsert operation."""

    doc_id: str
    title: str
    status: UpsertStatus
    version: int
    chunk_count: int
    content_hash: str


class DocumentDeleteResponse(BaseModel):
    """Result of deleting a document and its indexed chunks."""

    doc_id: str
    deleted: bool
    removed_chunks: int


class RetrievedChunk(BaseModel):
    """A chunk returned by the retrieval pipeline with full score diagnostics."""

    chunk: ChunkRecord
    score: float
    bm25_score: float = 0.0
    dense_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: float = 0.0
    lexical_overlap: float = 0.0
    heading_match: float = 0.0


class Citation(BaseModel):
    """An inline verified citation referencing an indexed chunk."""

    tag: str
    doc_id: str
    doc_title: str
    section: str
    heading_path: str
    chunk_id: str
    doc_version: int
    snippet: str
    score: float
    bm25_score: float = 0.0
    dense_score: float = 0.0
    rerank_score: float = 0.0


class QueryRequest(BaseModel):
    """API request body for asking a grounded question."""

    query: str = Field(..., min_length=2, max_length=1000)
    mode: RetrievalMode = Field(default="hybrid_rerank")
    top_k: int = Field(default=5, ge=1, le=20)
    query_expansion: bool = Field(default=True)
    min_confidence: float | None = Field(default=None, ge=0.0, le=1.0)


class QueryResponse(BaseModel):
    """Grounded response with inline citations or explicit refusal diagnostics."""

    query: str
    expanded_query: str | None = None
    mode: RetrievalMode
    answer: str
    refused: bool
    refusal_reason: str | None = None
    confidence: float
    lexical_coverage: float
    grounded_ratio: float
    citations: list[Citation] = Field(default_factory=list)
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    latency_ms: float
    generator_mode: str


class HealthResponse(BaseModel):
    """Service health and index summary."""

    status: Literal["ok"]
    version: str
    document_count: int
    chunk_count: int
    embedder_mode: str
    generator_mode: str
    chunking_strategy: str
    db_path: str
