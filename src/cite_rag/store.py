"""SQLite + FTS5 BM25 + persisted dense embedding store with versioned document lifecycle."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from cite_rag.chunker import FixedWindowChunker, StructureAwareMarkdownChunker
from cite_rag.embeddings import STOPWORDS, BaseEmbedder, tokenize
from cite_rag.models import (
    ChunkRecord,
    DocumentDeleteResponse,
    DocumentDetail,
    DocumentSummary,
    DocumentUpsertResponse,
)

_FIRST_H1_RE = re.compile(r"^#\s+(.+?)\s*#*\s*$", re.MULTILINE)
_FTS_SAFE_RE = re.compile(r"[a-zA-Z0-9]+")


class ChunkerProtocol(Protocol):
    def chunk_document(
        self,
        doc_id: str,
        title: str,
        content: str,
        doc_version: int = 1,
    ) -> list[ChunkRecord]: ...


def _utc_now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def compute_content_hash(title: str, content: str, metadata: dict[str, Any]) -> str:
    """Stable SHA-256 hash representing the canonical document state."""
    payload = json.dumps(
        {"title": title, "content": content, "metadata": metadata},
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_fts_query(query: str) -> str:
    """Convert an arbitrary user query into a safe SQLite FTS5 MATCH expression."""
    raw_tokens = tokenize(query, remove_stopwords=True)
    if not raw_tokens:
        raw_tokens = tokenize(query, remove_stopwords=False)

    clauses: list[str] = []
    seen: set[str] = set()
    for tok in raw_tokens:
        parts = _FTS_SAFE_RE.findall(tok)
        if not parts:
            continue
        if len(parts) > 1:
            # Hyphenated or dotted token like "sev-1" or "v2.0" -> quoted phrase + parts
            phrase = '"' + " ".join(parts) + '"'
            if phrase not in seen:
                seen.add(phrase)
                clauses.append(phrase)
            for part in parts:
                if len(part) >= 2 and part not in STOPWORDS and part not in seen:
                    seen.add(part)
                    clauses.append(f'"{part}"')
        else:
            term = parts[0]
            if term not in seen:
                seen.add(term)
                clauses.append(f'"{term}"')

    return " OR ".join(clauses)


def _embedding_text(chunk: ChunkRecord) -> str:
    if chunk.heading_path:
        return f"{chunk.heading_path}\n{chunk.content}"
    return chunk.content


class CiteRAGStore:
    """SQLite-backed hybrid document & chunk store with incremental versioned lifecycle."""

    def __init__(
        self,
        db_path: Path | str,
        embedder: BaseEmbedder,
        chunker: ChunkerProtocol | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.embedder = embedder
        self.chunker: ChunkerProtocol = chunker or StructureAwareMarkdownChunker()
        self._lock = threading.RLock()

        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()
        self._restore_embedder_state()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _init_schema(self) -> None:
        with self._lock, self._conn:
            self._conn.execute("PRAGMA foreign_keys = ON;")
            if str(self.db_path) != ":memory:":
                self._conn.execute("PRAGMA journal_mode = WAL;")
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    source_path TEXT,
                    content TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    version INTEGER NOT NULL DEFAULT 1,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
                    chunk_index INTEGER NOT NULL,
                    section TEXT NOT NULL,
                    heading_path TEXT NOT NULL,
                    content TEXT NOT NULL,
                    token_count INTEGER NOT NULL,
                    char_start INTEGER NOT NULL,
                    char_end INTEGER NOT NULL,
                    embedding BLOB NOT NULL,
                    embedding_dim INTEGER NOT NULL,
                    doc_version INTEGER NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(doc_id);

                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                    chunk_id UNINDEXED,
                    doc_id UNINDEXED,
                    section,
                    heading_path,
                    content,
                    tokenize = 'porter unicode61'
                );

                CREATE TABLE IF NOT EXISTS index_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                """
            )

    def _restore_embedder_state(self) -> None:
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM index_meta WHERE key = 'embedder_state'"
            ).fetchone()
            if row is not None:
                try:
                    state = json.loads(row["value"])
                    self.embedder.load_state(state)
                except (ValueError, KeyError, TypeError):
                    pass

    def _save_embedder_state(self) -> None:
        state = self.embedder.export_state()
        if state is None:
            return
        serialized = json.dumps(state, separators=(",", ":"))
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO index_meta (key, value) VALUES ('embedder_state', ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                (serialized,),
            )

    def counts(self) -> tuple[int, int]:
        """Return (document_count, chunk_count)."""
        with self._lock:
            doc_count = int(self._conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0])
            chunk_count = int(self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
            return doc_count, chunk_count

    def upsert_document(
        self,
        doc_id: str,
        title: str,
        content: str,
        metadata: dict[str, Any] | None = None,
        source_path: str | None = None,
    ) -> DocumentUpsertResponse:
        """Create or incrementally update a document without rebuilding other documents."""
        meta = metadata or {}
        content_hash = compute_content_hash(title, content, meta)
        now = _utc_now_iso()

        with self._lock:
            existing = self._conn.execute(
                "SELECT version, content_hash FROM documents WHERE doc_id = ?",
                (doc_id,),
            ).fetchone()

            if existing is not None and existing["content_hash"] == content_hash:
                chunk_count = int(
                    self._conn.execute(
                        "SELECT COUNT(*) FROM chunks WHERE doc_id = ?", (doc_id,)
                    ).fetchone()[0]
                )
                return DocumentUpsertResponse(
                    doc_id=doc_id,
                    title=title,
                    status="unchanged",
                    version=int(existing["version"]),
                    chunk_count=chunk_count,
                    content_hash=content_hash,
                )

            if existing is None:
                new_version = 1
                status = "created"
            else:
                new_version = int(existing["version"]) + 1
                status = "updated"

            chunks = self.chunker.chunk_document(
                doc_id=doc_id,
                title=title,
                content=content,
                doc_version=new_version,
            )
            embed_inputs = [_embedding_text(c) for c in chunks]
            embeddings = self.embedder.embed_texts(embed_inputs) if chunks else np.zeros((0, self.embedder.dim), dtype=np.float32)

            with self._conn:
                if existing is None:
                    self._conn.execute(
                        """
                        INSERT INTO documents (
                            doc_id, title, source_path, content, content_hash,
                            version, metadata_json, created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            doc_id,
                            title,
                            source_path,
                            content,
                            content_hash,
                            new_version,
                            json.dumps(meta, sort_keys=True),
                            now,
                            now,
                        ),
                    )
                else:
                    # Remove only this document's previous chunks & FTS5 rows
                    self._conn.execute("DELETE FROM chunks_fts WHERE doc_id = ?", (doc_id,))
                    self._conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
                    self._conn.execute(
                        """
                        UPDATE documents
                        SET title = ?, source_path = COALESCE(?, source_path),
                            content = ?, content_hash = ?, version = ?,
                            metadata_json = ?, updated_at = ?
                        WHERE doc_id = ?
                        """,
                        (
                            title,
                            source_path,
                            content,
                            content_hash,
                            new_version,
                            json.dumps(meta, sort_keys=True),
                            now,
                            doc_id,
                        ),
                    )

                for idx, chunk in enumerate(chunks):
                    vec = embeddings[idx].astype(np.float32)
                    self._conn.execute(
                        """
                        INSERT INTO chunks (
                            chunk_id, doc_id, chunk_index, section, heading_path,
                            content, token_count, char_start, char_end,
                            embedding, embedding_dim, doc_version
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            chunk.chunk_id,
                            chunk.doc_id,
                            chunk.chunk_index,
                            chunk.section,
                            chunk.heading_path,
                            chunk.content,
                            chunk.token_count,
                            chunk.char_start,
                            chunk.char_end,
                            vec.tobytes(),
                            int(vec.shape[0]),
                            chunk.doc_version,
                        ),
                    )
                    self._conn.execute(
                        """
                        INSERT INTO chunks_fts (chunk_id, doc_id, section, heading_path, content)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (
                            chunk.chunk_id,
                            chunk.doc_id,
                            chunk.section,
                            chunk.heading_path,
                            chunk.content,
                        ),
                    )

            return DocumentUpsertResponse(
                doc_id=doc_id,
                title=title,
                status=status,
                version=new_version,
                chunk_count=len(chunks),
                content_hash=content_hash,
            )

    def delete_document(self, doc_id: str) -> DocumentDeleteResponse:
        """Delete a document and atomically remove its chunks and FTS5 entries."""
        with self._lock:
            existing = self._conn.execute(
                "SELECT 1 FROM documents WHERE doc_id = ?", (doc_id,)
            ).fetchone()
            if existing is None:
                return DocumentDeleteResponse(doc_id=doc_id, deleted=False, removed_chunks=0)

            chunk_count = int(
                self._conn.execute(
                    "SELECT COUNT(*) FROM chunks WHERE doc_id = ?", (doc_id,)
                ).fetchone()[0]
            )
            with self._conn:
                self._conn.execute("DELETE FROM chunks_fts WHERE doc_id = ?", (doc_id,))
                self._conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
                self._conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))

            return DocumentDeleteResponse(
                doc_id=doc_id,
                deleted=True,
                removed_chunks=chunk_count,
            )

    def ingest_directory(
        self,
        corpus_dir: Path | str,
        *,
        fit_embedder: bool = True,
    ) -> list[DocumentUpsertResponse]:
        """Ingest all Markdown files from a directory; fits local embedder on cold start."""
        directory = Path(corpus_dir)
        md_files = sorted(directory.glob("*.md"))
        if not md_files:
            return []

        docs_to_load: list[tuple[str, str, str, dict[str, Any], str]] = []
        for path in md_files:
            content = path.read_text(encoding="utf-8")
            doc_id = path.stem
            h1_match = _FIRST_H1_RE.search(content)
            title = h1_match.group(1).strip() if h1_match else doc_id.replace("-", " ").title()
            metadata = {"source_file": path.name, "format": "markdown"}
            docs_to_load.append((doc_id, title, content, metadata, str(path)))

        doc_count, _ = self.counts()
        if fit_embedder and doc_count == 0:
            preview_texts: list[str] = []
            for doc_id, title, content, _, _ in docs_to_load:
                for chunk in self.chunker.chunk_document(doc_id, title, content, doc_version=1):
                    preview_texts.append(_embedding_text(chunk))
            if preview_texts:
                self.embedder.fit(preview_texts)
                self._save_embedder_state()

        results: list[DocumentUpsertResponse] = []
        for doc_id, title, content, metadata, source_path in docs_to_load:
            results.append(
                self.upsert_document(
                    doc_id=doc_id,
                    title=title,
                    content=content,
                    metadata=metadata,
                    source_path=source_path,
                )
            )
        return results

    def list_documents(self) -> list[DocumentSummary]:
        """Return summary records for all indexed documents ordered by doc_id."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT
                    d.doc_id, d.title, d.source_path, d.content_hash,
                    d.version, d.metadata_json, d.created_at, d.updated_at,
                    COUNT(c.chunk_id) AS chunk_count
                FROM documents d
                LEFT JOIN chunks c ON c.doc_id = d.doc_id
                GROUP BY d.doc_id
                ORDER BY d.doc_id ASC
                """
            ).fetchall()

        return [
            DocumentSummary(
                doc_id=row["doc_id"],
                title=row["title"],
                source_path=row["source_path"],
                content_hash=row["content_hash"],
                version=int(row["version"]),
                chunk_count=int(row["chunk_count"]),
                metadata=json.loads(row["metadata_json"] or "{}"),
                created_at=row["created_at"],
                updated_at=row["updated_at"],
            )
            for row in rows
        ]

    def get_document(self, doc_id: str) -> DocumentDetail | None:
        """Fetch full document details and all of its indexed chunks."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM documents WHERE doc_id = ?", (doc_id,)
            ).fetchone()
            if row is None:
                return None

            chunk_rows = self._conn.execute(
                """
                SELECT c.*, d.title AS doc_title
                FROM chunks c
                JOIN documents d ON d.doc_id = c.doc_id
                WHERE c.doc_id = ?
                ORDER BY c.chunk_index ASC
                """,
                (doc_id,),
            ).fetchall()

        chunks = [self._row_to_chunk(r) for r in chunk_rows]
        return DocumentDetail(
            doc_id=row["doc_id"],
            title=row["title"],
            source_path=row["source_path"],
            content=row["content"],
            content_hash=row["content_hash"],
            version=int(row["version"]),
            chunk_count=len(chunks),
            metadata=json.loads(row["metadata_json"] or "{}"),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            chunks=chunks,
        )

    def search_bm25(self, query: str, top_k: int = 20) -> list[tuple[ChunkRecord, float]]:
        """Query the SQLite FTS5 BM25 index and return (chunk, positive_bm25_score)."""
        fts_query = build_fts_query(query)
        if not fts_query:
            return []

        with self._lock:
            rows = self._conn.execute(
                """
                SELECT
                    c.chunk_id, c.doc_id, d.title AS doc_title, c.chunk_index,
                    c.section, c.heading_path, c.content, c.token_count,
                    c.char_start, c.char_end, c.doc_version,
                    bm25(chunks_fts, 0.0, 0.0, 1.5, 2.0, 1.0) AS raw_bm25
                FROM chunks_fts
                JOIN chunks c ON c.chunk_id = chunks_fts.chunk_id
                JOIN documents d ON d.doc_id = c.doc_id
                WHERE chunks_fts MATCH ?
                ORDER BY raw_bm25 ASC
                LIMIT ?
                """,
                (fts_query, top_k),
            ).fetchall()

        results: list[tuple[ChunkRecord, float]] = []
        for row in rows:
            # SQLite FTS5 bm25 returns negative values (more negative = stronger match)
            score = max(0.0, -float(row["raw_bm25"]))
            results.append((self._row_to_chunk(row), score))
        return results

    def search_dense(
        self, query_vector: np.ndarray, top_k: int = 20
    ) -> list[tuple[ChunkRecord, float]]:
        """Compute exact cosine similarity against persisted float32 chunk embeddings."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT
                    c.chunk_id, c.doc_id, d.title AS doc_title, c.chunk_index,
                    c.section, c.heading_path, c.content, c.token_count,
                    c.char_start, c.char_end, c.doc_version,
                    c.embedding, c.embedding_dim
                FROM chunks c
                JOIN documents d ON d.doc_id = c.doc_id
                """
            ).fetchall()

        if not rows:
            return []

        q_vec = np.asarray(query_vector, dtype=np.float32)
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm > 1e-12:
            q_vec = q_vec / q_norm

        dim = int(q_vec.shape[0])
        valid_rows: list[sqlite3.Row] = []
        vectors: list[np.ndarray] = []
        for row in rows:
            if int(row["embedding_dim"]) != dim:
                continue
            vec = np.frombuffer(row["embedding"], dtype=np.float32)
            valid_rows.append(row)
            vectors.append(vec)

        if not vectors:
            return []

        mat = np.vstack(vectors)
        scores = mat @ q_vec
        k = min(top_k, len(scores))
        top_indices = np.argsort(-scores, kind="stable")[:k]

        return [
            (self._row_to_chunk(valid_rows[int(idx)]), float(scores[int(idx)]))
            for idx in top_indices
        ]

    @staticmethod
    def _row_to_chunk(row: sqlite3.Row) -> ChunkRecord:
        return ChunkRecord(
            chunk_id=row["chunk_id"],
            doc_id=row["doc_id"],
            doc_title=row["doc_title"],
            chunk_index=int(row["chunk_index"]),
            section=row["section"],
            heading_path=row["heading_path"],
            content=row["content"],
            token_count=int(row["token_count"]),
            char_start=int(row["char_start"]),
            char_end=int(row["char_end"]),
            doc_version=int(row["doc_version"]),
        )


def build_chunker(
    strategy: str = "structure_aware",
    *,
    max_words: int = 140,
    overlap_words: int = 25,
) -> ChunkerProtocol:
    """Create the configured chunker implementation."""
    if strategy == "fixed_window":
        return FixedWindowChunker(max_words=max_words, overlap_words=overlap_words)
    return StructureAwareMarkdownChunker(max_words=max_words, overlap_words=overlap_words)
