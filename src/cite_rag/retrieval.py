"""Hybrid retrieval pipeline: BM25 + Dense + Reciprocal Rank Fusion + Cross-Signal Reranker."""

from __future__ import annotations

import math
from dataclasses import dataclass

from cite_rag.embeddings import STOPWORDS, simple_stem, tokenize
from cite_rag.models import ChunkRecord, RetrievalMode, RetrievedChunk
from cite_rag.store import CiteRAGStore

# Domain synonym/acronym groups used for optional query expansion and paraphrase alignment
DOMAIN_EXPANSIONS: dict[str, tuple[str, ...]] = {
    "outage": ("incident", "sev-1", "downtime", "availability"),
    "down": ("outage", "incident", "sev-1", "unavailability"),
    "crash": ("incident", "outage", "sev-1"),
    "respond": ("acknowledgment", "response", "sla", "triage"),
    "acknowledge": ("acknowledgment", "response", "sla"),
    "page": ("pager", "on-call", "escalation", "paging"),
    "pager": ("on-call", "escalation", "acknowledgment"),
    "escalate": ("escalation", "on-call", "incident-commander"),
    "revert": ("rollback", "deployment", "canary"),
    "rollback": ("revert", "canary", "deployment", "release"),
    "deploy": ("deployment", "release", "canary", "rollout"),
    "throttle": ("rate-limit", "429", "quota", "burst"),
    "throttling": ("rate-limit", "429", "quota"),
    "429": ("rate-limit", "retry-after", "quota"),
    "jwt": ("oauth", "token", "authentication", "bearer"),
    "oauth": ("token", "authentication", "scope", "api-key"),
    "mfa": ("multi-factor", "sso", "authentication", "rbac"),
    "rbac": ("role", "permission", "least-privilege", "access"),
    "gdpr": ("privacy", "erasure", "deletion", "dsar", "export"),
    "ccpa": ("privacy", "deletion", "dsar", "export"),
    "erase": ("deletion", "purge", "erasure", "tombstone"),
    "delete": ("deletion", "erasure", "purge", "retention"),
    "refund": ("credit", "billing", "invoice", "prorated", "chargeback"),
    "chargeback": ("dispute", "refund", "billing"),
    "invoice": ("billing", "payment", "net-30", "overdue"),
    "backup": ("snapshot", "rpo", "rto", "disaster-recovery", "restore"),
    "restore": ("recovery", "rto", "rpo", "backup", "failover"),
    "failover": ("disaster-recovery", "rto", "rpo", "multi-region"),
    "vendor": ("third-party", "subprocessor", "procurement", "soc2"),
    "subprocessor": ("vendor", "third-party", "dpa", "risk"),
    "cab": ("change-advisory", "change-management", "approval", "freeze"),
    "freeze": ("change-freeze", "change-management", "emergency-change"),
    "llm": ("ai", "model", "governance", "red-team", "hallucination"),
    "prompt": ("ai", "model", "governance", "injection"),
    "pii": ("personal-data", "retention", "anonymize", "privacy", "redaction"),
    "audit": ("logs", "retention", "immutable", "compliance"),
    "secret": ("credential", "rotation", "kms", "key"),
    "overnight": ("off-hours", "comp-time", "22:00", "on-call"),
    "woken": ("pages", "off-hours", "on-call", "comp-time"),
    "cert": ("certificate", "tls", "acme", "renew"),
    "certs": ("certificate", "tls", "acme", "renew"),
    "questionnaire": ("caiq-lite", "vendor", "tier-2"),
    "dunning": ("overdue", "invoice", "billing"),
    "cli": ("command", "nsctl", "execute"),
}

# Build reverse-aware stemmed expansion lookup for paraphrase matching
_STEM_SYNONYMS: dict[str, set[str]] = {}
for _k, _vals in DOMAIN_EXPANSIONS.items():
    _ks = simple_stem(_k)
    _group = {_ks} | {simple_stem(v) for v in _vals}
    for _item in _group:
        _STEM_SYNONYMS.setdefault(_item, set()).update(_group)


def expand_query(query: str) -> str:
    """Expand a user query with domain-specific synonyms and acronym bridges."""
    raw_tokens = tokenize(query, remove_stopwords=False)
    existing_stems = {simple_stem(t) for t in raw_tokens}
    additions: list[str] = []
    seen_additions: set[str] = set()

    for tok in raw_tokens:
        stem = simple_stem(tok)
        candidates = DOMAIN_EXPANSIONS.get(tok) or DOMAIN_EXPANSIONS.get(stem)
        if not candidates:
            continue
        for term in candidates:
            term_stem = simple_stem(term)
            if term_stem not in existing_stems and term not in seen_additions:
                seen_additions.add(term)
                additions.append(term)

    if not additions:
        return query
    return f"{query} {' '.join(additions[:10])}"


def _content_stems(text: str) -> list[str]:
    tokens = tokenize(text, remove_stopwords=True)
    return [simple_stem(t) for t in tokens if t not in STOPWORDS]


def _stem_pairs(stems: list[str]) -> set[tuple[str, str]]:
    return {(stems[i], stems[i + 1]) for i in range(len(stems) - 1)}


def _compute_lexical_signals(query: str, chunk: ChunkRecord) -> tuple[float, float, float]:
    """Compute (lexical_overlap, heading_match, bigram_match) against the original query."""
    q_stems = _content_stems(query)
    if not q_stems:
        return 0.0, 0.0, 0.0

    q_unique = list(dict.fromkeys(q_stems))
    body_stems = _content_stems(f"{chunk.heading_path} {chunk.section.replace('-', ' ')} {chunk.content}")
    body_set = set(body_stems)
    heading_set = set(_content_stems(f"{chunk.heading_path} {chunk.section.replace('-', ' ')}"))

    exact_hits = 0.0
    heading_hits = 0.0
    for qs in q_unique:
        if qs in body_set:
            exact_hits += 1.0
        elif any(syn in body_set for syn in _STEM_SYNONYMS.get(qs, ())):
            exact_hits += 0.65

        if qs in heading_set:
            heading_hits += 1.0
        elif any(syn in heading_set for syn in _STEM_SYNONYMS.get(qs, ())):
            heading_hits += 0.55

    lexical_overlap = min(1.0, exact_hits / len(q_unique))
    heading_match = min(1.0, heading_hits / len(q_unique))

    q_pairs = _stem_pairs(q_stems)
    if q_pairs:
        body_pairs = _stem_pairs(body_stems)
        bigram_match = len(q_pairs & body_pairs) / len(q_pairs)
    else:
        bigram_match = 0.0

    return lexical_overlap, heading_match, bigram_match


@dataclass(slots=True)
class RetrievalResult:
    """Output bundle from the retrieval stage."""

    query: str
    effective_query: str
    mode: RetrievalMode
    chunks: list[RetrievedChunk]


class HybridRetriever:
    """Hybrid BM25 + Dense retriever with Reciprocal Rank Fusion and Cross-Signal Reranking."""

    def __init__(self, store: CiteRAGStore, rrf_k: int = 60) -> None:
        self.store = store
        self.rrf_k = rrf_k

    def retrieve(
        self,
        query: str,
        *,
        mode: RetrievalMode = "hybrid_rerank",
        top_k: int = 5,
        query_expansion: bool = True,
    ) -> RetrievalResult:
        """Execute retrieval according to the requested mode."""
        effective_query = expand_query(query) if query_expansion else query
        pool_size = max(top_k * 5, 25)

        bm25_hits: list[tuple[ChunkRecord, float]] = []
        dense_hits: list[tuple[ChunkRecord, float]] = []

        if mode in {"bm25", "hybrid_rrf", "hybrid_rerank"}:
            bm25_hits = self.store.search_bm25(effective_query, top_k=pool_size)

        if mode in {"dense", "hybrid_rrf", "hybrid_rerank"}:
            query_vec = self.store.embedder.embed_query(effective_query)
            dense_hits = self.store.search_dense(query_vec, top_k=pool_size)

        # Build candidate map keyed by chunk_id
        chunks_by_id: dict[str, ChunkRecord] = {}
        bm25_scores: dict[str, float] = {}
        bm25_ranks: dict[str, int] = {}
        dense_scores: dict[str, float] = {}
        dense_ranks: dict[str, int] = {}

        for rank, (chunk, score) in enumerate(bm25_hits, start=1):
            chunks_by_id[chunk.chunk_id] = chunk
            bm25_scores[chunk.chunk_id] = score
            bm25_ranks[chunk.chunk_id] = rank

        for rank, (chunk, score) in enumerate(dense_hits, start=1):
            chunks_by_id[chunk.chunk_id] = chunk
            dense_scores[chunk.chunk_id] = score
            dense_ranks[chunk.chunk_id] = rank

        if not chunks_by_id:
            return RetrievalResult(
                query=query,
                effective_query=effective_query,
                mode=mode,
                chunks=[],
            )

        max_rrf = 2.0 / (self.rrf_k + 1.0)
        scored: list[RetrievedChunk] = []

        for cid, chunk in chunks_by_id.items():
            b_score = bm25_scores.get(cid, 0.0)
            d_score = max(0.0, dense_scores.get(cid, 0.0))

            rrf = 0.0
            if cid in bm25_ranks:
                rrf += 1.0 / (self.rrf_k + bm25_ranks[cid])
            if cid in dense_ranks:
                rrf += 1.0 / (self.rrf_k + dense_ranks[cid])

            lex_ov, head_match, bigram_match = _compute_lexical_signals(query, chunk)

            # Calibrated cross-signal rerank score in [0, 1]
            bm25_sat = b_score / (b_score + 8.0) if b_score > 0.0 else 0.0
            rrf_norm = min(1.0, rrf / max_rrf) if max_rrf > 0 else 0.0
            cross_agree = math.sqrt(max(0.0, d_score) * max(0.0, bm25_sat))

            rerank_score = (
                0.24 * rrf_norm
                + 0.22 * d_score
                + 0.14 * bm25_sat
                + 0.16 * lex_ov
                + 0.12 * head_match
                + 0.06 * bigram_match
                + 0.06 * cross_agree
            )

            if mode == "dense":
                final_score = d_score
            elif mode == "bm25":
                final_score = b_score
            elif mode == "hybrid_rrf":
                final_score = rrf
            else:
                final_score = rerank_score

            scored.append(
                RetrievedChunk(
                    chunk=chunk,
                    score=round(final_score, 6),
                    bm25_score=round(b_score, 6),
                    dense_score=round(d_score, 6),
                    rrf_score=round(rrf, 6),
                    rerank_score=round(rerank_score, 6),
                    lexical_overlap=round(lex_ov, 4),
                    heading_match=round(head_match, 4),
                )
            )

        scored.sort(key=lambda item: (-item.score, -item.lexical_overlap, item.chunk.chunk_id))
        return RetrievalResult(
            query=query,
            effective_query=effective_query,
            mode=mode,
            chunks=scored[:top_k],
        )
