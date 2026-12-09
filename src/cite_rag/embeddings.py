"""Deterministic local TF-IDF-SVD + subword hashed embedder and optional OpenAI-compatible client."""

from __future__ import annotations

import base64
import hashlib
import math
import re
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Sequence
from typing import Any

import httpx
import numpy as np

from cite_rag.config import Settings

TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-./][a-z0-9]+)*")

STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "has",
        "have",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "may",
        "must",
        "of",
        "on",
        "or",
        "our",
        "should",
        "that",
        "the",
        "their",
        "there",
        "these",
        "they",
        "this",
        "to",
        "us",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "you",
        "your",
    }
)


def simple_stem(token: str) -> str:
    """Lightweight deterministic suffix stemmer for English technical prose."""
    if len(token) <= 3 or any(ch.isdigit() for ch in token):
        return token
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    for suffix in ("ation", "ition", "ment", "ness", "ing", "ied", "ed", "es", "ly", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            if suffix == "s" and token.endswith("ss"):
                continue
            return token[: -len(suffix)]
    return token


def tokenize(text: str, *, remove_stopwords: bool = False) -> list[str]:
    """Extract normalized alphanumeric tokens (preserving hyphenated identifiers like sev-1)."""
    tokens = TOKEN_RE.findall(text.lower())
    if remove_stopwords:
        return [tok for tok in tokens if tok not in STOPWORDS and len(tok) > 1]
    return tokens


def _hash_feature(feature: str, dim: int) -> tuple[int, float]:
    """Deterministically map a string feature to (bucket_index, signed_unit)."""
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    raw = int.from_bytes(digest, "little")
    bucket = raw % dim
    sign = 1.0 if ((raw >> 63) & 1) == 0 else -1.0
    return bucket, sign


def _extract_svd_terms(text: str) -> list[str]:
    """Extract stemmed unigrams and bigrams for TF-IDF-SVD latent semantic projection."""
    tokens = tokenize(text, remove_stopwords=True)
    stems = [simple_stem(t) for t in tokens]
    terms: list[str] = list(stems)
    for i in range(len(stems) - 1):
        terms.append(f"{stems[i]}_{stems[i + 1]}")
    return terms


def _l2_normalize_rows(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return (mat / norms).astype(np.float32)


class BaseEmbedder(ABC):
    """Abstract interface for dense vector embedders."""

    dim: int
    mode: str

    @abstractmethod
    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        """Return float32 L2-normalized embeddings of shape (len(texts), dim)."""

    def embed_query(self, query: str) -> np.ndarray:
        """Return a single float32 L2-normalized embedding of shape (dim,)."""
        vecs = self.embed_texts([query])
        return vecs[0]

    def fit(self, texts: Sequence[str]) -> None:  # noqa: B027
        """Optional corpus adaptation hook (no-op for external APIs)."""

    def export_state(self) -> dict[str, Any] | None:
        """Serialize fitted parameters if applicable."""
        return None

    def load_state(self, state: dict[str, Any] | None) -> None:  # noqa: B027
        """Restore fitted parameters if applicable."""


class LocalSemanticEmbedder(BaseEmbedder):
    """Zero-secret deterministic dense embedder combining corpus TF-IDF-SVD + signed subword hashing.

    The vector space is split into two orthogonal blocks when fitted:
    - [0 : svd_k]: Latent semantic projection via corpus-fitted TF-IDF + Truncated SVD
    - [svd_k : dim]: Signed feature hashing over tokens, stems, bigrams, and char 3-4 grams

    This allows incremental document upserts and OOV queries to embed cleanly without
    requiring a full index rebuild, while still benefiting from latent semantic structure.
    """

    def __init__(self, dim: int = 384, max_svd_dim: int = 96, max_vocab: int = 4000) -> None:
        if dim < 32:
            raise ValueError("embedding dim must be >= 32")
        self.dim = dim
        self.max_svd_dim = min(max_svd_dim, dim // 2)
        self.max_vocab = max_vocab
        self.mode = "local-tfidf-svd-hashed"

        self._vocab: dict[str, int] = {}
        self._idf: np.ndarray | None = None
        self._components: np.ndarray | None = None  # shape (k, vocab_size)

    @property
    def is_fitted(self) -> bool:
        return self._components is not None and self._idf is not None and len(self._vocab) > 0

    def fit(self, texts: Sequence[str]) -> None:
        """Fit smoothed IDF weights and truncated SVD latent components on a corpus."""
        if len(texts) < 3:
            self._vocab = {}
            self._idf = None
            self._components = None
            return

        doc_term_counts: list[Counter[str]] = []
        df: Counter[str] = Counter()
        for text in texts:
            counts = Counter(_extract_svd_terms(text))
            doc_term_counts.append(counts)
            for term in counts:
                df[term] += 1

        n_docs = len(texts)
        max_df = max(2, int(0.88 * n_docs))
        # Keep informative terms sorted deterministically by (-df, term)
        candidates = [
            (term, freq)
            for term, freq in df.items()
            if freq <= max_df and len(term) >= 2
        ]
        candidates.sort(key=lambda item: (-item[1], item[0]))
        selected = candidates[: self.max_vocab]
        if len(selected) < 4:
            self._vocab = {}
            self._idf = None
            self._components = None
            return

        vocab = {term: idx for idx, (term, _) in enumerate(selected)}
        idf = np.array(
            [math.log((1.0 + n_docs) / (1.0 + freq)) + 1.0 for _, freq in selected],
            dtype=np.float32,
        )

        # Build L2-normalized TF-IDF matrix (n_docs, vocab_size)
        mat = np.zeros((n_docs, len(vocab)), dtype=np.float32)
        for row_idx, counts in enumerate(doc_term_counts):
            for term, tf in counts.items():
                col_idx = vocab.get(term)
                if col_idx is not None:
                    mat[row_idx, col_idx] = (1.0 + math.log(tf)) * idf[col_idx]
        mat = _l2_normalize_rows(mat)

        # Compact SVD; deterministic sign convention on right singular vectors
        _, singular_values, vt = np.linalg.svd(mat, full_matrices=False)
        k = min(self.max_svd_dim, int(np.sum(singular_values > 1e-6)), vt.shape[0])
        if k < 2:
            self._vocab = {}
            self._idf = None
            self._components = None
            return

        components = vt[:k].astype(np.float32)
        # Canonicalize sign of each component so state is platform-deterministic
        for i in range(k):
            pivot = int(np.argmax(np.abs(components[i])))
            if components[i, pivot] < 0:
                components[i] *= -1.0

        self._vocab = vocab
        self._idf = idf
        self._components = components

    def _hashed_vector(self, text: str, hash_dim: int) -> np.ndarray:
        vec = np.zeros(hash_dim, dtype=np.float32)
        tokens = tokenize(text, remove_stopwords=True)
        if not tokens:
            tokens = tokenize(text, remove_stopwords=False)
        if not tokens:
            return vec

        stems = [simple_stem(tok) for tok in tokens]
        features: Counter[tuple[str, float]] = Counter()

        # Weighted unigrams + stems
        for tok, stem in zip(tokens, stems, strict=True):
            features[(f"w:{tok}", 1.0)] += 1
            if stem != tok:
                features[(f"s:{stem}", 0.75)] += 1
            # Character 3-grams and 4-grams for morphological resilience
            if len(tok) >= 4:
                padded = f"<{tok}>"
                for n in (3, 4):
                    for i in range(len(padded) - n + 1):
                        features[(f"c{n}:{padded[i : i + n]}", 0.25)] += 1

        # Stemmed bigrams
        for i in range(len(stems) - 1):
            features[(f"b:{stems[i]}_{stems[i + 1]}", 0.65)] += 1

        for (feat, weight), count in features.items():
            bucket, sign = _hash_feature(feat, hash_dim)
            vec[bucket] += sign * weight * (1.0 + math.log(count))

        norm = float(np.linalg.norm(vec))
        if norm > 1e-12:
            vec /= norm
        return vec

    def _svd_vector(self, text: str) -> np.ndarray:
        assert self._components is not None and self._idf is not None
        counts = Counter(_extract_svd_terms(text))
        tfidf = np.zeros(len(self._vocab), dtype=np.float32)
        for term, tf in counts.items():
            idx = self._vocab.get(term)
            if idx is not None:
                tfidf[idx] = (1.0 + math.log(tf)) * self._idf[idx]
        norm = float(np.linalg.norm(tfidf))
        if norm <= 1e-12:
            return np.zeros(self._components.shape[0], dtype=np.float32)
        tfidf /= norm
        proj = self._components @ tfidf
        p_norm = float(np.linalg.norm(proj))
        if p_norm > 1e-12:
            proj /= p_norm
        return proj.astype(np.float32)

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)

        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        if self.is_fitted and self._components is not None:
            k = self._components.shape[0]
            hash_dim = self.dim - k
            for i, text in enumerate(texts):
                v_svd = self._svd_vector(text)
                v_hash = self._hashed_vector(text, hash_dim)
                out[i, :k] = 0.65 * v_svd
                out[i, k:] = 0.76 * v_hash
        else:
            for i, text in enumerate(texts):
                out[i] = self._hashed_vector(text, self.dim)

        return _l2_normalize_rows(out)

    def export_state(self) -> dict[str, Any] | None:
        if not self.is_fitted or self._idf is None or self._components is None:
            return None
        return {
            "dim": self.dim,
            "vocab": self._vocab,
            "idf_b64": base64.b64encode(self._idf.astype(np.float32).tobytes()).decode("ascii"),
            "components_shape": list(self._components.shape),
            "components_b64": base64.b64encode(
                self._components.astype(np.float32).tobytes()
            ).decode("ascii"),
        }

    def load_state(self, state: dict[str, Any] | None) -> None:
        if not state:
            self._vocab = {}
            self._idf = None
            self._components = None
            return
        if int(state.get("dim", self.dim)) != self.dim:
            return
        vocab = {str(k): int(v) for k, v in state["vocab"].items()}
        idf = np.frombuffer(base64.b64decode(state["idf_b64"]), dtype=np.float32).copy()
        shape = tuple(int(x) for x in state["components_shape"])
        components = (
            np.frombuffer(base64.b64decode(state["components_b64"]), dtype=np.float32)
            .reshape(shape)
            .copy()
        )
        self._vocab = vocab
        self._idf = idf
        self._components = components


class OpenAICompatibleEmbedder(BaseEmbedder):
    """Optional OpenAI-compatible HTTP embedder activated via environment variables."""

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        model: str = "text-embedding-3-small",
        dim: int = 1536,
        timeout_seconds: float = 20.0,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.dim = dim
        self.timeout_seconds = timeout_seconds
        self.mode = "openai-compatible"

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {"model": self.model, "input": list(texts)}
        with httpx.Client(timeout=self.timeout_seconds) as client:
            resp = client.post(f"{self.base_url}/embeddings", headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()

        items = sorted(data["data"], key=lambda item: item["index"])
        mat = np.array([item["embedding"] for item in items], dtype=np.float32)
        self.dim = mat.shape[1]
        return _l2_normalize_rows(mat)


def build_embedder(settings: Settings) -> BaseEmbedder:
    """Factory that chooses OpenAI-compatible embeddings if configured, else local deterministic."""
    if settings.openai_embed_api_key:
        return OpenAICompatibleEmbedder(
            api_key=settings.openai_embed_api_key,
            base_url=settings.openai_embed_base_url,
            model=settings.openai_embed_model,
            dim=settings.embedding_dim,
            timeout_seconds=settings.openai_timeout_seconds,
        )
    return LocalSemanticEmbedder(dim=settings.embedding_dim)
