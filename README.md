# Citation-First RAG

[![CI](https://github.com/omid511/cite-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/omid511/cite-rag/actions/workflows/ci.yml)
[![CD](https://github.com/omid511/cite-rag/actions/workflows/cd.yml/badge.svg)](https://github.com/omid511/cite-rag/actions/workflows/cd.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Ask questions about local Markdown policies and inspect the cited source sections. CiteRAG combines SQLite FTS5 with dense retrieval, reranks the results, and refuses when the retrieved evidence doesn't meet its grounding thresholds. The default demo needs no LLM credentials and uses a synthetic policy corpus.

---

## Demo

[![A SEV-1 policy question answered with the supporting citation](docs/demo.webp)](https://github.com/omid511/cite-rag/releases/download/v0.1.2/demo.mp4)

[Watch the demo (MP4)](https://github.com/omid511/cite-rag/releases/download/v0.1.2/demo.mp4)

---

## Key Capabilities

- **Structure-Aware Markdown Chunking**: Preserves full heading hierarchy (`heading_path`), citation-safe section slugs, code fences, and strict word-boundary overlap without mid-word splits.
- **SQLite + FTS5 Hybrid Store with Versioned Document Lifecycle**: Persists documents, version numbers, SHA-256 content hashes, FTS5 BM25 indexes, and L2-normalized float32 dense embeddings in a single transactional SQLite store. Updating or deleting a document atomically replaces or removes *only* that document's chunks and FTS5 entries—no full rebuilds.
- **Zero-Secret Deterministic Dense Embeddings (+ Optional OpenAI-Compatible API)**: Combines corpus-fitted TF-IDF + Truncated SVD latent semantic components with signed subword/bigram feature hashing so incremental upserts and out-of-vocabulary queries work deterministically offline.
- **Hybrid Retrieval + Cross-Signal Reranking**: Fuses BM25 and dense cosine candidates via Reciprocal Rank Fusion (RRF), then reranks using lexical overlap, heading alignment, bigram coherence, and cross-modality agreement, with an explicit domain query expansion toggle.
- **Strict Citation-First Engine & Refusal Gate**: Every emitted claim carries an inline `[doc_id:section]` citation verified post-hoc against retrieved chunks. When evidence confidence, subject coverage, or named-entity/acronym grounding falls below threshold, CiteRAG **refuses explicitly** with zero fabricated citations.
- **Interactive Web UI & Reproducible Evaluation Harness**: Single-page dark/light UI served directly by FastAPI at `/` with clickable `[doc_id:section]` citation pills, live document version management, and an Evaluation Scorecard backed by `eval/results.json`.

---

## Architecture

```mermaid
flowchart LR
    DOCS["Enterprise Markdown SOPs"] --> CHUNK["Structure-Aware Chunker"]
    CHUNK --> STORE["SQLite Store: Docs + Chunks + FTS5 + Embeddings"]
    Q["User Query"] --> EXP["Optional Query Expansion"]
    EXP --> BM25["SQLite FTS5 BM25"]
    EXP --> DENSE["Dense Cosine Search"]
    STORE --> BM25
    STORE --> DENSE
    BM25 --> RRF["Reciprocal Rank Fusion"]
    DENSE --> RRF
    RRF --> RERANK["Cross-Signal Reranker"]
    RERANK --> GATE["Evidence & Entity Refusal Gate"]
    GATE -->|"Below Threshold"| REFUSE["Explicit Refusal (0 Citations)"]
    GATE -->|"Verified Evidence"| GEN["Grounded Synthesizer / Optional LLM"]
    GEN --> VERIFY["Post-Hoc Citation Verifier"]
    VERIFY --> API["FastAPI API + Web UI"]
```

---

## Reproducible Ablation Evaluation

Evaluated across **38 curated enterprise queries** (`eval/questions.json`: **30 answerable** across 12 synthetic Northstar Cloud SOP/policy/runbook documents + **8 adversarial out-of-scope** questions testing refusal precision) via `.venv/bin/python eval/run_eval.py`.

| Configuration | Chunks | Recall@1 | Recall@3 | Recall@5 | MRR | Citation Groundedness | Refusal Accuracy | p50 (ms) | p95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dense Only (Fixed Window) | 36 | 96.7% | 100.0% | 100.0% | 0.983 | 98.3% | 100.0% | 6.41 | 7.12 |
| BM25 Only (Fixed Window) | 36 | 100.0% | 100.0% | 100.0% | 1.000 | 98.3% | 100.0% | 6.00 | 6.96 |
| Hybrid RRF (Fixed Window) | 36 | 100.0% | 100.0% | 100.0% | 1.000 | 98.3% | 100.0% | 8.21 | 8.99 |
| **Hybrid RRF + Rerank + Structure-Aware** | **58** | **100.0%** | **100.0%** | **100.0%** | **1.000** | **100.0%** | **100.0%** | **7.14** | **7.94** |

**Key findings from the measured ablation (`eval/results.json`):**
- **Structure-aware section chunking + cross-signal reranking** reaches **100.0% Recall@1**, **1.000 MRR**, **100.0% Citation Groundedness**, and **100.0% Refusal Accuracy** (0 false refusals, 8/8 out-of-scope refusals) at **7.14 ms p50 / 7.94 ms p95**.
- Fixed-window baselines drop to **98.3% Citation Groundedness** because uniform word windows split policy sections mid-context, and Dense-only drops to **96.7% Recall@1 (0.983 MRR)** on paraphrase queries where cross-signal reranking and query expansion recover rank-1 precision.

---

## Quickstart (Zero Secrets Required)

```bash
# 1. Create Python 3.12 environment and install dependencies
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e ".[dev]"

# 2. Run the reproducible ablation harness (writes eval/results.json)
.venv/bin/python eval/run_eval.py

# 3. Start the FastAPI server + Web UI (auto-ingests data/corpus/ on cold start)
.venv/bin/cite-rag serve --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000** in your browser to explore:
- **Ask & Verify**: Query the knowledge base, switch retrieval modes live, test out-of-scope refusal, and click inline `[doc_id:section]` pills to highlight source chunks.
- **Document Lifecycle**: Inspect chunk provenance, publish new documents, upsert version updates (`v1 -> v2`), or delete documents live and observe instant query updates.
- **Evaluation Scorecard**: Inspect live ablation metrics loaded from `GET /eval/latest`.

### CLI Usage

```bash
# Ingest Markdown files explicitly
.venv/bin/cite-rag ingest --corpus data/corpus --db data/cite_rag.db

# Ask a grounded question from the terminal
.venv/bin/cite-rag query "What is the acknowledgment SLA for a SEV-1 outage?"

# Test the refusal gate on an out-of-scope question
.venv/bin/cite-rag query "What is the company policy for employee pet insurance reimbursement?"
```

### Optional OpenAI-Compatible Mode

CiteRAG runs 100% offline by default. To enable OpenAI-compatible embeddings and/or LLM synthesis (OpenAI, vLLM, Ollama, LiteLLM, etc.), set environment variables:

```bash
export CITERAG_EMBED_API_KEY="sk-..."
export CITERAG_EMBED_BASE_URL="https://api.openai.com/v1"
export CITERAG_EMBED_MODEL="text-embedding-3-small"

export CITERAG_LLM_API_KEY="sk-..."
export CITERAG_LLM_BASE_URL="https://api.openai.com/v1"
export CITERAG_LLM_MODEL="gpt-4o-mini"
```

---

## Docker

Pull the published multi-tagged container image directly from GitHub Container Registry:

```bash
docker pull ghcr.io/omid511/cite-rag:latest
docker run --rm -p 127.0.0.1:8000:8000 ghcr.io/omid511/cite-rag:latest
```

Or build locally:

```bash
docker build -t cite-rag .
docker run --rm -p 127.0.0.1:8000:8000 cite-rag
```

---

## API Endpoints

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Interactive single-page Web UI |
| `GET` | `/health` | Service health, index counts, and active embedder/generator modes |
| `GET` | `/documents` | List all indexed documents with version, chunk count, and content hash |
| `GET` | `/documents/{doc_id}` | Retrieve full document source and all indexed chunks with provenance |
| `POST` | `/documents` | Incremental create/update upsert (bumps version & replaces only that doc's chunks) |
| `DELETE` | `/documents/{doc_id}` | Atomically delete a document and purge its chunks + FTS5 entries |
| `POST` | `/query` | Hybrid retrieval + strict citation-grounded synthesis or explicit refusal |
| `GET` | `/eval/latest` | Latest ablation evaluation report from `eval/results.json` |

---

## Project Layout

```text
cite-rag/
├── .github/workflows/
│   ├── ci.yml                    # Ruff lint + Pytest + Eval + Docker build check
│   └── cd.yml                    # GHCR image publish + tag-triggered GitHub Releases
├── Dockerfile
├── LICENSE                       # MIT
├── pyproject.toml
├── data/corpus/                  # 12 original synthetic enterprise SOP/policy/runbook docs
├── eval/
│   ├── questions.json            # 38 curated queries (30 answerable + 8 unanswerable)
│   ├── run_eval.py               # 4-config reproducible ablation harness
│   └── results.json              # Measured ablation metrics
├── src/cite_rag/
│   ├── api.py                    # FastAPI app & CiteRAGService facade
│   ├── chunker.py                # Structure-aware Markdown & fixed-window chunkers
│   ├── cli.py                    # CLI (`cite-rag ingest|query|serve`)
│   ├── config.py                 # Environment-backed runtime settings
│   ├── embeddings.py             # Local TF-IDF-SVD + subword hashed & OpenAI embedders
│   ├── generator.py              # Grounded citation synthesizer & strict refusal gate
│   ├── models.py                 # Pydantic domain & API schemas
│   ├── retrieval.py              # Hybrid BM25 + Dense + RRF + cross-signal reranker
│   ├── store.py                  # SQLite + FTS5 + persisted embeddings + versioned CRUD
│   └── static/index.html         # Dark/light interactive Web UI
└── tests/                        # Unit & integration tests
```

---

## Verification

```bash
.venv/bin/ruff check src tests eval
.venv/bin/pytest -q
.venv/bin/python eval/run_eval.py
```
