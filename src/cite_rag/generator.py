"""Evidence-grounded citation synthesizer, strict refusal gate, and optional OpenAI LLM mode."""

from __future__ import annotations

import re
from dataclasses import dataclass

import httpx

from cite_rag.config import Settings
from cite_rag.embeddings import STOPWORDS, simple_stem, tokenize
from cite_rag.models import Citation, QueryResponse, RetrievedChunk
from cite_rag.retrieval import _STEM_SYNONYMS, RetrievalResult

CITATION_TAG_RE = re.compile(r"\[([a-zA-Z0-9._-]+:[a-zA-Z0-9._-]+)\]")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")
_HEADING_LINE_RE = re.compile(r"^#{1,6}\s+")
_TABLE_SEP_RE = re.compile(r"^\|?[\s:-]+\|[\s|:-]*$")
_NUMBER_OR_CODE_RE = re.compile(r"\b(?:sev-\d|p\d{2}|net-\d+|\d+(?:\.\d+)?%?|\$\d[\d,]*)\b", re.I)

# Generic enterprise words that appear across nearly all SOPs and shouldn't alone pass refusal gating
GENERIC_DOMAIN_STEMS = frozenset(
    {
        "polic",
        "policy",
        "procedur",
        "procedure",
        "proces",
        "process",
        "guid",
        "guidelin",
        "guideline",
        "standard",
        "rul",
        "rule",
        "compan",
        "company",
        "organ",
        "organization",
        "northstar",
        "cloud",
        "enterpris",
        "enterprise",
        "system",
        "servic",
        "service",
        "team",
        "user",
        "custom",
        "customer",
        "client",
        "workspac",
        "workspace",
        "account",
        "plan",
        "requir",
        "require",
        "allow",
        "handl",
        "handle",
        "manag",
        "manage",
        "support",
        "provid",
        "provide",
        "includ",
        "include",
        "detail",
        "work",
        "use",
        "need",
        "long",
        "many",
        "much",
        "time",
        "tell",
        "explain",
        "describ",
        "describe",
        "list",
        "give",
        "current",
        "intern",
        "internal",
        "employe",
        "employee",
        "staff",
        "annual",
        "month",
        "monthly",
        "dail",
        "daily",
        "week",
        "day",
        "hour",
        "minut",
        "minute",
        "apply",
        "receiv",
        "receive",
        "pay",
        "sign",
        "limit",
        "allowanc",
        "allowance",
        "workload",
    }
)

_ENTITY_IGNORE = frozenset(
    {
        "northstar",
        "cloud",
        "i",
        "we",
        "our",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "how",
        "does",
        "do",
        "can",
        "is",
        "are",
        "the",
        "enterprise",
        "primary",
        "secondary",
        "tier",
        "cli",
        "api",
        "url",
        "id",
        "db",
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
        "friday",
        "saturday",
        "sunday",
    }
)


def _extract_named_entities(query: str) -> list[str]:
    """Extract mid-sentence proper nouns and acronyms that must be grounded in retrieved evidence."""
    words = re.findall(r"[A-Za-z0-9][A-Za-z0-9._-]*", query)
    entities: list[str] = []
    seen: set[str] = set()
    for idx, word in enumerate(words):
        low = word.lower()
        if low in _ENTITY_IGNORE or len(low) < 2:
            continue
        is_acronym = len(word) >= 2 and word.isupper() and any(ch.isalpha() for ch in word)
        is_mixed_code = any(ch.isupper() for ch in word) and any(ch.isdigit() for ch in word)
        is_mid_proper = idx > 0 and word[0].isupper() and any(ch.islower() for ch in word[1:])
        if is_acronym or is_mixed_code or is_mid_proper:
            stem = simple_stem(low)
            if stem not in seen:
                seen.add(stem)
                entities.append(stem)
    return entities


@dataclass(slots=True)
class EvidenceAssessment:
    """Diagnostics produced by the strict refusal gate."""

    confidence: float
    lexical_coverage: float
    specific_coverage: float
    should_refuse: bool
    refusal_reason: str | None


def _stem_in_set(stem: str, target_set: set[str]) -> float:
    if stem in target_set:
        return 1.0
    syns = _STEM_SYNONYMS.get(stem)
    if syns and any(s in target_set for s in syns):
        return 0.75
    return 0.0


def assess_evidence(
    query: str,
    retrieved: list[RetrievedChunk],
    *,
    min_confidence: float = 0.36,
    min_lexical_coverage: float = 0.25,
) -> EvidenceAssessment:
    """Evaluate whether retrieved evidence sufficiently supports answering the query."""
    if not retrieved:
        return EvidenceAssessment(
            confidence=0.0,
            lexical_coverage=0.0,
            specific_coverage=0.0,
            should_refuse=True,
            refusal_reason="No relevant passages were retrieved from the indexed knowledge base.",
        )

    q_tokens = tokenize(query, remove_stopwords=True)
    q_stems = list(dict.fromkeys(simple_stem(t) for t in q_tokens if t not in STOPWORDS))
    if not q_stems:
        return EvidenceAssessment(
            confidence=0.0,
            lexical_coverage=0.0,
            specific_coverage=0.0,
            should_refuse=True,
            refusal_reason="Query did not contain enough specific terms to match against the knowledge base.",
        )

    specific_stems = [s for s in q_stems if s not in GENERIC_DOMAIN_STEMS]
    weights = [0.25 if s in GENERIC_DOMAIN_STEMS else 1.0 for s in q_stems]
    total_weight = sum(weights)

    top_slice = retrieved[:3]
    chunk_stem_sets: list[set[str]] = []
    for item in top_slice:
        text = f"{item.chunk.heading_path} {item.chunk.section.replace('-', ' ')} {item.chunk.content}"
        stems = {simple_stem(t) for t in tokenize(text, remove_stopwords=True)}
        chunk_stem_sets.append(stems)

    # Best single-chunk weighted coverage & combined top-3 coverage
    best_chunk_cov = 0.0
    for c_set in chunk_stem_sets:
        matched = sum(w * _stem_in_set(s, c_set) for s, w in zip(q_stems, weights, strict=True))
        best_chunk_cov = max(best_chunk_cov, matched / total_weight)

    combined_set = set().union(*chunk_stem_sets)
    combined_cov = (
        sum(w * _stem_in_set(s, combined_set) for s, w in zip(q_stems, weights, strict=True))
        / total_weight
    )

    if specific_stems:
        top2_set = set().union(*chunk_stem_sets[:2])
        spec_hits = sum(_stem_in_set(s, top2_set) for s in specific_stems)
        specific_cov = spec_hits / len(specific_stems)
    else:
        specific_cov = best_chunk_cov

    # Verify proper-noun / acronym entities (prevents false positives on OOV entities like Bitcoin/HIPAA)
    named_entities = _extract_named_entities(query)
    if named_entities:
        ent_hits = sum(_stem_in_set(e, combined_set) for e in named_entities)
        entity_cov = ent_hits / len(named_entities)
    else:
        entity_cov = 1.0

    top1 = retrieved[0]
    bm25_sat = top1.bm25_score / (top1.bm25_score + 8.0) if top1.bm25_score > 0.0 else 0.0
    dense_sig = max(0.0, min(1.0, top1.dense_score))

    # Mode-agnostic calibrated retrieval strength
    if top1.dense_score > 0.0 and top1.bm25_score > 0.0:
        signal_strength = 0.45 * dense_sig + 0.35 * bm25_sat + 0.20 * min(1.0, top1.rerank_score * 1.4)
    elif top1.dense_score > 0.0:
        signal_strength = dense_sig
    else:
        signal_strength = bm25_sat

    confidence = min(
        1.0,
        (
            0.38 * best_chunk_cov
            + 0.14 * combined_cov
            + 0.28 * specific_cov
            + 0.20 * signal_strength
        )
        * (0.45 + 0.55 * entity_cov),
    )

    reasons: list[str] = []
    if named_entities and entity_cov < 0.45:
        reasons.append(
            f"named entity/acronym support ({entity_cov:.2f}) is below the grounding threshold (0.45)"
        )
    if specific_stems and specific_cov < 0.42:
        reasons.append(
            f"specific query subject coverage ({specific_cov:.2f}) is below the grounding threshold (0.42)"
        )
    if best_chunk_cov < min_lexical_coverage:
        reasons.append(
            f"evidence overlap ({best_chunk_cov:.2f}) is below minimum threshold ({min_lexical_coverage:.2f})"
        )
    if confidence < min_confidence:
        reasons.append(
            f"overall evidence confidence ({confidence:.2f}) is below threshold ({min_confidence:.2f})"
        )

    should_refuse = len(reasons) > 0
    reason_text = (
        "Insufficient verified evidence in the indexed knowledge base: " + "; ".join(reasons) + "."
        if should_refuse
        else None
    )

    return EvidenceAssessment(
        confidence=round(confidence, 4),
        lexical_coverage=round(best_chunk_cov, 4),
        specific_coverage=round(specific_cov, 4),
        should_refuse=should_refuse,
        refusal_reason=reason_text,
    )


def _format_markdown_table_rows(lines: list[str]) -> list[str]:
    """Convert Markdown table rows into readable natural-language factual statements."""
    rows: list[list[str]] = []
    for ln in lines:
        stripped = ln.strip()
        if not stripped.startswith("|") or _TABLE_SEP_RE.match(stripped):
            continue
        cells = [c.strip() for c in stripped.strip("|").split("|")]
        if any(cells):
            rows.append(cells)

    if len(rows) < 2:
        return []

    headers = rows[0]
    statements: list[str] = []
    for row in rows[1:]:
        pairs: list[str] = []
        for idx, cell in enumerate(row):
            if not cell:
                continue
            header = headers[idx] if idx < len(headers) else f"Field {idx + 1}"
            pairs.append(f"{header}: {cell}" if idx > 0 else cell)
        if pairs:
            statements.append(" — ".join([pairs[0], "; ".join(pairs[1:])]) if len(pairs) > 1 else pairs[0])
    return statements


def _extract_candidate_claims(content: str) -> list[str]:
    """Extract clean atomic factual statements from Markdown prose, bullets, and tables."""
    lines = content.splitlines()
    claims: list[str] = []
    table_buf: list[str] = []
    para_buf: list[str] = []
    in_fence = False

    def flush_table() -> None:
        if table_buf:
            claims.extend(_format_markdown_table_rows(table_buf))
            table_buf.clear()

    def flush_para() -> None:
        if not para_buf:
            return
        joined = " ".join(para_buf).strip()
        para_buf.clear()
        if not joined:
            return
        for sent in _SENTENCE_SPLIT_RE.split(joined):
            cleaned = re.sub(r"\s+", " ", sent).strip()
            if len(cleaned) >= 18:
                claims.append(cleaned)

    for raw_line in lines:
        line = raw_line.strip()
        if line.startswith("```"):
            flush_table()
            flush_para()
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        if not line:
            flush_table()
            flush_para()
            continue
        if _HEADING_LINE_RE.match(line):
            flush_table()
            flush_para()
            continue
        if line.startswith("|"):
            flush_para()
            table_buf.append(line)
            continue

        flush_table()
        # Indented sub-bullet -> attach to parent lead-in bullet ending with ':'
        sub_bullet_match = re.match(r"^\s{2,}(?:[-*+]|\d+\.)\s+(.+)$", raw_line)
        if sub_bullet_match and claims and claims[-1].rstrip().endswith((":", ";")):
            sub_text = re.sub(r"\s+", " ", sub_bullet_match.group(1)).strip().rstrip(".")
            sep = " " if claims[-1].rstrip().endswith(":") else "; "
            claims[-1] = f"{claims[-1].rstrip()}{sep}{sub_text};"
            continue

        # Bullet or numbered list item -> standalone claim
        bullet_match = re.match(r"^(?:[-*+]|\d+\.)\s+(.+)$", line)
        if bullet_match:
            flush_para()
            item_text = re.sub(r"\s+", " ", bullet_match.group(1)).strip()
            if len(item_text) >= 15:
                claims.append(item_text)
        else:
            para_buf.append(line)

    flush_table()
    flush_para()
    return [c.rstrip(";").strip() for c in claims]


def _clean_markdown_inline(text: str) -> str:
    """Strip heavy Markdown bold/code wrappers for cleaner prose while keeping content intact."""
    cleaned = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    cleaned = re.sub(r"`([^`]+)`", r"\1", cleaned)
    cleaned = cleaned.strip()
    if cleaned and cleaned[-1] not in ".!?":
        cleaned += "."
    return cleaned


def _make_citation(item: RetrievedChunk) -> Citation:
    tag = f"{item.chunk.doc_id}:{item.chunk.section}"
    snippet = item.chunk.content.strip()
    if len(snippet) > 360:
        snippet = snippet[:357].rsplit(" ", 1)[0] + "..."
    return Citation(
        tag=tag,
        doc_id=item.chunk.doc_id,
        doc_title=item.chunk.doc_title,
        section=item.chunk.section,
        heading_path=item.chunk.heading_path,
        chunk_id=item.chunk.chunk_id,
        doc_version=item.chunk.doc_version,
        snippet=snippet,
        score=item.score,
        bm25_score=item.bm25_score,
        dense_score=item.dense_score,
        rerank_score=item.rerank_score,
    )


def verify_citations(answer: str, chunk_map: dict[str, RetrievedChunk]) -> tuple[list[Citation], float]:
    """Verify inline [doc_id:section] citations against actually retrieved chunks.

    Returns (verified_citations_in_order, grounded_ratio).
    """
    seen_tags: set[str] = set()
    verified: list[Citation] = []

    for match in CITATION_TAG_RE.finditer(answer):
        tag = match.group(1)
        if tag in chunk_map and tag not in seen_tags:
            seen_tags.add(tag)
            verified.append(_make_citation(chunk_map[tag]))

    # Measure fraction of non-empty lines/sentences carrying at least one valid retrieved citation
    units = [ln.strip() for ln in answer.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    if not units:
        return verified, 0.0

    grounded_units = 0
    for unit in units:
        tags_in_unit = CITATION_TAG_RE.findall(unit)
        if any(t in chunk_map for t in tags_in_unit):
            grounded_units += 1

    return verified, round(grounded_units / len(units), 4)


class GroundedGenerator:
    """Strict citation-first answer engine with refusal gating and optional OpenAI-compatible LLM."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def generate(
        self,
        retrieval: RetrievalResult,
        *,
        latency_ms: float,
        min_confidence: float | None = None,
    ) -> QueryResponse:
        """Synthesize a strictly cited answer or refuse cleanly if evidence is insufficient."""
        threshold = min_confidence if min_confidence is not None else self.settings.min_confidence
        assessment = assess_evidence(
            retrieval.query,
            retrieval.chunks,
            min_confidence=threshold,
            min_lexical_coverage=self.settings.min_lexical_coverage,
        )

        if assessment.should_refuse:
            refusal_msg = (
                "I cannot answer this question reliably because the indexed documentation does not "
                "contain sufficient verified evidence to support a grounded response. "
                f"({assessment.refusal_reason})"
            )
            return QueryResponse(
                query=retrieval.query,
                expanded_query=(
                    retrieval.effective_query
                    if retrieval.effective_query != retrieval.query
                    else None
                ),
                mode=retrieval.mode,
                answer=refusal_msg,
                refused=True,
                refusal_reason=assessment.refusal_reason,
                confidence=assessment.confidence,
                lexical_coverage=assessment.lexical_coverage,
                grounded_ratio=1.0,
                citations=[],
                retrieved_chunks=retrieval.chunks,
                latency_ms=round(latency_ms, 2),
                generator_mode=self.settings.generator_mode,
            )

        # Build lookup from [doc_id:section] tag to best matching retrieved chunk
        chunk_map: dict[str, RetrievedChunk] = {}
        for item in retrieval.chunks:
            tag = f"{item.chunk.doc_id}:{item.chunk.section}"
            if tag not in chunk_map:
                chunk_map[tag] = item

        answer_text: str
        mode_used = self.settings.generator_mode

        if self.settings.openai_llm_api_key:
            try:
                answer_text = self._generate_with_openai(retrieval.query, retrieval.chunks[:4])
                verified, ratio = verify_citations(answer_text, chunk_map)
                if not verified:
                    # Fallback to deterministic grounded synthesizer if LLM omitted valid tags
                    answer_text = self._synthesize_deterministic(retrieval.query, retrieval.chunks)
                    mode_used = "deterministic-grounded-fallback"
                    verified, ratio = verify_citations(answer_text, chunk_map)
            except Exception:
                answer_text = self._synthesize_deterministic(retrieval.query, retrieval.chunks)
                mode_used = "deterministic-grounded-fallback"
                verified, ratio = verify_citations(answer_text, chunk_map)
        else:
            answer_text = self._synthesize_deterministic(retrieval.query, retrieval.chunks)
            verified, ratio = verify_citations(answer_text, chunk_map)

        return QueryResponse(
            query=retrieval.query,
            expanded_query=(
                retrieval.effective_query
                if retrieval.effective_query != retrieval.query
                else None
            ),
            mode=retrieval.mode,
            answer=answer_text,
            refused=False,
            refusal_reason=None,
            confidence=assessment.confidence,
            lexical_coverage=assessment.lexical_coverage,
            grounded_ratio=ratio,
            citations=verified,
            retrieved_chunks=retrieval.chunks,
            latency_ms=round(latency_ms, 2),
            generator_mode=mode_used,
        )

    def _synthesize_deterministic(self, query: str, retrieved: list[RetrievedChunk]) -> str:
        """Select highest-evidence factual statements and attach exact [doc_id:section] tags."""
        q_stems = list(dict.fromkeys(simple_stem(t) for t in tokenize(query, remove_stopwords=True)))
        specific_stems = [s for s in q_stems if s not in GENERIC_DOMAIN_STEMS] or q_stems

        # Consider top chunks that are reasonably close to top-1 relevance
        top_score = retrieved[0].score if retrieved else 0.0
        candidate_chunks = [
            item
            for idx, item in enumerate(retrieved[:4])
            if idx == 0 or (top_score > 0 and item.score >= 0.48 * top_score)
        ]

        scored_claims: list[tuple[float, str, str, set[str]]] = []
        for rank, item in enumerate(candidate_chunks):
            tag = f"{item.chunk.doc_id}:{item.chunk.section}"
            claims = _extract_candidate_claims(item.chunk.content)
            if not claims:
                fallback = _clean_markdown_inline(item.chunk.content[:240])
                claims = [fallback] if fallback else []

            rank_prior = 1.0 / (1.0 + 0.35 * rank)
            for claim in claims:
                c_stems = {simple_stem(t) for t in tokenize(claim, remove_stopwords=True)}
                if not c_stems:
                    continue
                q_hit = sum(_stem_in_set(s, c_stems) for s in q_stems) / max(1, len(q_stems))
                spec_hit = sum(_stem_in_set(s, c_stems) for s in specific_stems) / max(
                    1, len(specific_stems)
                )
                num_bonus = 0.12 if _NUMBER_OR_CODE_RE.search(claim) else 0.0
                len_penalty = 0.0 if 25 <= len(claim) <= 280 else -0.08
                score = (
                    0.42 * spec_hit
                    + 0.28 * q_hit
                    + 0.22 * rank_prior
                    + 0.10 * item.heading_match
                    + num_bonus
                    + len_penalty
                )
                scored_claims.append((score, _clean_markdown_inline(claim), tag, c_stems))

        scored_claims.sort(key=lambda x: (-x[0], len(x[1])))

        selected: list[tuple[str, str, set[str]]] = []
        for _, text, tag, stems in scored_claims:
            # Avoid near-duplicate statements
            duplicate = False
            for _, _, prev_stems in selected:
                union_len = len(stems | prev_stems)
                if union_len > 0 and (len(stems & prev_stems) / union_len) >= 0.72:
                    duplicate = True
                    break
            if duplicate:
                continue
            selected.append((text, tag, stems))
            if len(selected) >= 3:
                break

        if not selected:
            top = retrieved[0]
            tag = f"{top.chunk.doc_id}:{top.chunk.section}"
            excerpt = _clean_markdown_inline(top.chunk.content[:240])
            return f"- {excerpt} [{tag}]"

        return "\n".join(f"- {claim} [{tag}]" for claim, tag, _ in selected)

    def _generate_with_openai(self, query: str, chunks: list[RetrievedChunk]) -> str:
        """Optional OpenAI-compatible chat completion with strict citation instructions."""
        evidence_blocks = []
        for item in chunks:
            tag = f"{item.chunk.doc_id}:{item.chunk.section}"
            evidence_blocks.append(
                f"SOURCE [{tag}] ({item.chunk.heading_path}, v{item.chunk.doc_version}):\n{item.chunk.content}"
            )
        context = "\n\n".join(evidence_blocks)

        system_prompt = (
            "You are CiteRAG, a strict citation-first enterprise policy assistant. "
            "Answer ONLY using the provided SOURCE blocks. "
            "Every factual bullet or sentence MUST end with one or more exact inline citations "
            "using the provided tag format [doc_id:section]. "
            "Never invent citations or state facts not explicitly supported by the sources."
        )
        user_prompt = f"Question: {query}\n\nVerified Sources:\n{context}\n\nProvide a concise bulleted answer with inline [doc_id:section] citations on every line."

        headers = {
            "Authorization": f"Bearer {self.settings.openai_llm_api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.settings.openai_llm_model,
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        base_url = self.settings.openai_llm_base_url.rstrip("/")
        with httpx.Client(timeout=self.settings.openai_timeout_seconds) as client:
            resp = client.post(f"{base_url}/chat/completions", headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
        return str(data["choices"][0]["message"]["content"]).strip()
