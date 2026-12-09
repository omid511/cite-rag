# AI & LLM Model Governance Policy

This policy establishes mandatory safety evaluations, customer data isolation guarantees, prompt-injection defenses, and release sign-off criteria for all generative AI and Retrieval-Augmented Generation (RAG) features deployed on Northstar Cloud.

## Customer Data Isolation & Zero-Training Guarantee

- Customer workspace documents, prompts, embeddings, and model outputs are strictly isolated per tenant and are **never used to train or fine-tune foundation models** shared across customers.
- All third-party LLM inference providers must be approved Tier 1 subprocessors operating under **Zero Data Retention (ZDR)** enterprise API agreements.
- Retrieval indexes must enforce tenant-level authorization filters (`tenant_id` + RBAC scope) *before* chunk scoring so unauthorized documents never enter the prompt context window.

## Grounding, Citation & Refusal Standards

- Domain Q&A and policy assistants must operate in **citation-first mode**: every factual statement presented to end users must reference a verified retrieved source chunk.
- When retrieved evidence confidence falls below the configured grounding threshold or contradicts the user's premise, the system must **refuse explicitly** rather than extrapolate from parametric model memory.
- Automated regression suites must verify **>= 95% citation groundedness** and **>= 90% refusal accuracy** on curated out-of-scope test sets before promoting any prompt or retrieval pipeline change to production.

## Security & Prompt-Injection Mitigations

- Untrusted user inputs and retrieved external documents must be delimited cleanly from system instructions; model outputs must never trigger privileged state-changing tool calls without explicit human confirmation or deterministic policy validation.
- All new AI features undergo adversarial **red-team testing** covering prompt injection, cross-tenant retrieval leakage, PII exfiltration, and toxic output generation prior to General Availability (GA).

## Model Inventory & Review Cadence

- Engineering maintains a centralized **AI System Registry** tracking model provider, version, evaluation benchmark scores, latency SLOs, and owning Staff Engineer.
- Major model version upgrades or embedding model swaps require re-running the offline ablation harness and obtaining sign-off from both the **AI Engineering Lead** and **Security Architecture**.
