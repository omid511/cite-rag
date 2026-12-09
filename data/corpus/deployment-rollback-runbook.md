# Production Deployment & Rollback Runbook

This runbook standardizes progressive rollout stages, automated canary verification gates, and deterministic rollback procedures for all containerized services running on Northstar Cloud.

## Pre-Deployment Checklist

- Every production release requires a signed container image digest built from `main`, zero critical CVEs in the SBOM scan, and passing integration tests in staging.
- Database schema migrations must follow the **expand-and-contract** pattern so previous application versions remain backward-compatible during a rollback window.
- Destructive column drops or table renames are prohibited in the same release as application code changes and must wait at least **7 days** after read traffic stops referencing the legacy column.

## Progressive Canary Rollout

- Releases deploy sequentially through **5% canary (15 minutes)** -> **25% regional wave (20 minutes)** -> **100% fleet rollout**.
- Automated promotion halts immediately if any canary health metric breaches its guardrail:
  - HTTP 5xx error rate increases by more than **0.5 percentage points** above baseline.
  - API **p95 latency** exceeds baseline by more than **35%** for 3 consecutive minutes.
  - Container OOM kills or crash-loop restarts exceed **2 events** within the observation window.

## Emergency Rollback Procedure

- Any on-call engineer can initiate an immediate rollback without Change Advisory Board approval when a canary gate fails or customer impact is observed.
- Execute `nsctl release rollback --service <name> --to-revision <prev_sha>` to shift 100% of ingress traffic back to the last known healthy immutable revision within **3 minutes**.
- Never roll forward with an untested hotfix during an active SEV-1 regression; stabilize by rolling back first, then diagnose in staging.
- After rollback completes, lock the service's auto-deploy pipeline (`nsctl deploy freeze --service <name>`) until a regression test reproducing the defect merges to `main`.
