# Change Management & Release Freeze SOP

This SOP establishes change classification tiers, Change Advisory Board (CAB) review gates, automated CI/CD verification requirements, and production release freeze windows to maintain SOC 2 CC8.1 compliance.

## Change Classification Tiers

| Change Type | Examples | Required Approvals | Lead Time |
| --- | --- | --- | --- |
| Standard (Pre-Approved) | Routine dependency patches, documentation updates, feature-flag toggles with automated rollback | Automated CI + 1 peer code review | None |
| Normal (Peer-Reviewed) | Application service releases, backward-compatible DB migrations, Terraform infra updates | Automated CI + 2 peer reviews (1 Code Owner) | 24 hours for high-risk infra |
| High-Risk / CAB Change | Core authentication changes, network firewall rewrites, multi-region DB topology shifts | Code Owner + Security + weekly CAB approval | 3 business days |
| Emergency Change | Active SEV-1 mitigation or zero-day CVE hotfix | Incident Commander + Engineering Manager (retroactive CAB within 48h) | Immediate |

## Separation of Duties & Audit Trail

- No engineer may approve and merge their own pull request into `main` on any production repository; branch protection strictly enforces independent reviewer sign-off.
- Every production deployment must link automatically to a Git commit SHA, approved Pull Request ID, CI test artifact, and ticket reference for auditor traceability.

## Production Change Freeze Windows

- Standard and Normal production changes are frozen during peak commercial periods: **Black Friday through Cyber Monday**, the **last 5 business days of December**, and **48 hours prior to annual enterprise summit keynotes**.
- Only **Emergency Changes** (SEV-1 mitigation or critical security patches) may deploy during a change freeze, and they require explicit written sign-off from the **VP of Engineering** or **CISO**.

## Post-Change Verification

- Every Normal and High-Risk change requires a **30-minute post-deploy observation window** validating error budgets, p95 latency, and synthetic health checks before closing the change ticket.
