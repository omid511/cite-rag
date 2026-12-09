# Incident Response SLA & Severity Policy

This standard operating procedure defines severity classification, acknowledgment targets, status communication cadences, and post-incident review deadlines for all Northstar Cloud production systems.

## Severity Classification Matrix

| Severity | Customer Impact | Acknowledgment SLA | Status Update Cadence | Target Mitigation |
| --- | --- | --- | --- | --- |
| SEV-1 | Complete service unavailability, multi-tenant data corruption, or active security breach | 10 minutes | Every 30 minutes | 4 hours |
| SEV-2 | Major feature degradation affecting >= 20% of tenants or core billing/auth latency > 5x baseline | 25 minutes | Every 60 minutes | 8 hours |
| SEV-3 | Localized defect or single-tenant impairment with a documented workaround | 4 business hours | Daily | 3 business days |
| SEV-4 | Minor cosmetic or non-urgent tooling bug with no customer SLA impact | 2 business days | Weekly | Next sprint |

## Incident Commander Responsibilities

- The **Incident Commander (IC)** owns triage coordination, scope containment, and external status-page publishing during SEV-1 and SEV-2 incidents.
- The IC must declare a dedicated `#inc-YYYYMMDD-NNN` war-room channel within 15 minutes of SEV-1 confirmation and assign a Scribe to log key timestamps.
- Engineers troubleshooting production must not simultaneously serve as external Communications Lead during SEV-1 events.

## Customer Communication & Status Page

- External status updates on `status.northstar.example` are mandatory within **20 minutes** of confirming a SEV-1 incident and within **45 minutes** for SEV-2.
- Enterprise accounts with dedicated Technical Account Managers receive direct email advisories for any SEV-1 outage exceeding 15 continuous minutes.
- Never publish speculative root causes in public status updates; state observed impact, affected regions, and next scheduled update time.

## Post-Incident Review (Blameless Postmortem)

- Every SEV-1 and SEV-2 incident requires a written blameless postmortem draft within **48 hours** of incident resolution and executive sign-off within **5 business days**.
- Postmortems must capture timeline, customer blast radius, contributing factors, detection gaps, and at least one prioritized preventive action item with an assigned owner and due date.
- Repeat SEV-1 incidents caused by an overdue preventive action item automatically trigger a reliability review with the VP of Engineering.
