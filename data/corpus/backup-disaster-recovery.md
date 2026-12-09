# Backup & Disaster Recovery Runbook

This runbook specifies recovery objectives, encrypted backup schedules, cross-region replication topologies, and mandatory disaster recovery (DR) drill cadences for Northstar Cloud stateful infrastructure.

## Recovery Objectives (RPO & RTO)

| Service Tier | Recovery Point Objective (RPO) | Recovery Time Objective (RTO) | Replication Topology |
| --- | --- | --- | --- |
| Tier 0 (Core Auth, Billing & Tenant DBs) | 5 minutes | 30 minutes | Continuous WAL shipping + warm standby in secondary region |
| Tier 1 (Search Indexes & Analytics Stores) | 1 hour | 2 hours | Hourly incremental snapshots copied cross-region |
| Tier 2 (Internal Tooling & Staging) | 24 hours | 8 hours | Nightly snapshots in primary region |

## Encrypted Backup Schedule & Immutability

- Primary PostgreSQL clusters stream write-ahead logs (WAL) continuously to encrypted cross-region object storage, supplemented by automated full base backups daily at **02:00 UTC**.
- All backups are encrypted at rest using **AES-256-GCM** with customer-isolated KMS keys managed in separate AWS security accounts to prevent blast-radius compromise.
- Daily backup snapshots carry a **35-day immutable Object Lock (Compliance Mode)** so even compromised root credentials cannot delete or overwrite recent recovery points.

## Regional Failover Procedure

- Declaring a full regional failover requires joint authorization from the **Incident Commander** and the **VP of Infrastructure** (or designated DR Officer).
- Run `nsctl dr promote --region <standby_region> --verify-lag` to confirm replication lag is under 5 minutes, fence the degraded primary cluster to prevent split-brain writes, and cut global DNS traffic via Route53 health-checked failover records.
- Post-failover validation must pass synthetic login, write-commit, and webhook-delivery smoke tests before declaring service restoration.

## Mandatory Restore & DR Drills

- Automated nightly backup restoration checks restore a random production database snapshot into an isolated verification sandbox and validate row checksums.
- Platform Engineering conducts a full **live regional failover game day** every **6 months** (Q2 and Q4), documenting actual measured RTO/RPO against SLA targets for SOC 2 auditors.
