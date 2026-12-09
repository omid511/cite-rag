# Data Retention & Privacy Policy

Northstar Cloud enforces data minimization and strict retention schedules across application databases, telemetry pipelines, and immutable audit storage to satisfy GDPR, CCPA, and SOC 2 Type II controls.

## Retention Schedule by Data Class

| Data Category | Primary Storage Retention | Cold Archive Retention | Disposal Method |
| --- | --- | --- | --- |
| Active Customer Workspace Data | Duration of active subscription | 30-day post-termination grace period | Cryptographic key erasure |
| Application Debug & Error Logs | 30 days | None | Automated TTL purge |
| Immutable Security & Audit Logs | 365 days | 7 years (WORM object lock) | Scheduled lifecycle expiration |
| Billing Invoices & Tax Ledgers | 7 years | None | Statutory archive review |
| Support Ticket Attachments | 180 days after ticket closure | None | Automated S3 object deletion |

## PII Handling & Redaction Rules

- Personally Identifiable Information (PII) such as email addresses, phone numbers, tax identifiers, and payment tokens must never be written to plaintext application logs.
- Telemetry ingestion pipelines run regex and structured-field scrubbers before persisting events to centralized observability stores.
- Staging and local development environments are strictly prohibited from importing unmasked production customer tables; engineers must use synthetic fixture generators.

## Data Residency & Cross-Border Transfers

- Enterprise workspaces may pin primary database storage and encrypted backups to either `us-east-1` (United States) or `eu-central-1` (Frankfurt, Germany).
- Cross-region failover for EU-pinned tenants is restricted strictly to `eu-west-1` (Ireland) so personal data never leaves the European Economic Area.
- Standard Contractual Clauses (SCCs) govern all approved subprocessor transfers outside the customer's pinned region.

## Legal Holds

- When Legal issues a formal preservation notice, automated TTL deletion jobs are paused strictly for the scoped tenant IDs and date ranges.
- Legal hold overrides require written approval from General Counsel and are reviewed every **90 days** to prevent indefinite retention drift.
