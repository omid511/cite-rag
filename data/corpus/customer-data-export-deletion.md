# Customer Data Export & Right-to-Erasure SOP

This procedure defines end-to-end fulfillment workflows, identity verification checks, and completion SLAs for Data Subject Access Requests (DSAR), workspace portability exports, and right-to-erasure deletion requests under GDPR Article 17 and CCPA.

## Identity Verification & Intake

- Data export and deletion requests may be submitted by Workspace Owners via the Admin Console (`Settings > Privacy`) or emailed to `privacy@northstar.example`.
- Before executing any deletion or export, Trust Operations must verify requester identity via authenticated SSO session or signed authorization letter from the customer's registered Legal or Security contact.
- All verified privacy requests receive a tracking ticket within **2 business days** and must be fully fulfilled within **30 calendar days** (or **45 days** under CCPA with written notice of extension).

## Workspace Data Portability Export

- Full workspace exports package documents, structured records, audit history, and attachments into a signed **ZIP archive containing JSONL and CSV files** plus a SHA-256 manifest.
- Exports are generated asynchronously, encrypted with a one-time download token, and expire automatically after **72 hours**.
- Enterprise workspaces exceeding **50 GB** of attachments may opt into direct encrypted delivery to a customer-owned S3 or GCS bucket via scoped IAM role assumption.

## Right-to-Erasure & Cryptographic Purge

- Executing a workspace or user deletion immediately soft-deletes active records, revokes all active API keys, and places a **7-day safety cooling-off tombstone** unless the requester explicitly requests immediate purge.
- Upon purge execution, primary database rows, search indexes, and Redis cache entries are permanently deleted within **24 hours**.
- Because immutable point-in-time backups expire after **35 days**, Northstar Cloud maintains an encrypted **Deletion Suppression Ledger** so that if a historical backup is ever restored, previously erased tenant/user records are automatically re-purged before traffic resumes.
- Upon completion, Trust Operations issues a timestamped **Erasure Completion Certificate** referencing the request ID and purge batch hash.
