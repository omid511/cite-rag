# Security Access Controls & RBAC Policy

Northstar Cloud applies Zero Trust authentication, role-based access control (RBAC), and just-in-time (JIT) privilege elevation to protect production infrastructure and customer environments.

## Workforce Authentication & MFA

- All employees and contractors must authenticate via corporate **SAML 2.0 SSO** backed by phishing-resistant **FIDO2 / WebAuthn hardware security keys**.
- SMS-based one-time passcodes (OTP) are prohibited for engineering, finance, and customer-support portals.
- Corporate laptops must enforce full-disk encryption, automatic screen lock after **5 minutes** of inactivity, and managed endpoint detection agents before receiving VPN or production bastion certificates.

## Production Access & Just-in-Time Elevation

- Standing write or admin access to production databases and Kubernetes clusters is prohibited for all engineers.
- Engineers needing production shell or database access must request a **Just-in-Time (JIT) elevation ticket** specifying the incident or change ID and peer-approver.
- Approved JIT production grants expire automatically after **4 hours** (maximum **8 hours** during declared SEV-1 incidents), and every session command is recorded to immutable audit storage.

## Role-Based Access Control (RBAC) & Reviews

- Access permissions follow strict least-privilege roles (`viewer`, `operator`, `release-manager`, `security-admin`) mapped to HR identity groups.
- Managers must complete quarterly **User Access Reviews (UAR)** within **10 business days** of quarter start; unreviewed elevated roles are automatically revoked on Day 11.
- Voluntary offboarding revokes SSO sessions, API tokens, and SSH certificates within **2 hours** of departure; involuntary terminations trigger immediate revocation prior to the HR notification meeting.

## Secrets Management & Key Rotation

- Application secrets and signing keys must reside exclusively in the managed KMS / Vault service and must never be committed to Git repositories or container images.
- Database master credentials rotate automatically every **90 days**; TLS leaf certificates renew automatically via ACME at **30 days** prior to expiry.
