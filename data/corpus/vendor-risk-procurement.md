# Vendor Risk Management & Procurement Policy

This policy governs security due diligence, contractual data-protection safeguards, and recurring risk reviews for all third-party SaaS vendors and subprocessors onboarded by Northstar Cloud.

## Vendor Risk Tiering

| Risk Tier | Definition & Scope | Required Security Evidence | Review Frequency |
| --- | --- | --- | --- |
| Tier 1 (Critical) | Processes customer PII, hosts production workloads, or integrates with core auth/billing | Current SOC 2 Type II or ISO 27001 + annual penetration test + signed DPA | Annually |
| Tier 2 (Moderate) | Accesses internal confidential corporate data or employee directory (no customer PII) | SOC 2 Type II or completed CAIQ-Lite questionnaire + DPA | Every 18 months |
| Tier 3 (Low) | Public marketing tools or non-sensitive utilities with zero confidential data access | Security questionnaire + standard terms review | Every 24 months |

## Onboarding & Procurement Approval Gates

- No employee may connect a third-party SaaS integration to corporate SSO or send customer data to a new tool until Security and Legal issue a formal **Vendor Clearance ID**.
- Contracts exceeding **$15,000 annual spend** require competitive quotes from at least two vendors or a documented Sole-Source Justification approved by the Department VP.
- Any Tier 1 vendor that processes customer personal data must execute Northstar Cloud's **Data Processing Addendum (DPA)** and agree to a **24-hour** security breach notification clause.

## Subprocessor Disclosure

- New Tier 1 subprocessors must be published to `trust.northstar.example/subprocessors` at least **30 calendar days** prior to receiving production customer traffic.
- Enterprise customers subscribed to subprocessor notifications have **15 business days** to raise a formal written objection on reasonable data-protection grounds.

## Offboarding & Access Revocation

- When terminating a vendor contract, the Business Owner must revoke all OAuth apps, API keys, and SAML integrations on the contract end date and obtain a written **Certificate of Data Destruction** within **30 days** for Tier 1 and Tier 2 vendors.
