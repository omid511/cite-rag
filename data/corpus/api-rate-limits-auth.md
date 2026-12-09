# API Rate Limits & Authentication Standard

This engineering specification governs authentication mechanisms, token lifetimes, scope enforcement, and per-tier API rate limiting for the Northstar Cloud Public API (`/v2/*`).

## Authentication Mechanisms

- All public API endpoints require TLS 1.3 and either **OAuth 2.0 Bearer JWTs** or **Scoped Service API Keys** prefixed with `nsc_live_`.
- OAuth 2.0 access tokens expire after **60 minutes**; refresh tokens rotate on every use and expire after **30 days** of inactivity.
- Service API keys must be bound to explicit least-privilege scopes (such as `docs:read`, `jobs:write`, `billing:read`) and automatically alert owners **14 days** before their mandatory **180-day** rotation deadline.
- Legacy HTTP Basic Authentication and query-string API tokens are deprecated and rejected with `401 Unauthorized`.

## Tier Rate Limits & Burst Quotas

| Subscription Tier | Sustained Rate Limit | Burst Allowance (10s window) | Concurrent Webhook Deliveries |
| --- | --- | --- | --- |
| Starter | 120 requests/minute | 30 requests | 5 |
| Growth | 600 requests/minute | 150 requests | 20 |
| Enterprise | 3,000 requests/minute | 600 requests | 100 |

- Bulk export endpoints (`/v2/exports`) enforce a separate ceiling of **10 jobs per hour** per workspace regardless of subscription tier.

## Throttling Headers & Retry Behavior

- Every API response includes `X-RateLimit-Limit`, `X-RateLimit-Remaining`, and `X-RateLimit-Reset` (Unix epoch seconds).
- Exceeding either the sustained or burst threshold returns HTTP `429 Too Many Requests` along with a mandatory `Retry-After` header in integer seconds.
- Client SDKs must implement exponential backoff with full jitter starting at **500 ms**, capped at **32 seconds**, and never retry non-idempotent `POST` requests without an `Idempotency-Key` header.

## Webhook Signature Verification

- Outbound webhooks include an `X-Northstar-Signature` header containing an HMAC-SHA256 hex digest computed over `{timestamp}.{raw_body}`.
- Receivers must reject webhook deliveries whose timestamp skew exceeds **5 minutes** to mitigate replay attacks.
