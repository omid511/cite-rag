# On-Call Rotation & Escalation Playbook

This playbook defines engineering on-call rotation structure, paging escalation chains, alert hygiene standards, and fatigue-prevention compensation policies for Northstar Cloud SRE and product engineering teams.

## Rotation Structure & Shadowing

- Core production services maintain a two-tier rotation: **Primary On-Call** (first responder) and **Secondary On-Call** (backup and escalation support), rotating weekly every **Tuesday at 10:00 AM local time**.
- New engineers must complete at least **two weeks of shadow shifts** paired with a senior responder and pass a tabletop incident simulation before joining the primary pager rotation.
- No engineer may be scheduled for more than **one primary week in any four-week period** to prevent operational burnout.

## Paging & Multi-Tier Escalation Chain

- Automated alerts page the **Primary On-Call** via mobile push and SMS immediately upon trigger.
- If the Primary responder does not acknowledge a high-urgency page within **5 minutes**, PagerDuty automatically escalates to the **Secondary On-Call**.
- If Secondary does not acknowledge within another **5 minutes** (10 minutes total), the alert escalates to the **Engineering Manager** and the **SRE Duty Lead** simultaneously.
- For confirmed SEV-1 security or data-loss incidents, the IC must manually page the **Security On-Call** (`#sec-oncall`) and **VP of Engineering** within 15 minutes.

## Alert Hygiene & Actionability Rules

- Every paging (high-urgency) alert must link directly to a versioned runbook URL and represent an actionable symptom affecting customer SLOs — never an informational metric.
- Any monitor that fires more than **3 false-positive pages in a 7-day shift** must be demoted to a low-urgency ticket or tuned during the Monday Reliability Review.

## Handoff & Off-Hours Recovery

- Outgoing Primary responders must post a structured shift handoff summary in `#ops-handoff` covering open alerts, active mitigations, and muted monitors before rotation handover.
- Engineers who respond to off-hours pages between **22:00 and 07:00 local time** are entitled to **comp-time recovery hours** the following business morning without using PTO.
