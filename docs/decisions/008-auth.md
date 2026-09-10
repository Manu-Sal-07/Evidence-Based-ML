# ADR-008 — Access JWT + rotating refresh cookie with reuse detection

**Status:** Accepted · 2026-09-06

## Context
A browser SPA (ADR: React + Vite) talking to the FastAPI backend. Sessions must be revocable and must survive a page refresh.

## Options
1. Both tokens in `localStorage`.
2. **Short-lived access JWT in JS memory + refresh token in an httpOnly cookie, rotated, with reuse detection.**
3. Opaque server-side sessions in Postgres + httpOnly cookie.

## Decision
Option 2.

Option 1 is rejected as an anti-pattern: any XSS anywhere in the SPA yields full, persistent, unrevocable account takeover.

## Why
Option 3 is simpler and, honestly, what I would ship in a real product at this scale — instantly revocable, no JWT footguns. Option 2 was chosen **deliberately for the learning**, and this ADR records that as the actual reason rather than inventing a technical one. The project's own rule is "no complexity without a requirement"; here interview-readiness *is* the requirement, and being explicit about that is more honest than a retrofitted justification.

## Design
- Access token: JWT, ~15 min, held in JS memory only (never `localStorage`, never a readable cookie). Lost on refresh, re-minted from the refresh cookie.
- Refresh token: high-entropy random, in an `httpOnly; Secure; SameSite=Lax` cookie scoped to `/api/v1/auth`. **Stored SHA-256 hashed** — a database dump must not be a set of working credentials.
- **Rotation:** every refresh mints a new token and marks the old one used.
- **Reuse detection:** a token arriving with `used_at` already set means replay. You cannot tell whether the victim or the attacker presented it, so revoke the entire `family_id`, force re-login, write an audit record. Rotation without reuse detection is theatre — this is the part most implementations skip.
- Password hashing: argon2id (memory-hard; far more GPU-resistant than bcrypt).

## Consequences
- `SameSite=Lax` covers CSRF for the refresh endpoint; state-changing requests carry the bearer access token, which a cross-site page cannot read.
- Access tokens are valid until expiry — logout revokes the refresh family but cannot un-mint a live access token. The 15-minute window is the accepted trade-off, and naming the window is the whole point.
- Security tests are mandatory: forged signature, `alg: none`, expired token, refresh replay, cross-user resource access (IDOR).

## Revisit when
Third-party clients or SSO enter scope → move to OAuth2/OIDC with a real identity provider rather than extending this.
