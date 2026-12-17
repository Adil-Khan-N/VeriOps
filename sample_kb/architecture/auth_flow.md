# Architecture: Authentication & Token Lifecycle

**Component:** `auth-gateway`  
**Protocol:** OAuth2 / OIDC with short-lived JWT access tokens and rotating opaque refresh tokens.

## Token Lifetimes & Signing
- **Access Token (JWT):** Signed with `EdDSA` (`Ed25519`), valid for **15 minutes** (`ACCESS_TOKEN_TTL_SECONDS=900`).
- **Refresh Token:** 256-bit cryptographically random opaque token stored as a **SHA-256 hash** in the `refresh_tokens` table, valid for **14 days**.
- Signing keys rotate every **30 days** via JWKS (`/.well-known/jwks.json`), keeping the previous public key active for a `24-hour` grace window.

## Refresh Token Rotation & Reuse Detection
1. Every call to `POST /v1/auth/refresh` atomically invalidates the presented refresh token and issues a brand-new `(access_token, refresh_token)` pair inside the same token family (`family_id`).
2. If an already-revoked refresh token is presented again, `auth-gateway` treats it as token theft, **revokes the entire `family_id`**, emits audit event `AUTH_REFRESH_REUSE_DETECTED`, and returns `HTTP 401` (`ERR_TOKEN_FAMILY_REVOKED`).

## Rate Limiting & Edge Protection
- Login endpoint `POST /v1/auth/login` enforces a sliding-window limit of **10 requests per minute per IP** and **5 failed attempts per 15 minutes per account** before triggering temporary lockout.
- After lockout, clients receive `HTTP 429` with `Retry-After: 900` and error code `ERR_AUTH_LOCKED`.
- Backend services must verify `user_id` strictly from the verified JWT `sub` claim—never trust a `user_id` field supplied in a JSON request body or LLM tool argument.
