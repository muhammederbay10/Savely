# Stytch response fixtures

Answers of Stytch's consumer API for the auth provider tests (decision record 0023, tickets 2 and 3).

All of them are **synthetic**: they follow the shapes in Stytch's API reference (pages
"Send one-time passcode by email", "Authenticate one-time passcode", "Authenticate Session",
"Revoke Session", "Delete User" and the error pages), read on 2 Dec 2026. Only the fields Savely reads, and a
few next to them, are kept. Ids, tokens and the email are made up.

| File | What it stands for |
|---|---|
| `synthetic_email_code_sent.json` | `POST /v1/otps/email/login_or_create`: the code was sent |
| `synthetic_signed_in.json` | `POST /v1/otps/authenticate`: the code was right, a session was opened |
| `synthetic_session.json` | `POST /v1/sessions/authenticate`: the session is valid |
| `synthetic_revoked.json` | `POST /v1/sessions/revoke`: the session was ended |
| `synthetic_user_deleted.json` | `DELETE /v1/users/{user_id}`: the user and their sessions were deleted |
| `synthetic_error_user_not_found.json` | 404: the user was already deleted, or never existed |
| `synthetic_error_otp_code_not_found.json` | 404: a wrong code |
| `synthetic_error_unable_to_auth_otp_code.json` | 401: a used or expired code |
| `synthetic_error_session_not_found.json` | 404: an expired, revoked or unknown session |
| `synthetic_error_invalid_email.json` | 400: a malformed email |
| `synthetic_error_too_many_requests.json` | 429: rate limited |
| `synthetic_error_unauthorized_credentials.json` | 401: a wrong project id or secret |
