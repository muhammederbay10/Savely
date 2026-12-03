# 0023: Email signup on the website, linked to Instagram by a pairing code

- Status: proposed, awaiting Muhammed's approval. Omer approved the flow, the provider choice and the open points below on 2 Dec 2026.
- Date: 2026-12-02
- Ticket: to be assigned; the work is split into three tickets (see [Work plan](#work-plan)).
- Changes: ARCHITECTURE §3.1–3.2 (a gate before ingestion), §3.5 ("delete my data" also removes the web identity), §4 (two new tables) and §5 (a hosted auth provider). Those sections are updated together with the tickets' code, not by this record.

## Context

Today anyone who DMs the bot becomes a Savely user on their first message (`resolve_user` in `app/api/webhooks.py`). Savely knows each user only by their Instagram-scoped id. That leaves three gaps:

1. **No account outside Instagram.** A user can't sign in to a website, recover their account, or connect a second platform. TikTok, X and the mobile share extension (ARCHITECTURE §8) need an identity that isn't tied to one Instagram account.
2. **No verified contact.** Savely can't reach a user outside the 24-hour reply window, and has no verified way to confirm who owns an account before an account change.
3. **No control over who uses the bot.** Every message from anyone creates rows, Redis state and model calls, so there's no limit on cost or abuse.

Two facts were checked live on 2 Dec 2026, before this design:

- A fresh personal Instagram account with no role in the Meta app got the bot's automatic reply to its first DM, with nobody accepting a message request first.
- The same account's tap on a quick reply reached the webhook, and Savely matched the button's unique payload.

So the bot can talk to people before they sign up, and it can receive a confirmation tap from them.

## Decision

### 1. The flow

1. **First DM.** An unlinked sender gets a fixed reply with the signup link. The link is the same public address for everyone: it carries no token, no sender id and no state.
2. **Email on the website.** The user enters their email, and the auth provider sends a one-time code. The user enters the code, and the provider returns a verified session.
3. **Pairing code.** The verified browser session asks Savely for a pairing code. The website shows it with the exact text to send: `LINK 7KQ2-M9XD`.
4. **The code is sent from Instagram.** The user sends that text to the bot in their own chat. The signed webhook proves which Instagram account sent it.
5. **Instagram confirmation.** The bot replies "Link this Instagram account to j\*\*\*@g\*\*\*.com? Only continue if this is your email. If someone asked you to send this code, tap No." It offers **Yes, link** and **No** quick replies, each with a payload unique to this request.
6. **Website confirmation.** The browser that created the code shows "You're linking @handle", with the handle of the sender Savely actually detected. It offers **Link this account** and **Cancel**.
7. **The link.** Once both confirmations hold, in either order, one database transaction records the link. The bot replies "Your account is linked", and the website shows success.

### 2. Why both confirmations

Each confirmation stops one direction of misuse:

| Misuse | What stops it |
| ------ | ------------- |
| Forwarding the signup link | Nothing needs to: the link carries no code and no account |
| Someone gets the victim's pairing code and sends it from their own Instagram | The victim's browser shows a handle that isn't theirs; they cancel |
| Someone gets a victim to send the attacker's code from the victim's Instagram | The victim's chat shows an email that isn't theirs; they tap No |
| Repeated, late or duplicate claims, taps or clicks | Single-use requests, expiry, row locks and unique constraints (point 5) |

Without the Instagram confirmation, the third case would attach the attacker's email to the victim's Instagram account, including an existing user's saves.

### 3. The gate

- **Where:** in the webhook, after the signature check and parsing, before `resolve_user`.
- **The rule:** a sender passes when a `platform_account` row exists for `(instagram, sender id)`. After this change, that row is created only when a link is finalized. So:
  - **Existing users pass unchanged** (grandfathered). Every Instagram account that already has a row keeps its saves and access, and adding an email is optional.
  - **A new sender is unlinked** until they finish signup.
  - **A user who deleted their data** has no row left, so they sign up again.
- **An unlinked sender:** the webhook stores no message body, caption, media link, receipt or payload. It creates no user, item, chat job or indexing job. It keeps only short-lived Redis state to rate-limit reminders and count wrong codes, and queues one job to send the fixed reply, under an id made from the message id, so a repeated webhook is answered once. For a shared post, including a save into a collaborative collection (the adapter can't tell them apart), the reply says "send this post again after signup".
- **`LINK <code>`** and taps on the Instagram confirmation are recognized before any other routing, from linked and unlinked senders alike, whenever signup is on. They never reach chat routing, ingestion state, `conversation_msg` or the logs.
- **`SIGNUP_MODE`** is `off`, `open` or `required`, and `off` by default. With `off` nothing of signup is built or configured: no gate, no website, no Stytch. With `open` the website and codes work but unlinked senders are still saved; `required` turns the gate on. Going back to `open` or `off` pauses onboarding and changes nothing for linked accounts.

### 4. Auth provider: Stytch

Savely uses **Stytch**'s consumer API for email one-time codes and sessions, called over HTTPS with `httpx`, which is already a dependency. No SDK is added.

- **Email codes:** Stytch sends the code, and enforces its expiry and attempt limits.
- **Test environment:** Stytch has separate test and live environments. The test environment has sandbox values (for example `sandbox@stytch.com`) that need no real inbox.
- **Sessions:** Savely checks a session on the server for every request that changes state, and can revoke a user's sessions.
- **Deletion:** Stytch has a delete-user endpoint, used by "delete my data".
- **Cost:** public sources (2026) put the free tier at about 10,000 monthly active users, but they disagree on the exact limit and overage. Check the price page before staging.

All provider calls live in `app/auth/`, behind an `AuthProvider` interface with a fake for tests, as in `app/models/`. Nothing else imports provider code.

### 5. Data

**New table `web_identity`:**
- `id`
- `user_id`: unique, references `user`, deleted with it
- `provider`
- `provider_user_id`: unique per provider
- `created_at`

**No email column.** The email stays at Stytch. A pairing request keeps only the masked form for the Instagram confirmation (`j***@g***.com`). The same email always gives the same Stytch user, so "email already linked" is caught by the `provider_user_id` uniqueness.

**New table `pairing_request`** (created in ticket 1, migration `0004`):
- `id`
- `provider_user_id`
- `browser_session_digest`
- `code_digest`: unique
- `email_masked`
- `status`: `open`, `claimed`, `linked`, `cancelled` or `expired`
- `claimed_platform` and `claimed_platform_user_id`: set together or not at all, so a claim from TikTok or X later can't be confused with one from Instagram
- `claimed_handle`
- `instagram_confirmed_at`
- `web_confirmed_at`
- `expires_at`
- `created_at`

Only digests of codes and sessions are stored. A new code from the same session cancels that session's open request.

**The link transaction:**
1. Lock the request and check every condition again: open or claimed, not expired, owned by this browser session, both confirmations present.
2. Create the Savely user and its `platform_account`, or for a grandfathered sender reuse its user.
3. Write `web_identity` and set the request to `linked`.

Unique constraints enforce one web identity per Savely user, and one Savely user per Instagram account. A retry after an uncertain response returns the recorded outcome.

### 6. Pairing codes and limits

All of these are settings in a new `AuthSettings` (`app/config/auth.py`), with the values below in `.env.example`:

| Setting | Value | Meaning |
| ------- | ----- | ------- |
| `PAIRING_CODE_LENGTH` | 8 | Characters from an alphabet without look-alikes (no 0/O, 1/I/L), about 40 bits |
| `PAIRING_CODE_TTL_SECONDS` | 600 | A code and its request expire after 10 minutes |
| `PAIRING_MAX_FAILED_CLAIMS_PER_HOUR` | 5 | Wrong codes one Instagram sender may send per hour |
| `PAIRING_MAX_CODES_PER_HOUR` | 5 | Codes one verified account may request per hour |
| `SIGNUP_REMINDER_INTERVAL_SECONDS` | 3600 | The least time between two reminders to the same unlinked sender |
| `SIGNUP_MODE` | `off` | Point 3 |
| `SIGNUP_BASE_URL` | dummy value | The public address of the signup website |
| `AUTH_PROVIDER_API_URL` | Stytch's test URL | Stytch's test or live API |
| `AUTH_PROVIDER_PROJECT_ID`, `AUTH_PROVIDER_SECRET` | dummy values | Secrets; real values only in `.env` |

### 7. The website

- **Served by the existing FastAPI app,** as a few server-rendered pages under a new router: email, code, pairing code, confirm, done. One process and one address serve everything, so the current setup (the API on a teammate's machine behind a tunnel) and a later host both work by changing `SIGNUP_BASE_URL`. If a template library is needed, it is the only new dependency.
- **Sessions:** cookies are `Secure`, `HttpOnly` and `SameSite=Lax`.
- **Forms:** every form that changes state carries a CSRF token.
- **Headers:** every page sends `Referrer-Policy: no-referrer`.
- **Opening a page changes nothing** in Savely or at the auth provider; it only checks the session. Only form submissions change something.
- **The code page** offers an "Open Instagram chat" link to the bot's profile. The code is never in a URL.
- **Hosting the pages elsewhere later** (for example as a separate frontend on Vercel) needs only the same endpoints as an API. That is a later decision.

### 8. Bot replies

- **Fixed English text for v1**, in `app/signup/replies.py` next to the gate, with no model call. Other languages can be added later with per-language templates, like the save confirmations.
- **Messages** (ticket 1):
  - the invitation, which is also the reminder;
  - "send this post again after signup" (a shared post or a collection save);
  - the Instagram confirmation;
  - code not found or expired (one message, so it reveals nothing about which codes exist);
  - code already used;
  - too many attempts;
  - confirmed on Instagram, now finish on the website;
  - cancelled;
  - the request is no longer open.
- **Messages** (ticket 2): already linked; linked.
- **Sending:** through the existing `InstagramMessenger`, within the existing reply-window checks. Sending happens in a worker job, never in the webhook.

### 9. Handles

After a claim, a worker job looks up the sender's username through Meta's official API. The Instagram-scoped id is the identity and the uniqueness key; the handle is only shown. The link transaction also stores the handle in the existing `platform_account.username` column. If no username comes back, the website shows "We couldn't confirm your Instagram account, try again", and the link stays unavailable until a lookup succeeds.

### 10. "Delete my data"

`UserDataEraser` also:
- deletes the `web_identity` row (ticket 2) and the pairing requests claimed by the user's accounts (ticket 1);
- deletes the reminder and attempt counters in Redis (ticket 1);
- deletes the Stytch user, which also ends all of its Stytch sessions.

If Stytch fails, Savely keeps only the Stytch user id in a retry record and retries the provider deletion later. Local data is gone either way. Deletion is complete only when Stytch confirms it.

Pairing requests are removed `WEB_SESSION_MINUTES` after they expire, by the signup cleanup, an arq cron in the chat worker. Stytch users who never linked are removed `UNLINKED_WEB_ACCOUNT_TTL_SECONDS` (7 days) after their last email code or pairing request.

Codes, tokens, emails, Instagram ids and message bodies never appear in logs.

## Work plan

Each ticket gets its own branch from the latest `upstream/main`, its own worktree, and the usual checks (`ruff format --check .`, `ruff check .`, `mypy app`, `pytest`):

1. **Instagram signup gate:**
   - the gate and its switch (now `SIGNUP_MODE`);
   - the fixed replies;
   - `LINK <code>` claims, with limits;
   - the handle lookup;
   - the Instagram confirmation;
   - the `pairing_request` table, which the claims need.
2. **Web email signup:**
   - `app/auth/` with Stytch and its fake;
   - the pages, sessions and CSRF;
   - pairing codes;
   - the website confirmation and the link transaction;
   - the migration for `web_identity`.
3. **Recovery and deletion:**
   - the recovery messages;
   - expiry cleanup;
   - deleting the Stytch user and retrying it;
   - checks that grandfathered users keep their saves.

Every ticket updates `docs/ARCHITECTURE.md`, `docs/development.md` and `.env.example` for what it adds. Pushing each branch and opening each pull request needs Omer's approval; merging into `main` needs Muhammed's.

## Implementation notes

Decisions taken while building the tickets, within the design above. Omer approved each of them while building; they are part of this proposal and wait for Muhammed's approval with it.

**Ticket 2 (web email signup).** Omer approved Jinja2 as the template library on 2 Dec 2026.
- A pairing request is tied to the browser by a digest of Stytch's **session id**, not of the session token: the id never changes for a session, and it is only trusted after the token was verified.
- The email code's lifetime (`EMAIL_CODE_MINUTES`, Stytch allows 1 to 10) and the website's session length (`WEB_SESSION_MINUTES`) are settings. Checking a session never extends it.
- Between the two sign-in steps, the browser keeps only Stytch's id of the email (`email_id`) in a cookie; no email is stored or logged by Savely.
- Forms are read with the standard library (`urllib.parse`), so no form-parsing dependency was added.
- Pages that wait for Instagram reload themselves (`SIGNUP_STATUS_REFRESH_SECONDS`); the website has no JavaScript.
- "Use a different email" revokes the Stytch session. A finished link does not, so reloading the page still shows the result until the session ends.
- When the website's confirmation makes the link, the bot's "Your account is linked" uses the time of the "Yes, link" tap as the sender's last message, for Instagram's 24-hour window.

## Alternatives considered

- **A signup link that carries a token for the sender.**
  - Link previews and email scanners open links automatically and could use the token up.
  - A forwarded link lets someone else attach their email to the sender's account.
  - The generic link avoids both.
- **Confirming only in Instagram, with the Link Savely button after email verification.** It leaves the reverse case open: a victim enters an email into a link the attacker forwarded, and the attacker taps Link Savely. The handle confirmation on the website closes it.
- **Confirming only on the website.** It leaves the "send this code for me" case open (point 2).
- **Supabase Auth.**
  - It has email codes, a free tier and could be self-hosted later.
  - But it needs a separate project for test and live.
  - Free projects pause when inactive.
  - Its built-in email sending is limited until you configure your own SMTP.
  - It brings a second Postgres-centred platform next to ours.
  - It remains the fallback if Stytch's pricing changes.
- **Clerk.** Its strongest part is ready-made UI for JavaScript frontends, which this server-rendered FastAPI site doesn't use.
- **Building email codes ourselves.** That would mean running email delivery and its deliverability, abuse limits and code storage. It's more work and more risk than a provider for the same result.
- **An invite code instead of an email.** It limits who uses the bot, but gives no recovery, no web sign-in and no second platform.

## Consequences

- **New users need an email and two confirmations** before their first save. Drop-off between the signup link and the link is the number to watch.
- **Existing users see no change.**
- **Unlinked senders leave almost nothing behind:** a few short-lived Redis keys and nothing in Postgres.
- **The API serves web pages** and calls an external auth provider. The provider's secrets are new, and are kept like the others.
- **Two new tables and one migration.** "Delete my data" reaches one more external service.
- **Signup stays `off` until all three tickets are merged** and the staging test (a fresh Instagram account, iOS and Android) has passed. Turning it on in production is a separate step.

**Ticket 3 (recovery and deletion).** Omer chose the scope on 2 Dec 2026: clearer bot messages for people stuck in signup now, account recovery (moving saves to a new Instagram account through the email) as a later ticket of its own, and the "safe" Stytch cleanup.
- **Recovery messages.** The reminder an unlinked sender gets names the step they are stuck on, from the pairing request they hold: the Instagram confirmation again (a claim not yet tapped), "go back to the website and confirm" (tapped "Yes, link"), or the signup link (no live claim). After "delete my data" nothing about the sender is kept, so the bot can't tell them apart from a new sender; the invitation itself says that someone who deleted their data signs up again the same way. The model-written "done" message of "delete my data" is unchanged.
- **Deleting the Stytch user.** "Delete my data" writes the Stytch user's id to a new table, `provider_account_deletion` (migration `0006`), in the same transaction as the rows' deletion, and deletes the user at Stytch after the commit (`DELETE /v1/users/{user_id}`, which also ends their sessions; a user Stytch no longer knows counts as deleted). If Stytch fails, the row stays and the signup cleanup retries it. The data in Savely is gone either way; the row holds only the Stytch id.
- **Expiry cleanup.** An arq cron in the chat worker (`SIGNUP_CLEANUP_INTERVAL_SECONDS`, `SIGNUP_CLEANUP_BATCH_SIZE`) deletes pairing requests that expired more than `WEB_SESSION_MINUTES` ago, of any status. By then a code or tap is refused and the browser session that opened the request has ended, so nothing can still need it.
- **Never-linked Stytch users ("safe" cleanup).** Only the Stytch users Savely knows from its own pairing requests are deleted: when the last request of a user without a `web_identity` is cleaned up, the user is recorded, due `UNLINKED_WEB_ACCOUNT_TTL_SECONDS` (7 days) after that request was opened. Stytch users who only verified an email are not touched, so Savely never lists or bulk-deletes the Stytch project. Before a deletion, a user who linked in the meantime is kept, and one with a pairing request in progress waits.
- **The chat worker now holds the Stytch secret**, because "delete my data" and the cleanup run there. It already reads `.env` whole.

**Review fixes to ticket 3.** Omer approved these on 2 Dec 2026, after a review of the branch.
- **No new account during "delete my data".** With signup required, ingestion only looks up the sender's account and never creates one. A message that passed the gate just before the account was deleted gets the signup link instead.
- **The Stytch deletion stays pending until Stytch confirms it.** The cleanup keeps retrying an `erased` row even if the same email signed up and linked again; the deletion also removes a `web_identity` left pointing at that Stytch user. While it waits, the "done" message of "delete my data" gets one fixed English line after it ("your sign-in email will be removed … usually within a few minutes"), so no prompt changed and no eval was needed. The website deletes such a Stytch user before the same email can sign in again, and asks the person to try again later if Stytch is still down.
- **Queued signup replies are erased.** The gate and the website note each signup reply job in a per-sender Redis set (expiring when arq would drop the job). "Delete my data" takes those jobs off the queue, and the chat worker keeps no result of them. Before sending, it checks again: "Your account is linked" goes only to a linked sender, the invitations and "finish on the website" only to an unlinked one.
- **Reminders aren't muted by the first invitation.** Claiming a code or tapping "Yes, link" frees the reminder limit, and a reminder about a claim waits no longer than the code lives.

**Changes after Muhammed's review of the pull request.** Omer approved the plan for these on 3 Dec 2026; they wait for Muhammed's approval with the rest.
- **Signup can be fully off.** `SIGNUP_MODE` (`off`, `open`, `required`) replaces `SIGNUP_GATE_ENABLED`. With `off`, the API and the chat worker build no signup part and read none of the signup, auth provider or cleanup settings, so merging changes nothing for users or for deploy config. If signup is turned off after people linked an email, "delete my data" still erases everything in Savely, and the Stytch user waits in `provider_account_deletion` until signup is on again.
- **Every Stytch user is tracked, and the email form is limited.** Stytch creates its user when the website emails a code, so the website records it as `never_linked` right then, due `UNLINKED_WEB_ACCOUNT_TTL_SECONDS` later; a person who never comes back is deleted after 7 days, not only one who reached the pairing code. This replaces the "safe" cleanup's limit in ticket 3. `SIGNUP_MAX_EMAIL_CODES_PER_HOUR` (per address, counted under a SHA-256 of it) and `SIGNUP_MAX_EMAIL_CODES_TOTAL_PER_HOUR` (the whole website) are checked before Stytch is called. A per-IP limit waits until the proxy setup is decided.
- **"Delete my data" keeps track of other people's Stytch users.** A request the user's Instagram account claimed may have been opened by another email that never linked. Those requests are deleted with the user, so the other Stytch user is recorded first and the cleanup still deletes it.
- **Opening a page never deletes at Stytch.** A page only checks the session; if its account waits for "delete my data", the browser is signed out. Only a form (the email, a new code, confirm, cancel) finishes that deletion.
- **Ordinary text isn't read as a code.** Every pairing code has at least two digits and two letters, and only such text after `LINK` counts as a code, so "link pasta bar" or "link my 2 saves" stays a normal message. Eight characters still give about 6 × 10^11 codes.
- **The wrong-code limit holds for codes sent at once.** A code is counted before it is looked up, in one Redis transaction, and taken off the count when it matched a request. Before, the count was read first and written after the lookup, so parallel messages could all pass.
