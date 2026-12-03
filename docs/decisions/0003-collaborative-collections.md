# 0003: Saving to a collaborative collection does reach the bot

- Status: spike result recorded. Whether to use this as a capture path is **Muhammed's decision** (see [Proposal](#proposal)).
- Date: 2026-11-16
- Ticket: SAV-6 (the ticket asked for `0002-…`; that number went to the SAV-5 payload record, so this is `0003`)
- Follow-up: SAV-43 (28 Nov–2 Dec 2026) checked whether an official route returns the caption of a collection-saved reel. **Answer: not possible in the tested setup** (live run on 2 Dec 2026). See [Follow-up: the caption of a collection-saved reel (SAV-43)](#follow-up-the-caption-of-a-collection-saved-reel-sav-43).

## Context

`docs/ARCHITECTURE.md` §7 asked: if a user saves a post into a collaborative collection that the bot account belongs to, does the bot get a webhook? If yes, users could keep tapping Save as they do today, with no sharing step. The setup from SAV-5 was reused: development mode, the recorder behind ngrok, and Muhammed's personal account (an Instagram Tester).

Muhammed created a **new** collaborative collection with the chat `savedagent2026` as collaborator; collaborators can only be added when a collection is created. He then saved a reel, a photo post, and a reel with a caption into it.

## Result: yes

Every save arrived as an ordinary `messages` webhook in the 1:1 chat between the user and the bot, from the user's `sender.id`, with a valid `X-Hub-Signature-256`. Fixtures: `tests/fixtures/webhooks/instagram_collection_save_*.json`.

| Saved | Attachment type | What the payload holds |
|---|---|---|
| Two reels, saved 20 s apart | `unsupported_type` | **Only a `url`**: a signed `lookaside.fbsbx.com` link that returned the **MP4 file** (about 7 MB each) |
| Photo post | `ig_post` | `ig_post_media_id`, the caption in `title` (166 characters), and a JPEG link. The same shape as a DM share |
| Reel with a caption | `unsupported_type` | Only the MP4 link (2.5 MB). **The caption was not sent** |

### Compared with sharing by DM (record 0002)

| | DM share | Save to the shared collection |
|---|---|---|
| Reel caption | ✅ full caption | ❌ none |
| Reel video file | ❌ only the public page link | ✅ direct MP4 link |
| Reel id or page link | ✅ `reel_video_id` + page URL | ❌ none |
| Photo post | `ig_post` with caption and image | the same |
| Which collection | the user can type a hint | ❌ not in the payload; every collection shared with the bot posts into the same chat |
| Effort for the user | Share → pick the bot | Tap Save (after a one-time setup) |

This table is what we saw on 16 Nov 2026. **Later the DM share stopped being reliable:** on 2 Dec 2026 a reel sent with the Send button also arrived as `unsupported_type`, with no caption and no `reel_video_id` (see [Send is not a guaranteed caption workaround](#send-is-not-a-guaranteed-caption-workaround)).

### Why it works
Muhammed confirmed that **every save into the collaborative collection is automatically posted into his DM chat with the bot**. A collaborative collection is tied to that chat, so each save becomes a message, and the message triggers the webhook. The two reel events were two saves.

The bot didn't have to accept anything. From Muhammed's personal account, **the bot is listed as a member of the collection**. But when he logged in as the bot, the collection **didn't appear in the bot's own saved collections**, and he couldn't save into it from the bot's side. Either way, the bot doesn't need to see it: capture works because each save is posted into the shared chat.

### What a first Graph API check showed (inconclusive)
With Muhammed's approval, we made a few read-only Graph API calls (`graph.facebook.com`) with the bot's Unified-login token (`EAA…`), to see whether the API returns more than the webhook. These are observations for this one account and these requests only:
- Reading a message directly by the webhook's `mid` failed twice with `500 "An unknown error has occurred"`. That leaves **direct message lookup inconclusive**: it may need another id, version, field set or permission.
- Listing the bot's conversations (`/{ig-user-id}/conversations?platform=instagram` with `messages{id,created_time,is_unsupported,attachments,shares}`) worked. It marked the shared posts we tested as `is_unsupported: true`, with no attachments and no shares: the collection saves and the DM shares of reels, photos and carousels alike. Plain texts (`is_unsupported: false`) and one directly sent photo (with `image_data`) came back normally.

In these tests **no missing caption was recovered**, and the **webhook was the richest source we tested**. Other official routes, such as other fields, API versions, or a media lookup by `reel_video_id`, were **not tested**. Until one is shown to work, plan for a collection-saved reel being understood from its video and audio alone.

## Open points
1. **Official enrichment routes: settled for the tested setup.** Direct message lookup returned HTTP 500, and other routes weren't tried (see above). SAV-43 then tested the message by its Graph id, its edges and a media lookup by `asset_id` on two API versions. **No route returned the caption** (see the follow-up section below). Routes that need another token type or more permissions are still untried.
2. **`unsupported_type` is undocumented.** Meta sends it but doesn't describe it, so its shape can change or disappear without notice.
3. **Link lifetime:** the MP4 and JPEG links worked minutes after the save. Their lifetime is unknown; download right away (as in 0002).
4. **New users:** not tested with an account that never chatted with the bot, nor outside development mode.

## Proposal

Use this as a **second, optional capture path** next to the DM share, not as a replacement. Muhammed decides.

- **Why:** it's the zero-effort path the design hoped for. Better still, it delivers the reel's **video file**, which DM shares don't (0002, consequence 1). It's an official webhook and an official CDN link, so it is not scraping.
- **What it can't do:** no caption, no link back to the original reel, no collection name. The Graph API calls we tried didn't fill these in. That first check was inconclusive; SAV-43's live run then found no caption on any route it tested (open point 1). A reel saved this way has to be understood from the video alone (Gemini Decision 1 + speech-to-text), and the confirmation DM can't link to the original post. When the bot isn't confident, it asks the user in the chat, as §1 "Ask when unsure" already says.
- **How it could work:** the adapter (SAV-11) maps `unsupported_type` with an MP4 link to a `CaptureEvent` with `media_type="reel"`, `media_url` = the MP4, no caption and no `post_url`. The pipeline downloads the video at once. Users are told: "Create a collection, switch on Collaborative, add @savedagent2026. Everything you save there is indexed." One shared collection per user is enough, because the collection name doesn't arrive anyway.
- **A combination worth testing later:** for a reel, a DM share gives the caption and page link, and the collection gives the video. If a user does both, the two could be matched on timing, but there's no shared id, so this is best-effort only.
- **Before relying on it:** re-test open point 4 with a second tester (open point 1 is settled for the tested setup by SAV-43). Put it behind a setting, so it can be switched off if Meta changes `unsupported_type`. Keep the DM share as the documented main path for App Review.

## Follow-up: the caption of a collection-saved reel (SAV-43)

In the Instagram retest on 26–27 Nov 2026, 3 of 4 reels saved into the shared collection arrived without a caption, so a place named only in the caption (for example its district) got no location. SAV-43 asks whether any official route returns that caption. This section keeps **documentation evidence** (what Meta's pages say) apart from **routes actually tested** (what our app and token returned). A route that was not tested is not ruled out.

### What Meta's documentation says (read 28 Nov 2026)

Pages are on `developers.facebook.com`. The latest Graph API version is v27.0 (4 Nov 2026); v21.0 is the oldest one still available.

| Route | Documented | Permissions and token | Page |
|---|---|---|---|
| Webhook attachment | Instagram's pages list `share` (deprecated after Feb 2026), `ig_post`, `ig_reel`, `reel`, `story_mention`, `ig_story` and media types. **`unsupported_type` is not documented**, and no page mentions saves into a collection. Messenger documents a `fallback` attachment "for unsupported shares", with `url` and `title`; Instagram sent `unsupported_type` with only `url`. "Only the URL for the shared media or post is included in the notification." | — | `/documentation/instagram-platform/webhooks/examples`, `/documentation/business-messaging/instagram-messaging/webhooks`, `/docs/messenger-platform/reference/webhook-events/messages` |
| Post-share change (27 Oct / 3 Nov 2025) | Adds `ig_post` with `ig_post_media_id`, `title` (the caption) and `url`. Covers post shares only; nothing about reels or collections. | — | `/documentation/instagram-platform/webhooks/new`, Instagram Platform changelog |
| Conversations and messages | `GET /{conversation-id}?fields=messages{…}` and `GET /{message-id}`. Message fields: `id`, `created_time`, `from`, `to`, `message`, `attachments{id,name,file_url,image_data,video_data,generic_template}`, `shares{id,name,description,type,url,template}` ("you need to request the sub-fields also"), `story`, `reactions`, `is_unsupported` ("Only returned when `true`; a message contains unsupported content"). The message id comes from "the conversation endpoint or Webhooks". Only the 20 most recent messages can be read. **Limitation: "Only the image or video URL for a share will be included in the data returned in a call to the API or in the webhooks notification."** | Facebook Login: Page token, `instagram_basic`, `instagram_manage_messages`, `pages_manage_metadata`, `pages_messaging`. Instagram Login (`graph.instagram.com`): Instagram User token, `instagram_business_basic`, `instagram_business_manage_messages`. Advanced Access (App Review) to serve accounts the app doesn't manage. | `/docs/graph-api/reference/message`, `/documentation/instagram-platform/instagram-api-with-instagram-login/conversations-api` |
| IG Media by id | `GET /{ig-media-id}`: "This API returns only data for media owned by Instagram professional accounts. It can not be used to get data for media owned by personal Instagram accounts." The `caption` row ends with "Available for Instagram API with Facebook Login only." (the page doesn't make clear whether this covers the whole field or only its `@` rule). `owner` only when the app user created the media. | Unified login: `instagram_basic`. Instagram Login: `instagram_business_basic`. Facebook Login: `instagram_basic`, `pages_read_engagement`. | `/docs/instagram-platform/reference/instagram-media` |
| Business Discovery | Another Business or Creator account's media, captions included, by that account's **username**. | Facebook Login only: `instagram_basic`, `instagram_manage_insights`, `pages_read_engagement`. | `/docs/instagram-platform/instagram-graph-api/reference/ig-user/business_discovery` |
| oEmbed | Takes a post or reel **URL**. Returns `html`, `provider_name`, `provider_url`, `type`, `version`, `width`; `author_name`, `author_url` and thumbnails were removed on 3 Nov 2025. "**only** meant to be used for embedding"; deriving information "for analytics purposes" is "strictly prohibited". | Meta oEmbed Read (App Review, Business Verification); no token needed since 15 May 2026. | `/docs/instagram-platform/oembed`, `/docs/features-reference/oembed-read` |
| Collaborative Media API (22 Apr 2026) | Media "where your app user is an accepted collaborator", meaning co-authored posts. **Not collaborative collections.** | `instagram_basic` | Instagram Platform changelog |
| Saved collections | No endpoint for a user's saved posts or collections is documented. | — | — |

### Already tested (not repeated)

| Route | Where | Result |
|---|---|---|
| Message by the webhook `mid`, v27.0, v25.0, v24.0 | this record; 0013 A3–A5 | HTTP 500, code 1, every time |
| Conversation listing with `shares{…}` and `attachments{…}` sub-fields | this record; 0013 A2 | collection saves and DM shares alike: `is_unsupported: true`, no shares, no attachments |
| IG Media by `reel_video_id` / `ig_post_media_id` (DM shares) | 0013 A6–A7 | bot-owned reel: 200 (that reel had no caption); third-party reels and photos: 400, code 100, subcode 33 |
| `graph.instagram.com` with the Unified-login token | 0013 B0 | 401, code 190 (wrong token type; route untested with a valid token) |

### Routes the probe tests

The probe is `scripts/spikes/collection_caption_probe.py` (how to run it: `scripts/spikes/README.md`). It is safe by default, sends at most 30 read-only `GET`s with a token typed at a hidden prompt, and prints only statuses, error codes, field names and string lengths. Samples: **C1** a third-party reel with a caption saved into the shared collection; **S1** the same reel sent with the Send button (gives the reference caption and `reel_video_id`); **C3** (optional) a reel the bot owns, with a caption, saved into the collection.

| Step | Request (Graph API, `{…}` filled in by the probe) | Why | Expected from the documentation |
|---|---|---|---|
| W1 | none: compares the webhook files | Is the MP4 link's `asset_id` the reel's media id? For photos it equals `ig_post_media_id` (record 0002) | Not documented; likely yes |
| M1 | `/{bot_ig_id}/conversations?platform=instagram&user_id={sender_igsid}&fields=id,updated_time` | find the chat | 200 |
| M2 | `/{conversation_id}?fields=messages.limit(20){id,created_time,from,is_unsupported,attachments{…},shares{…}}` | find the save's **Graph** message id (the webhook `mid` is encoded differently, 0013 point 4). Evidence is read only from the attributed message (row `M2m`), never from the whole chat | 200; the save `is_unsupported: true` with no shares |
| M3 | `/{graph_message_id}?fields=id,created_time,is_unsupported,message,attachments{…},shares{…},story` on v27.0 and v21.0 | message by its Graph id: never tried | the same as M2, or at most a video URL ("only the image or video URL for a share") |
| M4, M5 | `/{graph_message_id}/attachments`, `/{graph_message_id}/shares` on v27.0 | the message's edges | empty or a video URL; no caption |
| G1 | `/{asset_id}?fields=id` on v27.0 and v21.0 | can the token read the media object at all? | C1: 400, 100/33 as in 0013; C3: 200 |
| G2 | `/{asset_id}?fields=id,caption,media_type,media_product_type,permalink,shortcode,username,timestamp` on v27.0 and v21.0 | does it return the caption? | C1: 400; C3: 200, with `caption` only if this token type may read it |
| optional | the same steps with `--host instagram` | Instagram Login, with a new Instagram-Login token | Needs Muhammed's approval for a new token; same documented share limitation |

Not in the probe, with reasons: **oEmbed** (no caption field, needs the reel URL that collection saves don't carry, and its terms allow embedding only); **Business Discovery** (needs the creator's username, which the save doesn't carry, plus scopes the token lacks); **the reel's page** (scraping, `AGENTS.md` §6); **the webhook `mid` lookup** (already 500 three times).

**Attribution.** A collection sample is tied to a Graph message only when exactly one message from the tester (`from.id` = the webhook's `sender.id`) was created within 10 s of its webhook, and that message is within 10 s of no other recording, the Send share included. The bot's own messages never count. Otherwise M3–M5 are skipped and the sample is reported as **inconclusive**, not as "no caption". This keeps the Send share's caption from being counted as the collection save's, so the recordings are made at least 30 s apart.

The answer is decided like this: **possible** if any step returns the S1 caption for C1; **possible with conditions** if only C3 (media the bot can read) or only a token or permission we don't have yet returns it; **not possible in the tested setup** otherwise. The last answer is scoped to this app, token, permissions and versions; it does not show that every official route is impossible.

### Live results (2 Dec 2026)

**Where these results come from.** Muhammed ran the probe from tip `db7dce3` (the same tree as the reviewed `34f53f5`). He copied it to a private folder outside every repository and typed the bot's existing Unified-login token at the hidden prompt himself. The run used `graph.facebook.com`, read-only `GET`s only. The results below are taken from the summaries the owner posted on SAV-43 on 2 Dec 2026. The printed table wasn't kept as a file, so field names, string lengths and the exact request count of run 2 are **not recorded here**. Times are as the owner reported them, in his local time.

**Samples:**
- **C1:** a third-party reel, which the owner reported has a caption, saved into the shared collection (09:05:22). Its webhook was `unsupported_type` with only the MP4 link: `asset_id` present, no caption.
- **A Send share at 09:06:20 was a different reel**, so the probe's same-reel check (W1) said "no". It is not a valid control and isn't used as evidence.
- **S1:** the same reel as C1, sent with the Send button (09:15:50). Its webhook was also `unsupported_type` with only the link: no `ig_reel`, no `reel_video_id`, no `title`. So **there is no reference caption**. The "Send caption found" column is not evidence either way, and the results rely only on what each attributed response contained.

**Run 1 is not an endpoint finding.** All 5 requests returned 401, `OAuthException` 190, on `graph.facebook.com`. The bot sends DMs with its configured token on that same host, so the pasted value was wrong, not the token or the routes. The count of 5 fits the probe's design: when M1 finds no conversation, it skips M2–M5 and still runs G1 and G2 on two versions.

**Run 2:**

| Step | Request | Versions | Result |
|---|---|---|---|
| M1 | the tester's conversation | the probe's first version (v27.0 by default; the summary doesn't restate it) | 200 |
| M2 | the conversation's 20 newest messages | the same | 200. C1 was **attributed** to one Graph message, 0.8 s from its webhook |
| M3 | the attributed message by its Graph id, with `message`, `attachments{…}`, `shares{…}`, `story` | v27.0 and v21.0 | 200 on both. `message` was empty (length 0), and no attachment or share field held text |
| M4, M5 | the message's `/attachments` and `/shares` edges | the probe's first version (as for M1) | 200, with no caption-like strings |
| G1, G2 | IG Media by the `asset_id` from the MP4 link: `id` alone, then the fields with `caption` | v27.0 and v21.0 | **400, error 100, subcode 33** on both versions |

### Conclusion: not possible in the tested setup

**No route we tried returned the caption of the collection-saved reel.** "The tested setup" means:
- this app in development mode;
- the bot's existing Unified-login token and the permissions it has (record 0013 lists them);
- this one sample, C1;
- the routes M1–M5 and G1–G2;
- `graph.facebook.com`, v27.0 and v21.0.

What this does **not** establish:
- **Why G1 and G2 failed.** Error 100/33 means the object "does not exist, cannot be loaded due to missing permissions, or does not support this operation", without saying which. Ownership, the creator's account type and missing permissions all remain possible, as in record 0013.
- **Whether `asset_id` is the reel's media id.** S1 brought no `reel_video_id` to compare it with.
- **Routes that were never run:** an Instagram-Login token on `graph.instagram.com`, more permissions or Advanced Access, and the bot-owned control (C3). They stay untried. No more requests are proposed: Meta's documentation already says message routes return "only the image or video URL for a share", and run 2 matches that.

So a collection-saved reel is indexed from **its video and audio only**, as the [Proposal](#proposal) already planned. Video understanding can recover what is **shown or said** in the reel. **It cannot recover text that exists only in the caption**, such as White Pizza's district (Maslak) from the original retest.

### Send is not a guaranteed caption workaround

Dated observations, all from the owner's account in development mode:

| Date | Sent with the Send button | What arrived |
|---|---|---|
| 16 Nov 2026 (record 0002) | reels | `ig_reel` with the full caption, `reel_video_id` and page URL |
| 26 Nov–1 Dec 2026 (owner's report on SAV-49) | shares | no caption, post id or URL, from 26 Nov; on 1 Dec, 18:38 UTC, a re-share arrived with all three again |
| 2 Dec 2026 (this follow-up) | another reel | `ig_reel` with its caption |
| 2 Dec 2026 (this follow-up) | C1's reel (S1) | `unsupported_type` with only the MP4 link: no caption, no `reel_video_id` |

**For some reels, a Send share arrives just like a collection save.** We don't know why, and it isn't documented (open point 2). The adapter already maps `unsupported_type` to a reel with a video file, so the bot indexed S1 the same way, from the video. Telling users to use Send can't guarantee the caption.

### Recommendation and trade-offs (Muhammed decides)

**Keep the current routing.** An `unsupported_type` reel, whether a collection save or a Send share that arrives that way, is indexed from its video and audio, with the existing escalation rule (record 0012, `docs/ARCHITECTURE.md` §3.3). Nothing here changes the architecture. Each option below would be its own ticket, after Muhammed decides.

| | What | For | Against |
|---|---|---|---|
| (d) **recommended** | The bot asks once in chat when a saved place has no confirmed area ("Which area is White Pizza in?") | The only option that recovers a fact found **only** in the caption; exact; cheap; extends "ask when unsure" (SAV-22 §3) and the existing "which one?" question; the answer can be stored as the item's area | One question per such save, and users may ignore it; needs a reply-handling flow, a limit so the bot never asks twice about one save, and a decision on what counts as "no area" |
| (a) optional, measure first | Escalate media-backed saves whose place has no area to the video model, more often than today's rule (which escalates only when the text names no entity) | No user effort; we already have the MP4; finds an area that is shown on screen or said aloud | **Can't recover caption-only text**; costs one escalation call per such reel, and the rate isn't measured yet; widens the escalation rule, so it needs Muhammed's approval, a threshold in config and an eval |
| (b) not relied on | Tell users to use the Send button when the caption matters | No cost; when Send delivers `ig_reel`, the caption arrives | Not reliable: the same reel came as `unsupported_type` on 2 Dec; users can't tell which reels need it; an `ig_reel` share brings no video file (record 0013), so those reels lose the video instead |

**Suggested combination:**
- **(d)** as the fix for places with no area.
- **(a)** only if measuring the escalation rate shows it is worth the cost.
- **(b)** at most as an onboarding tip, never as something the design depends on.
