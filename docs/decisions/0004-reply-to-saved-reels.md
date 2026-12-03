# 0004: Answers send the saved reels back by replying to them

- Status: accepted by Muhammed in chat on 2026-11-16.
- Date: 2026-11-16
- Ticket: SAV-25

## Context

When a user asks "restaurants in Beşiktaş from my Food collection", a list of names and Maps links isn't enough. Muhammed wants the bot to **send the saved reels back**, so the user sees the videos again. Two facts made this hard:
- reels saved into a collaborative collection arrive without any link to the original post (record 0003);
- the Graph API calls we tried didn't return one either (record 0003).

But every saved item did arrive as a **message in the user's chat with the bot**, and the webhook gives that message's id (`mid`).

## Test

With Muhammed's approval, the bot sent three messages to his account through the Send API (`POST https://graph.facebook.com/{ig-user-id}/messages`, Unified-login token):

| Sent | Body | What Instagram showed |
|---|---|---|
| A reply to a reel saved into the collaborative collection | `recipient.id`, `message.text`, `reply_to.mid` = the save's `mid` | "Replied to you", with **the saved reel quoted** above the text |
| A reply to a reel shared by DM | the same, with the DM's `mid` | the same: the reel quoted |
| A text containing the DM reel's `https://www.instagram.com/reel/…` link | `message.text` only | a **rich preview card** with the reel's image and the creator's name |

All three returned HTTP 200 with a `message_id`.

## Decision

1. **Every capture keeps its message id.** `CaptureEvent.source_message_id` and `SAVED_ITEM.source_message_id` store the `mid` of the DM or collection save.
2. **Answers reply to the saved reels.** For each result, the bot sends one message with `reply_to.mid` set to the item's `source_message_id`, plus a short line such as "🍽 1/3 · Kronotrop, Beşiktaş · open now · Maps link". A short intro message comes first.
3. **Fallbacks, in order:** the post link (a preview card, for DM shares and imports that have one), then the name with a Maps or TMDB link.
4. **Limits:** at most about 5 results per answer, with "show more" for the rest. This keeps the chat readable and stays well within the Send API's rate limits.

## Alternatives considered

- **Names and links only** (the earlier design): this doesn't show the reels again, and collection saves have no link.
- **The post link as a preview card:** this looks good, but it only works when we have a link, which collection saves don't.
- **Re-sending our stored copy of the video:** this loses the creator and the original post, it's weaker on copyright, and it needs us to store and upload the file. We keep the stored copy for analysis (deep look) only.

## Consequences

- **SAV-9 (schema):** add `source_message_id` (text, nullable, indexed per user) to `saved_item`, and delete it with "delete my data".
- **SAV-11 (ingestion):** fill `source_message_id` from `message.mid` for every share and collection save.
- **SAV-12 (Send API client):** support `reply_to.mid` and the "result" message template, with tests based on the request body above.
- **SAV-17 (response agent):** answers that list items are sent as an intro plus one reply per result, using the fallbacks above. Tests cover the order and the cap.
- **Open:** whether replies still quote the reel for very old messages, or after the user deletes the original message from the chat, is untested. When the reply fails or the quote is missing, the fallbacks apply.

## Update: notes about a save quote their reel too (SAV-41, 28 Nov 2026)

**Context.** In the Instagram retest of 26–27 Nov 2026, Muhammed shared several reels in a row. Saving takes 25–150 s (SAV-40), so the plain "Saved as …" notes arrived later, one after another ("Saved as restaurant review" twice), and he couldn't tell which note belonged to which reel. Answers already quoted the saved reels; the notes about a save didn't.

**Decision.**
1. **Every note about one save replies to the message the item was saved with** (`reply_to.mid` = `saved_item.source_message_id`): the save confirmation (`app/pipeline/steps/confirm.py`), the failure notice sent after indexing failed for good (`app/pipeline/recovery/failure_notice.py`, SAV-46; it replaced the "Saved to Food" sent then), and the "Saved to Food" the chat worker sends when the user names a collection after the save confirmation started (`app/agent/chat.py`). One helper does it for all of them, `app/agent/replies/quoting.py`.
2. **Collection saves are quoted the same way.** A reel saved into the collaborative collection (`unsupported_type`, record 0003) arrives as a message with a `mid`, like a DM share, and the test above showed that a reply to such a `mid` quotes the reel. So there is no separate plain path for them. The live check of SAV-41 confirms it again for confirmations.
3. **One plain fallback, only after a definite refusal.** If Meta refuses the reply (`MessengerRequestError`: an HTTP 4xx that is not throttling and not the closed-window error), nothing was sent, so the same text goes out once without `reply_to`. If that is refused as well, the note is recorded as failed and not tried again. Meta doesn't document which error a stale `reply_to.mid` gets, so any refusal of this kind counts.
4. **Nothing is ever sent twice.** A reply that may have arrived (a timeout or a 5xx), one Meta still throttled after the messenger's own retries, or one answered without a message id is not followed by a plain copy. A closed reply window sends nothing more. The existing protections stay as they were: the `confirm` step is marked `started` before sending, the after-failure confirmation and the chat worker's confirmation hold the user's row against "delete my data", and the chat worker's reply mark keeps a retried job from sending again.
5. **The outcome is recorded.** The `confirm` step's output has `quote`: `quoted`, `refused_sent_plain` or `no_source_message` (an item without a message id, e.g. a later import, gets a plain message as before).

**Alternatives considered.**
- **Naming the reel in the text** (e.g. its caption's first words): DM shares often have no caption we can show, collection saves have none at all, and it makes the note longer. The quote shows the reel itself.
- **Falling back on every error:** this would send a second copy whenever the first one may have arrived. Only a definite refusal proves that nothing was sent.
- **No fallback:** a deleted original message would leave the user without any note about the save.

**Consequences.** `SaveConfirmer.confirm` and `confirm_collection` take the item's `source_message_id`. `AnswerMessages` can quote a message with its intro (`intro_reply_to_message_id`), which the chat worker uses for its collection confirmation; answers without it are sent as before. Whether a quote is shown for a very old or deleted message is still untested (see **Open** above); the fallback covers a refusal, and a reply that Meta accepted but showed without the quote can't be seen in its answer.
