# Video model replies (SAV-61 spike)

Like the files one level up, these are **not recordings**. They follow the chat completion shape of `../chat_completion_schema.json` and OpenRouter's router metadata guide. No live call was made for SAV-61 before review.

Every value is invented: no caption, transcript, media, key or user id from a real account.

| File | Endpoint | What it shows |
|---|---|---|
| `chat_completion_video_place.json` | `POST /api/v1/chat/completions` | A video model's escalation answer for a place, served under a dated model id by an unpinned provider, with its charge in `usage.cost` |

The tests also answer the comparison's type step with this file, its `content` replaced by an invented `{"type": ...}` object and its charge by an invented one.
