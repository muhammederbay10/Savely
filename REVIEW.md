# REVIEW.md

What the reviewer pays attention to in Savely. It is read from `main`, never from the change under review. AGENTS.md has the full rules; this file says what matters most and what to check when a diff touches certain areas.

## What blocks a change

Only a **blocker** blocks:

- a failing check (`ruff format --check .`, `ruff check .`, `mypy app`, `pytest`) that does not fail on `main` too;
- an acceptance criterion of the ticket that is not met;
- a broken hard rule (below);
- a bug in the changed code that the reviewer **reproduced**: a failing test, a command that was run, or an input with the wrong output that was observed.

Everything else is advice: at most 3 **should fix** items, at most 3 **nits**, and **pre-existing** problems listed for a Backlog ticket. A change with no blocker is approved.

## Hard rules

- **Privacy:** no secrets, tokens, `.env` values or real user data in code, logs, commits, tickets or comments. Nothing sensitive from a user's saves (religion, health, politics and the like) in tickets.
- **Delete my data:** every new field or table that holds user data is removed by "delete my data", with a test.
- **Platforms:** official APIs only; Meta webhooks check `X-Hub-Signature-256`.
- **Boundaries:** model SDKs only in `app/models/`; platform code only in `app/adapters/`; content-type logic only in `app/types/`; the response agent only through `app/agent/tools.py`.
- **Any language, any place:** no closed lists of real-world values (categories, cuisines, areas, languages); nothing that works for one language or country only.
- **Approvals:** no new dependency, paid API or external service, and no design change against `docs/ARCHITECTURE.md`, without Muhammed's approval on the ticket.

## Checks triggered by the diff

Check an item only when its trigger matches the diff.

| Trigger | Check | Why |
|---|---|---|
| The branch was cut before the latest merge to `main` | Its checks passed on top of the current `main`, not only on its old base | #45 broke `main`: a clean merge with green CI on an old base still clashed with #42 |
| A prompt in `app/pipeline/prompts.py` or `app/agent/prompts.py` changes | The version is bumped, and a live check on real models is planned with Muhammed before the push | Fake models can't show quality (SAV-22) |
| Wording asks a model to write in the user's language | No example sentences in only one language that the model can copy | SAV-64: English "Saved: …" examples made the video model write English notes |
| Steps run at the same time (`asyncio.gather`, task groups) | Cancellation and failure paths are tested; tests don't depend on timing | SAV-65's parallel steps caused the SAV-75/76 races |
| A test uses time limits or sleeps | It passes under load (several busy loops) without retries or longer sleeps | SAV-60 |
| A new field, table or stored file holds user data | It's covered by "delete my data", with a test | AGENTS.md §6 |
| A new setting is required at startup | `.env.example` and `docs/development.md` list it, and the running bot's `.env` is checked before deploy | SAV-55, SAV-70 |
| A decision record is added | Its number is free on `main` | 0022 was used twice on `main` |

## Keep this file small

Add a row only for a mistake that happened at least once and can be seen from a diff. Remove rows that stop being useful.
