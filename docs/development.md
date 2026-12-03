# Development

How to set up, run and test Savely, and how its parts work. The product overview is in the [README](../README.md).

- Design: [`docs/ARCHITECTURE.md`](ARCHITECTURE.md)
- Rules for contributors and agents: [`AGENTS.md`](../AGENTS.md)
- Decision records: [`docs/decisions/`](decisions/)

This repository currently holds the project skeleton (a FastAPI app with a health endpoint, the database schema with its migrations, a local Docker stack and the development tooling), the content-type registry, the Instagram webhook, which stores what users share with the bot and queues the work that follows, and the indexing pipeline, which works out what each saved post is about.

## Requirements

- Python 3.12
- Docker with Compose v2 (`docker compose version`)
- `make`
- ffmpeg, which includes ffprobe, to run the indexing worker on your machine (`brew install ffmpeg` on a Mac). The Docker image installs its own.

## Setup

```bash
git clone https://github.com/muhammederbay10/Savely.git
cd Savely

cp .env.example .env            # local configuration, git-ignored

python3.12 -m venv .venv
source .venv/bin/activate
make install                    # the app plus ruff, mypy and pytest
```

The values in `.env.example` work as they are for local development. To receive real webhooks from Meta, set the two `META_*` values as described under [Instagram webhook](#instagram-webhook).

## Run

```bash
make up
```

This builds and starts five services and waits until all of them are running (and healthy, for the three that have a health check):

| Service | What it is | Address on your machine |
|---|---|---|
| `api` | The FastAPI app | http://localhost:8000 |
| `worker` | The indexing worker (see [Indexing pipeline](#indexing-pipeline)) | none |
| `chat_worker` | The chat worker: answers DMs (see [Chat worker](#chat-worker)) | none |
| `db` | Postgres 16 with PostGIS and pgvector | `localhost:5432` |
| `redis` | Redis 7 | `localhost:6379` |

Check that the API is up:

```bash
curl http://localhost:8000/health
# {"status":"ok"}
```

Create the database tables (once after the first `make up`, and again after pulling new migrations):

```bash
make migrate
```

Useful commands:

```bash
docker compose logs --follow api   # API logs, one JSON object per line
docker compose logs --follow worker # indexing logs
docker compose logs --follow chat_worker # chat logs
make down                          # stop everything, keep the database data
docker compose down --volumes      # stop everything and delete the local database
```

If a port is already in use, change `API_PORT`, `POSTGRES_PORT` or `REDIS_PORT` in `.env`.

### Local data from before the rename

The product was called SavedAgent until 18 November 2026. Local data from that time is development data only, and nothing migrates it:

- `.env.example` now names the Postgres user and database `savely`. A `.env` copied earlier still says `savedagent` and keeps working with its existing database; the commands in this guide then need its old user. If you switch `.env` to the new values, the existing database volume still has only the old user and database, so Postgres refuses the new ones.
- Ingestion's Redis keys are now named `savely:ingestion:…`. Keys under the old `savedagent:ingestion:…` names are no longer read and expire after `INGESTION_STATE_TTL_SECONDS`.

To start clean, delete both with `docker compose down --volumes` (this deletes all local database and Redis data), then run `make up` and `make migrate`.

### Run the API outside Docker

For auto-reload while you edit code, run only the database and Redis in Docker and the API on your machine:

```bash
docker compose up --detach --wait db redis
make run
```

`make run` reads `.env` and serves on http://localhost:8000.

## Test

```bash
make check
```

`make check` runs the four checks that must pass before any push. You can also run them one at a time:

| Command | Runs |
|---|---|
| `make fmt` | `ruff format .` (rewrites files) |
| `make lint` | `ruff check .` |
| `make typecheck` | `mypy app` |
| `make test` | `pytest` |
| `make coverage` | `pytest` with the coverage report of `app/`, as CI runs it |

Tests never call external services.

A test that needs Postgres, Redis or ffmpeg is skipped when it is missing. Locally that is a convenience; in CI it would hide tests, so CI sets `FAIL_ON_SKIPPED_TESTS=1` and every skip except a `live` test fails the run (see [Continuous integration](#continuous-integration)).

Two tests run the real `ffmpeg` and `ffprobe` on a clip they generate. They are **skipped** when the programs are not installed, and pytest lists them with the reason. Every other pipeline test uses a stand-in for them.

### Database tests

The tests for the schema and the migrations need a real Postgres with PostGIS and pgvector. They are **skipped** unless `TEST_DATABASE_ADMIN_URL` is set, and pytest lists every skipped test with the reason. To run them, start the `db` service and point the variable at its `postgres` maintenance database:

```bash
docker compose up --detach --wait db
TEST_DATABASE_ADMIN_URL=postgresql+asyncpg://savely:change-me@localhost:5432/postgres make test
```

Each run creates its own databases named `savely_test_<random>` on that server and drops them at the end. It never reads or changes the `savely` database you develop against. The user in the URL must be allowed to create databases and extensions, which the Compose user is.

### Redis tests

The ingestion tests keep their state in a real Redis, and some check what arq stores there. They are **skipped** unless `TEST_REDIS_URL` is set; most of them also need `TEST_DATABASE_ADMIN_URL`. To run them, start the `redis` service and point the variable at it:

```bash
docker compose up --detach --wait redis
TEST_REDIS_URL=redis://localhost:6379/0 make test
```

The tests use new random ids for every user and job, so they never touch each other's keys, and keys they leave expire. Use a Redis that holds nothing else: one test reads every key to check that "delete my data" erased a user's texts. No worker should be reading that Redis while the tests run. Both variables can be set in the same run.

## Continuous integration

GitHub Actions runs the same checks on every pull request to `main` and every push to `main`, on a machine nobody controls (decision record [0019](decisions/0019-ci-checks.md)). There are three workflows in `.github/workflows/`:

| Workflow | Check name | What it does | Blocks a merge? |
|---|---|---|---|
| `CI` (`ci.yml`) | `ruff format` | `ruff format --check .` | When required |
| | `ruff check` | `ruff check .` | When required |
| | `mypy` | `mypy app` | When required |
| | `pytest` | `pytest --cov --cov-report=term-missing` with Postgres, Redis and ffmpeg | When required |
| `PR title` (`pr-title.yml`) | `PR title` | The title starts with `feat:`, `fix:`, `docs:`, `test:`, `refactor:` or `chore:` (a scope like `fix(search):` and `!` are allowed) | When required |
| `Mutation testing` (`mutation.yml`) | `mutation (changed files)` | Mutates the pull request's changed files under `app/` | No, report-only |
| | `mutation (all of app)` | Mutates all of `app/`, every Monday and by hand | No, report-only |

Which checks block a merge is set in the repository's branch protection, by the owner. The names to require are the five above them: `ruff format`, `ruff check`, `mypy`, `pytest` and `PR title`.

No workflow has a secret, a model key or `.env`. `LIVE_MODEL_TESTS` is never set, and the live tests skip themselves whenever `CI` is set. Each workflow may only read the repository, and each job has a time limit.

### The pytest check

The job builds `docker/postgres` (Postgres 16 with PostGIS and pgvector, the image `docker compose` uses), starts Redis 7 and installs ffmpeg, then runs the whole suite with:

```bash
TEST_DATABASE_ADMIN_URL=postgresql+asyncpg://postgres@localhost:5432/postgres
TEST_REDIS_URL=redis://localhost:6379/0
FAIL_ON_SKIPPED_TESTS=1
```

With `FAIL_ON_SKIPPED_TESTS=1`, a skipped test is reported as a failure (an `ERROR` when it skipped in a fixture or a `skipif`) that repeats the skip reason, for example `TEST_DATABASE_ADMIN_URL is not set, so tests that need Postgres are skipped`. Only tests marked `live` may skip. `tests/skip_guard.py` does this; the variable has no effect unless it is exactly `1`.

**Coverage.** The log lists the coverage of every file in `app/` (statements, branches and the missing lines), and the job summary shows the same table. Coverage counts lines and branches. The run fails if the total is below `fail_under` in `pyproject.toml` (`[tool.coverage.report]`). The minimum was set just below the coverage measured on `main` when CI was added; raise it when coverage grows, never lower it to let a change pass.

### What a run tested

Every job of both workflows starts its log and its summary with a **Revision under test** table (`scripts/ci/describe_revision.py`):

- the event that started the run (`pull_request`, `push`, `workflow_dispatch`, `schedule`);
- the tested commit. For a pull request this is GitHub's merge of the pull request into `main`, not the pull request's head;
- its parents: first `main`, second the pull request's head;
- where CI's own files came from (the workflows and `.github/actions/`, `scripts/ci/`, the skip guard, `tests/conftest.py` and `pyproject.toml`): `main`, plus any change the merged head makes to them, listed by name;
- the coverage minimum and whether `tests/conftest.py` loads the skip guard, both read from the tested tree.

A run is a result for a pull request only when its second parent is that pull request's head.

### Run CI on an existing pull request

A pull request's own CI runs start when it is opened, reopened or pushed to. A pull request opened before CI existed has had none, and its branch has neither the workflows nor CI's test setup. Merging the CI change into `main` does not start runs for it. Both routes below test the pull request's approved head merged into `main`, so its code runs with `main`'s workflows, skip guard and coverage minimum. Neither changes the head. Each is an action on GitHub, so it needs the owner's go-ahead.

**Route 1: close and reopen (preferred).** Reopening sends the `reopened` event, which `ci.yml`, `pr-title.yml` and `mutation.yml` all listen to. The runs show as checks on the pull request, so they count for branch protection. GitHub runs the workflow files of its test merge commit, which are `main`'s once that commit is built on a `main` that has CI. So check the head and `main` first, and the test merge and the runs after every reopen.

Each cycle takes its own cutoff in UTC after the close succeeds and right **before** the reopen. A run belongs to that reopen only if it was created at or after the cutoff. Taking the time before the reopen means a run that GitHub creates while `gh pr reopen` is still returning is not missed. GitHub's `createdAt` has whole seconds, and the cutoff is written in the same form, so a run created in the cutoff's own second compares equal and counts.

```bash
R=muhammederbay10/Savely; N=31; HEAD=b52c7d743f3937dfc33c85ec35abf3805fb9adc2
# Before: the head is the approved one, and main has the CI workflow
git ls-remote https://github.com/$R.git refs/heads/main "refs/pull/$N/head"     # refs/pull/N/head = $HEAD
MAIN=$(git ls-remote https://github.com/$R.git refs/heads/main | cut -f1)
gh api "repos/$R/contents/.github/workflows/ci.yml?ref=$MAIN" --jq .path
# Trigger: close, then this cycle's cutoff, then reopen (keep the cutoff for the record)
gh pr close $N --repo $R &&
  CUTOFF=$(date -u +%Y-%m-%dT%H:%M:%SZ) &&
  gh pr reopen $N --repo $R
echo "$CUTOFF"
# After: the head is unchanged
gh pr view $N --repo $R --json headRefOid --jq .headRefOid                       # $HEAD
# GitHub's test merge is built on that main (repeat until mergeable is true and the parents match)
gh api repos/$R/pulls/$N --jq '{head: .head.sha, base: .base.sha, mergeable, merge: .merge_commit_sha}'
gh api repos/$R/commits/<merge_commit_sha> --jq '[.parents[].sha]'              # [$MAIN, $HEAD]
# The runs of this reopen: event pull_request, head $HEAD, created at or after the cutoff
gh run list --repo $R --event pull_request --commit $HEAD \
  --json databaseId,workflowName,event,headSha,status,conclusion,createdAt,url \
  --jq "[.[] | select(.event == \"pull_request\" and .headSha == \"$HEAD\" and .createdAt >= \"$CUTOFF\")]"
# What each job tested: the parents must be $MAIN (or a later main) and $HEAD
gh run view <run id> --repo $R --log | grep -A 10 "### Revision under test"
```

Expect one matching run for each of the three workflows (`workflowName`: `CI`, `PR title`, `Mutation testing`).

**If the reopen started no run.** This happened on GitHub on 29 November 2026, as Muhammed reported in SAV-53: the first close and reopen of #29, #30 and #31 after CI was merged started no runs. GitHub rebuilt each test merge on the new `main` only during that reopen (`base.sha` moved from `2b3e84c` to `1c9d735`), and waiting three minutes while the pull request was closed did not rebuild it. A second close and reopen started all the runs. That is one observation of GitHub's timing, not a rule that every pull request needs two cycles, and no local test can reproduce it. So decide from what the checks above show:

1. The head is `$HEAD`, the merge's parents are `[$MAIN, $HEAD]` (or a later `main`), and a matching run started for each workflow: done.
2. The head and the parents are right, but no matching run started a few minutes after the reopen: run **one** more cycle. It is another action on GitHub, so it needs the owner's go-ahead too. It takes a fresh cutoff before its reopen, and every "After" check then runs again against that new cutoff:

   ```bash
   gh pr close $N --repo $R &&
     CUTOFF=$(date -u +%Y-%m-%dT%H:%M:%SZ) &&
     gh pr reopen $N --repo $R
   echo "$CUTOFF"
   # then every "After" check above again: head, mergeable and parents, runs, revision tables
   ```

3. Still no matching run after the second cycle, or the head is not `$HEAD`, or the parents are wrong: stop and report the pull request, its head, the merge and its parents, each cycle's cutoff, and the empty run list to the owner. Don't close and reopen again. Route 2 tests the same head without a pull-request event.

For each pull request, record the head, each cycle's cutoff, the merge commit and its parents, the `main` its CI files came from (the revision table's "CI configuration from" row) and the run links.

If `mergeable` is `false`, the head conflicts with `main`. It then can't be tested without a new head.

**Route 2: a manual run.** This one needs no pull-request event. Start CI on `main` with the pull request's number and its full head SHA:

```bash
gh workflow run ci.yml --repo $R --ref main -f pr_number=$N -f head_sha=$HEAD
gh run list --repo $R --workflow ci.yml --event workflow_dispatch --limit 3 \
  --json databaseId,displayTitle,headSha,conclusion,url     # "CI for pull request #N at <SHA>"
```

Each of the four jobs then does this (`scripts/ci/pull_request_head.py`):

1. It stops unless the run started on `main` and `refs/pull/N/head` is exactly the given SHA, so a head that moved after approval is never tested in its place.
2. It merges that head into `main` with no-fast-forward, in the job only, never pushed. The merge has fixed authors and dates, so all four jobs test the same commit.
3. It stops if the head is already part of `main`, so a run of `main` is never reported as a run of the pull request. It also stops if the head conflicts with `main`.

The revision table then shows the merge, as in route 1. The run's `headSha` is `main`'s commit, not the pull request's head: the pull request's head is the table's second parent. A manual run appears under Actions, not as checks on the pull request, so it doesn't count for branch protection.

### Reading a mutation report

Mutation testing checks that the tests would notice a bug. mutmut makes one small change at a time to the code in `app/` (a mutant), for example `<` becomes `<=`, `and` becomes `or`, or a string or number changes, then runs the tests that reach that function. If a test fails, the mutant is **killed**: good. If every test still passes, the mutant **survived**: no test checks that behaviour. Migrations are not mutated, because Alembic runs them in a separate process.

On a pull request, the `mutation (changed files)` job mutates only the Python files under `app/` that the pull request adds or changes. It stops after 25 minutes and reports what it reached. It never fails because of survivors. A changed file of declarations only (a content type's schema, for example) has nothing mutmut can change, and the report says "No mutants to report". The job fails only when mutmut itself cannot run, for example because the unchanged code fails a test (`scripts/ci/mutate_changed_files.py`). The weekly run mutates all of `app/` for up to 5 hours.

Open the run's **Summary** to read the report:

- **Mutation score**: the share of tested mutants that were caught (killed, timed out or caught by the type checker).
- **Status counts**: `survived` and `no tests` (no test even runs that function) are the gaps; `not checked` means the run stopped before it reached them.
- **Weakest-tested modules**: modules with the most missed mutants.
- **Surviving mutants**: the first 30 as diffs. Each diff shows the line that was changed and how.

The artifact (`mutation-report-…`) has every result (`results.txt`), every survivor's diff (`survivors.diff`) and mutmut's totals (`mutmut-cicd-stats.json`).

Not every survivor is a gap. A mutant that changes nothing a caller could notice (an **equivalent mutant**, for example a log message's wording or a default that is always overridden) cannot be killed. For a real gap, write a test that fails on the mutant and passes on the original code.

### Run the same checks locally

The CI test job, with your own database and Redis (see [Database tests](#database-tests) and [Redis tests](#redis-tests)), and ffmpeg installed:

```bash
make check                      # the four checks
TEST_DATABASE_ADMIN_URL=postgresql+asyncpg://savely:change-me@localhost:5432/postgres \
TEST_REDIS_URL=redis://localhost:6379/0 FAIL_ON_SKIPPED_TESTS=1 make coverage
```

Mutation testing on your machine, with the same two variables set (`make mutation` is all of `app/` and takes hours):

```bash
mutmut run "app.types.registry.x*"    # one module: its functions and methods
mutmut results                        # every mutant that was not killed
mutmut show "<mutant name>"           # the diff of one mutant
mutmut browse                         # an interactive browser of the results
```

mutmut works in a copy of the code in `mutants/` (git-ignored) and starts with one full test run to learn which tests reach which function. Like `pytest`, it is a test run: one at a time on a shared machine. Delete `mutants/` to start again.

## Instagram webhook

Users share posts and reels with the bot account by direct message, or save them into a collaborative collection the bot belongs to. Meta sends each message to the API as a `messages` webhook.

| Endpoint | What it does |
|---|---|
| `GET /webhooks/instagram` | Meta's verification handshake. Returns `hub.challenge` when `hub.verify_token` equals `META_WEBHOOK_VERIFY_TOKEN`, and 403 otherwise |
| `POST /webhooks/instagram` | Receives a webhook. Checks `X-Hub-Signature-256` against the raw body with `META_APP_SECRET` (401 if it is missing or wrong), stores the share or the text's receipt, queues a job and answers 200. It calls no model |

What happens to a message ([`app/adapters/instagram.py`](../app/adapters/instagram.py), decision records 0002, 0003, 0009 and 0018):

| Message | Result |
|---|---|
| A reel shared by DM (`ig_reel`) | A saved item with the reel's id, public link and caption |
| A post shared by DM or saved into the collection (`ig_post`, or the older `share`) | A saved item with the post's id (`ig_post` only) and caption. The signed image link is passed to the indexing job and not stored |
| A reel saved into the collection (`unsupported_type`) | A saved item with only its message id. The signed video link is passed to the indexing job and not stored |
| A text sent at most `COLLECTION_HINT_WINDOW_SECONDS` after the user's last share before it (also a repeated share of a saved post, and also when a later share arrived first), whose item has no collection yet, unless it is a tap on one of the bot's buttons | A chat job, with that item bound to the text's receipt (route `undecided`). The chat worker asks the decision model whether the text names the item's collection (see [Chat worker](#chat-worker)) |
| Any other text | A chat job for the response agent (route `chat`), with no model call for routing |
| Anything else (read receipts, reactions, the bot's own messages, other attachments) | Ignored, and logged without its content |

- **First contact:** with `SIGNUP_MODE` `off` or `open`, the first message from an Instagram account creates its `user` and `platform_account` rows. With `required`, only a finished signup creates them (see [Signup gate](#signup-gate)).
- **Message id:** every saved item keeps the id of the message it came in with (`source_message_id`), so answers can reply to it (decision record 0004).
- **One item per post and per message:** sharing the same post twice, or a webhook that Meta delivers twice, creates one saved item. Two reels saved into the collection have no post id, so they stay two items (decision record 0007).
- **Jobs:** new items are queued as `index_saved_item` and texts as `answer_chat_message` on Redis, through `arq` ([`app/ingestion/jobs.py`](../app/ingestion/jobs.py)). A job holds only ids; the caption, text and media link it works on are in a per-user payload hash ([`app/ingestion/session_state.py`](../app/ingestion/session_state.py)). Each job name has its own arq queue (`arq:queue:indexing`, `arq:queue:chat`), so a worker only takes the jobs it can run. The indexing worker runs `index_saved_item` (see [Indexing pipeline](#indexing-pipeline)). The chat worker runs `answer_chat_message` (see [Chat worker](#chat-worker)).
- **A text is bound once:** each text's receipt, with the share it is bound to, is kept by its message id before its job is queued, so a repeated delivery is handled the same way and queued once, also when a delayed share arrived in between. The chat worker writes the decided route into the same receipt.
- **Ingestion state:** payloads, text receipts, each user's recent shares and their message count stay in Redis for `INGESTION_STATE_TTL_SECONDS`, and "delete my data" erases them.
- **Message numbers:** every new share or text gets the user's next number, in the order ingestion takes them in, once per platform message id: a repeated delivery of the same message keeps its first number, while a new message sharing an already shared post gets a new one. A share without a message id can't be told from its repeats, so each of its deliveries counts. A "delete my data" question can be confirmed only by the message numbered right after the last one before it was sent (see [Chat worker](#chat-worker)).
- **Errors:** if Postgres or Redis is down, the endpoint answers 500 and Meta delivers the webhook again. Handling a webhook twice is safe.

### Connect the Meta app

Meta needs a public HTTPS address, so local development uses a tunnel.

1. In `.env`, set `META_APP_SECRET` to the app's secret (Meta app dashboard → **App settings → Basic**) and `META_WEBHOOK_VERIFY_TOKEN` to any long random text.
2. Start the stack and a tunnel:
   ```bash
   make up && make migrate
   ngrok http 8000
   ```
3. In the Meta app go to **Use cases → Customize → API setup with Unified login → Configure webhooks**. Set the callback URL to `https://<your-tunnel>/webhooks/instagram` and the verify token to your `META_WEBHOOK_VERIFY_TOKEN`, then subscribe to `messages`.
4. In **Generate access tokens**, generate a token for the bot account, then switch **Webhook Subscription** off and on again. No direct message arrived before this step (decision record 0002, finding 10).
5. Send the bot a reel from an Instagram Tester account. `docker compose logs --follow api` shows `capture_ingested`.

The dashboard's **Test** button sends a sample in another shape than real messages. It is answered with 200 and ignored.

## Database

The schema is defined twice, and a test keeps the two in step:

- [`app/db/models.py`](../app/db/models.py): SQLAlchemy models, used for queries.
- [`app/db/migrations/versions/`](../app/db/migrations/versions/): Alembic migrations, the only thing that changes the database.

"Delete my data" is `delete_user_data()` in [`app/db/deletion.py`](../app/db/deletion.py). It deletes one user's rows and lowers the item counts of the shared vocabulary. It also takes an eraser for the stores outside Postgres: pass `IngestionDataEraser` from [`app/ingestion/erasure.py`](../app/ingestion/erasure.py), which removes the user's queued jobs and ingestion's Redis state. Ingestion and deletion lock the same user row, so they never overlap. The shared tables (entities, streaming availability, vocabulary and aliases) keep their rows.

| Command | What it does |
|---|---|
| `make migrate` | Apply every migration (`alembic upgrade head`) |
| `alembic downgrade base` | Drop every table the migrations created. **This deletes the data in them** |
| `alembic revision -m "add x"` | Start a new, empty migration to fill in by hand |
| `alembic check` | Fail if the models and the database differ |

Alembic reads `DATABASE_URL` and `EMBEDDING_DIMENSION` through `app/config/base.py`, from `.env` or the environment. Run it from the repository root.

The first migration creates the two embedding columns (`saved_item.embedding` and `vocabulary.embedding`) with `EMBEDDING_DIMENSION` components. The embedding model is `openai/text-embedding-3-large` at **1024 dimensions** (Muhammed's choice in SAV-7), so set `EMBEDDING_DIMENSION=1024`, as `.env.example` does. Both columns are then `vector(1024)`, and the database rejects a vector of any other length.

The dimension stays a setting, so another model can be tried on a fresh database. To change it on a database that is already migrated, write a new migration that resizes both columns, and embed every saved item and vocabulary value again.

## Spikes

[`scripts/spikes/`](../scripts/spikes/README.md) holds small experiments that back a decision record. `model_choices` compares speech-to-text and embedding models through OpenRouter (SAV-7, [record 0008](decisions/0008-model-choices.md)). By default it sends nothing; a live run costs money, reads `OPENROUTER_API_KEY` from the environment and needs the owner's approval first.

## Configuration

All configuration comes from environment variables. Locally they live in `.env`, and `.env.example` lists every variable. The variables of the model clients have their own table under [Model settings](#model-settings), those of search under [Search](#search), and those of the response agent under [Response agent](#response-agent).

| Variable | Used by | Meaning |
|---|---|---|
| `LOG_LEVEL` | API | `DEBUG`, `INFO`, `WARNING`, `ERROR` or `CRITICAL` |
| `DATABASE_URL` | API | Postgres URL, e.g. `postgresql+asyncpg://user:password@host:5432/db` |
| `REDIS_URL` | API | Redis URL, e.g. `redis://host:6379/0` |
| `EMBEDDING_DIMENSION` | API, migrations | Length of the embedding vectors, 1 to 2000. Must match the embedding model: `1024` for `openai/text-embedding-3-large` (see [Database](#database)) |
| `META_APP_SECRET` | API | The Meta app's secret. Every webhook is signed with it. **Secret** |
| `META_WEBHOOK_VERIFY_TOKEN` | API | The text Meta repeats in the verification handshake. You choose it and enter it in the Meta app. **Secret** |
| `COLLECTION_HINT_WINDOW_SECONDS` | API | Upper bound for collection hints: only a text sent this many seconds or less after a share may name that item's collection, and the chat worker asks the decision model whether it does (record 0018). A later text is chat with no model call. A whole number above 0 |
| `INGESTION_STATE_TTL_SECONDS` | API | How long ingestion keeps a user's job payloads, text receipts and recent shares in Redis. At least the hint window; 129600 (36 hours, Meta's documented retry period) in `.env.example` |
| `INSTAGRAM_GRAPH_API_URL` | DM replies | Graph API base URL with its version, e.g. `https://graph.facebook.com/v27.0` (see [DM replies](#dm-replies)) |
| `INSTAGRAM_ACCOUNT_ID` | DM replies | The bot's Instagram professional account id |
| `INSTAGRAM_ACCESS_TOKEN` | DM replies | The bot's access token for the Send API. A secret |
| `INSTAGRAM_REPLY_WINDOW_HOURS` | DM replies | How long after the user's last message the bot may reply: more than 0 and at most `24` (Instagram's limit) |
| `SEND_API_TIMEOUT_SECONDS` | DM replies | Time limit of one Send API request |
| `SEND_API_MAX_ATTEMPTS`, `SEND_API_RETRY_BASE_DELAY_SECONDS`, `SEND_API_RETRY_MAX_DELAY_SECONDS` | DM replies | Retries when Meta throttles a message or the connection never opens: total attempts, first wait, longest wait |
| `SIGNUP_MODE` | API, chat worker | `off`: no signup website, no gate, no Stytch, and none of the variables below up to `UNLINKED_WEB_ACCOUNT_TTL_SECONDS` is read. `open`: the website and `LINK` codes work, and senders without an account are still saved as before. `required`: senders without an account are stopped and sent the signup link. `off` in `.env.example` (see [Signup gate](#signup-gate)) |
| `SIGNUP_BASE_URL` | API, chat worker | The public HTTPS address of the signup website, sent in the bot's replies |
| `PAIRING_CODE_LENGTH` | API | Characters in a pairing code, 6 to 16; `8` in `.env.example` |
| `PAIRING_CODE_TTL_SECONDS` | API, chat worker | How long a pairing code and its request last; `600` in `.env.example` |
| `PAIRING_MAX_FAILED_CLAIMS_PER_HOUR` | API | Wrong codes one sender may send in an hour; `5` in `.env.example` |
| `SIGNUP_REMINDER_INTERVAL_SECONDS` | API | The least time between two invitations to the same sender; `3600` in `.env.example` |
| `PAIRING_MAX_CODES_PER_HOUR` | API, chat worker | Pairing codes one verified email may get in an hour; `5` in `.env.example` |
| `SIGNUP_MAX_EMAIL_CODES_PER_HOUR` | API, chat worker | Sign-in codes the website may email to one address in an hour; `5` in `.env.example` |
| `SIGNUP_MAX_EMAIL_CODES_TOTAL_PER_HOUR` | API, chat worker | Sign-in codes the website may email in all in an hour, a ceiling on Stytch usage during a flood; `200` in `.env.example` |
| `WEB_SESSION_MINUTES` | API, chat worker | How long the website's sign-in lasts, 5 to 527040; `30` in `.env.example` |
| `SIGNUP_STATUS_REFRESH_SECONDS` | API, chat worker | How often a website page that waits for Instagram reloads itself; `5` in `.env.example` |
| `INSTAGRAM_BOT_USERNAME` | API, chat worker | The bot's Instagram username without "@", for the website's "Open Instagram chat" link (`https://ig.me/m/<username>`) |
| `AUTH_PROVIDER_API_URL` | API, chat worker | Stytch's API: `https://test.stytch.com` (Test environment) or `https://api.stytch.com` (Live) |
| `AUTH_PROVIDER_PROJECT_ID` | API, chat worker | The Stytch project's id, from the same environment as the URL |
| `AUTH_PROVIDER_SECRET` | API, chat worker | The Stytch project's secret for that environment. **Secret** |
| `AUTH_PROVIDER_TIMEOUT_SECONDS` | API, chat worker | Time limit of one request to Stytch; `10` in `.env.example` |
| `EMAIL_CODE_MINUTES` | API, chat worker | How long an emailed sign-in code works, 1 to 10 (Stytch's limits); `10` in `.env.example` |
| `SIGNUP_CLEANUP_INTERVAL_SECONDS` | Chat worker | How often the [signup cleanup](#signup-cleanup) runs; a divisor of a minute, or whole minutes that divide an hour. `300` in `.env.example` |
| `SIGNUP_CLEANUP_BATCH_SIZE` | Chat worker | The most pairing requests, and the most Stytch users, one cleanup run handles; `100` in `.env.example` |
| `UNLINKED_WEB_ACCOUNT_TTL_SECONDS` | API, chat worker | How long a Stytch user that never linked is kept, counted from its last email code or pairing request; `604800` (7 days) in `.env.example` |
| `TEST_DATABASE_ADMIN_URL` | Tests only | Postgres server for the database tests (see [Database tests](#database-tests)). Not read by the API |
| `TEST_REDIS_URL` | Tests only | Redis server for the Redis tests (see [Redis tests](#redis-tests)). Not read by the API |
| `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_DB` | Docker Compose | Credentials and database name for the `db` container |
| `API_PORT`, `POSTGRES_PORT`, `REDIS_PORT` | Docker Compose | Ports published on `127.0.0.1` |

The API settings are defined in [`app/config/`](../app/config/): `Settings` for the API (`base.py`), `AuthSettings` for the signup gate and website (`auth.py`), `AuthProviderSettings` for the Stytch client (`auth_provider.py`, read by the API and the chat worker), `SignupCleanupSettings` for the signup cleanup (`signup_cleanup.py`, read only by the chat worker) and `MessengerSettings` for DM replies (`messenger.py`), which is only read when the bot sends a DM, so `/health` and the migrations don't need the token. None of them has a default, so the API refuses to start when one is missing or invalid. The error names the variable but never prints its value, because a URL can contain a password. The secrets are also hidden when the settings are printed. Under Docker Compose, `DATABASE_URL` and `REDIS_URL` are built in `docker-compose.yml` from the `POSTGRES_*` values, so the two in `.env` are only used by `make run`.

## DM replies

[`app/agent/replies/messenger.py`](../app/agent/replies/messenger.py) sends the bot's DMs through the Instagram Send API, and [`app/agent/replies/templates.py`](../app/agent/replies/templates.py) holds the save flow's layout and fixed wording (decision records [0004](decisions/0004-reply-to-saved-reels.md), [0011](decisions/0011-dm-replies.md), [0020](decisions/0020-model-authored-chat-wording.md) and [0021](decisions/0021-model-written-save-notes.md)). The indexing pipeline sends the save note with them: the text model writes the note with the extraction, and `save_note(note, collection)` adds the collection the user typed, after a 📁 mark. A chat answer has no fixed wording: the response agent writes it in the user's language, and its result lines ([`app/agent/replies/answers.py`](../app/agent/replies/answers.py)) hold only values from the tools.

```python
import httpx

from app.agent.replies.answers import ResultLine, result_reply
from app.agent.replies.messenger import InstagramMessenger
from app.config.messenger import get_messenger_settings

async with httpx.AsyncClient() as http_client:
    messenger = InstagramMessenger(http_client, get_messenger_settings())
    line = ResultLine(position=1, total=3, name="Kronotrop", area="Beşiktaş")
    result = await messenger.send(
        recipient_id=account.platform_user_id,          # the user's IGSID
        message=result_reply(line, item.source_message_id),  # "1/3 · Kronotrop · Beşiktaş"
        last_user_message_at=chat_message.received_at,  # Meta's time of their last message
    )
```

- **Replies to saved reels.** A message with `reply_to_message_id` is sent with `reply_to.mid`, so Instagram shows the saved reel above the line.
- **24-hour window.** Before every request, retries included, the client checks the time since the user's last message. Past `INSTAGRAM_REPLY_WINDOW_HOURS` (at most 24; larger values are refused) it sends nothing more: `send` returns `OUTSIDE_REPLY_WINDOW` with the number of requests already made, and logs `dm_skipped_outside_reply_window`. Meta's own "outside the window" answer is reported the same way.
- **Retries.** Only failures that show the message was not taken are retried, with exponential backoff up to `SEND_API_MAX_ATTEMPTS`: Meta's throttling errors and connections that never opened. A timeout after sending or any 5xx, 503 included, may have delivered the message, so it raises `MessengerDeliveryUnknownError` and is not repeated. This avoids repeating a message that may already have been delivered. Meta documents no guarantee about it, so a duplicate is still possible if Meta reports throttling for a message it did take. Every other failure raises a `MessengerError` subclass.
- **Languages.** Every save-flow template takes a `ReplyWording`, the bot's own words in the user's language, from `reply_wording(language, localized=None)`:
  - wording passed as `localized` is used as it is, for any language;
  - otherwise the built-in English or Turkish wording, chosen by the primary subtag (`tr-TR` → Turkish);
  - otherwise `ReplyWordingUnavailableError`. Nothing falls back to English silently.

  For other languages the caller supplies the wording; `has_built_in_wording(language)` tells it when it must. (The response agent no longer translates it: since record 0020 a chat answer uses no `ReplyWording` at all.) Supplied wording is validated when it is built: every field non-empty, and exactly the placeholders listed on `ReplyWording`, as bare names such as `{collection}`. A format spec (`{collection:.0}`), a conversion (`{collection!r}`), an index or an attribute is refused, so a caller's value is always shown whole. Names, open categories, option labels, count labels and other values are shown exactly as passed in.
- **Logs** hold the kind of message, the attempt, the HTTP status and Meta's error code, never the recipient, a message id, the text or the token.

## Signup gate

Every Instagram message goes through the signup gate ([`app/signup/gate.py`](../app/signup/gate.py), decision record [0023](decisions/0023-signup-and-instagram-linking.md)) before ingestion. The [signup website](#signup-website) verifies the email, hands out pairing codes and takes the website's confirmation.

| Message | What happens | Reply |
|---|---|---|
| A tap on "Yes, link" under the confirmation | Confirms that pairing request, if this sender claimed it and it is still open. If the website confirmed already, it links the account | "Now go back to the website…", or "Your account is linked…", or "no longer open" |
| A tap on "No" | Cancels that pairing request | "Cancelled…" or "no longer open" |
| `LINK <code>` (any case; spaces and dashes ignored; a code always has at least two digits and two letters, so "link pasta bar" is ordinary chat) | Claims the open request with that code | The confirmation with the masked email and two buttons, or "didn't work", "already used", "too many wrong codes", or "already linked" when the sender's account already has an email |
| Anything else, from a sender with a `platform_account` | Passes on to ingestion, as before | — |
| Anything else, from any sender, with `SIGNUP_MODE=open` | Passes on to ingestion, as before | — |
| Anything else, from a sender without an account, with `SIGNUP_MODE=required` | Nothing is stored | A reminder, at most once per `SIGNUP_REMINDER_INTERVAL_SECONDS`, for the step the sender is on: the confirmation again if they claimed a code but didn't tap; "go back to the website and confirm there" if they tapped "Yes, link"; otherwise the signup link (it also tells someone who deleted their data to sign up again), or for a share "send this post again after signup" |

- **Signup off.** With `SIGNUP_MODE=off` there is no gate at all: every message goes to ingestion as before, `/signup` answers 404, and the chat worker has no Stytch client, no `send_signup_reply` job and no signup cleanup. If people linked an email before signup was turned off, their "delete my data" still deletes everything in Savely; the Stytch user waits in `provider_account_deletion`, and the bot says that step is still running, until signup is on again.
- **Codes and taps are always handled by the gate** while signup is `open` or `required`, also from linked users, so they never reach chat routing, `conversation_msg` or the logs.
- **Wrong codes.** A sender may send `PAIRING_MAX_FAILED_CLAIMS_PER_HOUR` codes that match no request in an hour. After that, every code gets "too many wrong codes" without being looked up, until the hour has passed. Each code is counted before it is looked up, in one Redis transaction, so codes sent at the same moment can't all slip past the limit; a code that matched a request is taken off the count. A repeated webhook counts once.
- **Replies** are fixed English text ([`app/signup/replies.py`](../app/signup/replies.py)), sent by the chat worker's `send_signup_reply` job within Instagram's 24-hour window. One job per message id, so a webhook delivered twice gets one reply. Before the confirmation, the job looks up the sender's username (`GET <graph api>/<IGSID>?fields=username`, Meta's User Profile API) and keeps it on the request for the website; if that fails, the confirmation is still sent and the username stays empty, and the website asks the user to send the code again.
- **Redis** holds two keys per sender, `savely:signup:<platform>:<sender id>:reminder|failed_claims`, and one per verified email, `savely:signup:web:<provider user id>:codes`. All expire by themselves; "delete my data" deletes them for each of the user's accounts and their email.
- **Emailed codes** are limited before Stytch is called: `SIGNUP_MAX_EMAIL_CODES_PER_HOUR` per address, counted under a SHA-256 of the lower-cased address (`savely:signup:email:<digest>:email_codes`), and `SIGNUP_MAX_EMAIL_CODES_TOTAL_PER_HOUR` for the whole website (`savely:signup:email_codes`). Past either, the page says "Too many attempts". Neither key holds an email, and both expire within an hour. There is no per-IP limit yet: behind a tunnel or a hosting proxy the API sees the proxy's address, not the visitor's.
- **Logs** (`signup_code_claimed`, `signup_code_refused`, `signup_code_issued`, `signup_confirmation_answered`, `signup_confirmed_on_web`, `signup_cancelled_on_web`, `signup_signed_in`, `signup_invitation_queued`, `signup_invitation_skipped`, `signup_reply_not_sent`, `signup_handle_lookup_failed`, `signup_provider_failed`, `auth_provider_request_failed`) hold outcomes only, never a code, a token, a sender id, a username, an email or a message.

## Signup cleanup

The chat worker runs the signup cleanup ([`app/signup/cleanup.py`](../app/signup/cleanup.py), decision record [0023](decisions/0023-signup-and-instagram-linking.md) point 10) as an arq cron every `SIGNUP_CLEANUP_INTERVAL_SECONDS`. Each run:

1. Deletes up to `SIGNUP_CLEANUP_BATCH_SIZE` pairing requests that expired more than `WEB_SESSION_MINUTES` ago, whatever their status. When a deleted request's Stytch user never linked, its deadline in `provider_account_deletion` is moved to `UNLINKED_WEB_ACCOUNT_TTL_SECONDS` after its latest request was opened, if that is later.
2. Deletes up to `SIGNUP_CLEANUP_BATCH_SIZE` due Stytch users (`DELETE /v1/users/{user_id}`, which also ends their sessions), then their rows. A never-linked user that linked in the meantime is kept; a user recorded by "delete my data" is always deleted. One that still has a pairing request waits until the request is cleaned up. If Stytch fails, the row stays with `failed_attempts` raised by one, and the run stops deleting until the next one.

"Delete my data" records the user's Stytch user in the same table, due at once, and the chat worker tries to delete it at Stytch right after the commit; the cleanup retries it if Stytch was down. The user's data in Savely is gone either way. While the Stytch deletion waits, the bot's "done" message adds that the sign-in email is still being removed, and the website deletes that Stytch user before letting the same email sign in again (or asks the person to try again in a few minutes if Stytch is still down). Only a form does that; opening a page with such a session just signs the browser out.

Every Stytch user is known to Savely: emailing a sign-in code creates it at Stytch, and the website records it right then as `never_linked`, due `UNLINKED_WEB_ACCOUNT_TTL_SECONDS` later (a later code moves the deadline later). So a person who asks for a code and never comes back is deleted at Stytch after 7 days. "Delete my data" also records the Stytch users behind pairing requests the user's Instagram account claimed, if they never linked, because those requests are deleted with the user.

The cleanup logs `signup_cleanup_finished` and `provider_accounts_deleted` with counts only, and `provider_account_deletion_failed` with the error's class name; never an id or an email. To see what waits:

```sql
SELECT reason, count(*), min(delete_after), max(failed_attempts)
FROM provider_account_deletion GROUP BY reason;
```

## Signup website

The API serves the signup website itself, as server-rendered pages under `/signup` ([`app/web/signup.py`](../app/web/signup.py), templates in [`app/web/templates/`](../app/web/templates/)). One process and one address serve the webhook and the website, so `SIGNUP_BASE_URL` is the API's public HTTPS address followed by `/signup`.

| Step | Page | What happens |
|---|---|---|
| 1 | `GET /signup` | A short explanation of Savely and its signup steps; the user enters their email |
| 2 | `POST /signup/email` | Stytch emails a code (`/v1/otps/email/login_or_create`) |
| 3 | `GET`, `POST /signup/code` | The user enters the code; Stytch checks it and opens a session for `WEB_SESSION_MINUTES` (`/v1/otps/authenticate`) |
| 4 | `GET /signup/pair` | Shows where the pairing is. While it waits for Instagram, it reloads itself every `SIGNUP_STATUS_REFRESH_SECONDS` |
| 5 | `POST /signup/pair` | Shows a new pairing code once, e.g. `LINK 7KQ2-M9XD`, with an "Open Instagram chat" link. Only its digest is stored |
| 6 | (Instagram) | The user sends the code to the bot and taps "Yes, link" |
| 7 | `GET /signup/pair` | "You're linking @handle": **Link this account** (`POST /signup/confirm`) or **Cancel** (`POST /signup/cancel`) |
| 8 | | Once both sides confirmed, in either order, one transaction creates the user and its `platform_account` (or reuses a grandfathered one), writes the `web_identity` and marks the request linked ([`app/signup/linking.py`](../app/signup/linking.py)). The bot says "Your account is linked" |

- **Security.** Opening a page changes nothing in Savely or at Stytch; it only checks the session. Only forms change something, and every form carries a CSRF token that must match the CSRF cookie. Every request after sign-in is checked with Stytch first (`/v1/sessions/authenticate`, which doesn't extend the session). Cookies are `Secure`, `HttpOnly`, `SameSite=Lax` and limited to `/signup`. Every page is sent `Cache-Control: no-store`, `Referrer-Policy: no-referrer` and a Content-Security-Policy that forbids framing and scripts. A form body over 4 KB is refused unread.
- **Browser sessions.** A pairing request belongs to the browser session that opened it, by a digest of Stytch's session id. Another browser can't see, confirm or cancel it. A new code cancels the session's older unfinished request.
- **Limits.** One verified email gets `PAIRING_MAX_CODES_PER_HOUR` codes an hour. An email that is already linked gets none. Stytch limits the email codes and attempts itself.
- **"Use a different email"** on every signed-in page revokes the Stytch session (`/v1/sessions/revoke`).
- **Tests** never call Stytch: they use [`app/auth/fakes.py`](../app/auth/fakes.py), whose code is always `000000`, and the recorded shapes in [`tests/fixtures/stytch/`](../tests/fixtures/stytch/).

### Run the whole signup behind a tunnel

These steps run the full signup on one machine that serves the API through a public HTTPS tunnel, for example a teammate's machine. Nothing here needs a code change: only `.env`.

1. **Get the branch and the configuration.** Check out the branch, then add every variable that is new in `.env.example` to `.env` (the signup and auth provider sections). `make up` refuses to start while one is missing, and names it.
2. **Stytch keys.** In the Stytch dashboard, open the project's **Test** environment, then **Project ID & API keys**. Put the project id in `AUTH_PROVIDER_PROJECT_ID` and the secret in `AUTH_PROVIDER_SECRET`, and keep `AUTH_PROVIDER_API_URL=https://test.stytch.com`. These go only in `.env`: never in git, chat or a ticket. For live users, use the **Live** environment's id and secret with `https://api.stytch.com`.
3. **Start a tunnel** to the API's port (`API_PORT`, `8000` by default), for example `ngrok http 8000` or `cloudflared tunnel --url http://localhost:8000`, and note its `https://` address.
4. **Point Savely at the tunnel** in `.env`:
   ```bash
   SIGNUP_BASE_URL=https://<your tunnel>/signup
   INSTAGRAM_BOT_USERNAME=<the bot's Instagram username, without @>
   SIGNUP_MODE=required         # or open: existing users and LINK codes work either way
   ```
   In the Meta app, the webhook's callback URL must be `https://<your tunnel>/webhooks/instagram` (see [Connect the Meta app](#connect-the-meta-app)).
5. **Start and migrate:**
   ```bash
   make up && make migrate
   ```
   `make migrate` adds the `web_identity` table (migration `0005`). After changing `.env` later, run `docker compose up -d` again so the API and the chat worker read it.
6. **Check it.** `curl https://<your tunnel>/health` answers `{"status":"ok"}`, and `https://<your tunnel>/signup` shows the email page.
7. **Sign up** from a phone with an Instagram account that has no Savely account yet:
   1. DM the bot anything: it answers with the signup link (`SIGNUP_MODE=required`).
   2. Open the link, enter your email, then the code from the email.
   3. Tap **Get my code**, then **Open Instagram chat**, and send the `LINK …` message.
   4. Tap **Yes, link** in the chat, and **Link this account** on the website (either order).
   5. The bot says "Your account is linked", and the website says "You're all set". Share a post: it is saved.

**Without a real inbox.** In Stytch's Test environment, the email `sandbox@stytch.com` returns a success without sending anything, and the code `000000` then signs in. Stytch's sandbox answers are fixed sample values, so every tester who uses it gets the same Stytch account, so after one link it shows "This email is already linked": use "delete my data" for that Instagram account, or a real email.

**When something fails:**

| What you see | Likely cause |
|---|---|
| The website says "We couldn't reach our sign-in service" | Wrong Stytch id or secret, or the Test id with the Live URL. The API log has `auth_provider_request_failed` with the status code and Stytch's `error_type`, e.g. `unauthorized_credentials` |
| Every page goes back to the email page | The cookies were not kept: open the site through its `https://` address, not `http://localhost` from another device |
| The bot's link points to an old address | `SIGNUP_BASE_URL` was not updated after the tunnel's address changed (free tunnels change on every start), or the services were not restarted |
| "We couldn't confirm your Instagram account" | The username lookup failed; send the same `LINK …` message again |

## Logging

Logs are structured: one JSON object per line, written to stdout. Put data in `extra`, not in the message:

```python
import logging

logger = logging.getLogger(__name__)
logger.info("item_indexed", extra={"item_id": str(item.id), "step": "extract"})
```

Never log secrets, tokens, raw webhook bodies or personal data.

What the logging setup does for you:

- `LOG_LEVEL` applies to every logger, including uvicorn's and other libraries'.
- There is no access log. Uvicorn's access records hold the client's address and the full query string, so they are switched off. To see a request in the logs, log it from the application code, without personal data.
- The API is started with `--ws none`. It has no WebSocket endpoints, and uvicorn would otherwise log the address and query string of every WebSocket handshake.

### Timing

Both workers log how long each part of their work took (SAV-40), so a slow save or answer can be broken down. Each timing record is one JSON line at `INFO`, written by `app.logging_config.timed()` when the part ends. It holds ids, names, counts, `duration_ms` and `outcome`, and never a caption, transcript, question, reply, tool argument or result, media link or token. Durations come from a monotonic clock, in milliseconds with one decimal. Timing changes no behaviour. Classify and speech-to-text run at the same time (SAV-65), so their records come in the order they end.

**Every timing record has:**

| Field | Meaning |
|---|---|
| `message` | Which kind of record it is (tables below) |
| `duration_ms` | How long the part took |
| `outcome` | `ok`, or what the part set itself (below). An error that escaped the part is `error`, and a cancellation (the run's deadline, a shutdown) is `cancelled`, unless the part had set an outcome first |
| `error` | The class name of the error that escaped the part, such as `ModelUnavailableError`. Never its message |

**Indexing** (`python -m app.pipeline.worker`). Every record of a job also has `saved_item_id` and `job_try`.

| Message | One per | Extra fields and outcomes |
|---|---|---|
| `indexing_job_started` | run of a job | `queue_wait_ms`: from when the run was due (after a retry, from the end of its delay) to its start. `since_queued_ms`: from when the job was first queued, earlier runs and their delays included. No `duration_ms` |
| `indexing_run_timed` | run | outcome `indexed`, `gone`, `not_pending`, `failed` (also out of credits, and the last try), or `retry` (with `error: RetryLaterError`) |
| `indexing_step_timed` | part of a run, in the order they end: `start`, `fetch`, `read_post`, `classify` and `transcribe` (at the same time, either first), `extract`, `normalize`, `embed`, `finish`, `confirm` | `step`. Outcome `done`, or `reused` for a step an earlier run finished. `start` (reading the payload and the item, reserving a try) ends `gone`, `not_pending` or `failed` when the run stops there, and has `since_received_ms`: from the user's share, as the platform dated it, to the end of the start. `fetch` has `media_kind`, `unavailable_reason`, `has_audio`, `media_duration_seconds`. `classify` has `type`. `transcribe` has `speech_outcome` and ends `failed` when speech-to-text failed without failing the save. `extract` has `escalation` (`not_needed`, `no_media`, `found`, `not_found`). `confirm` ends `done` with `since_received_ms` to the end of the confirmation (share to "Saved as" note) only when the note was delivered; otherwise it ends `failed`, `outside_reply_window` or `skipped`, with `reason` (the error's class name, or `no_recipient`), and no `since_received_ms`, so the wait counts delivered notes only |
| `indexing_phase_timed` | part of `fetch` | `step: fetch`, `phase`: `download` (ends with the unavailable reason when the link was refused, too large or not media), `probe`, `video_copy`, `still`, `store` (with `file`) |
| `model_call_timed` | model call | `step`, `role` (`classifier`, `transcriber`, `text`, `escalation`, `embedder`), `operation`, `model` (the model that answered). `questions` for a decision, `texts` for an embedding, `attempts` for speech-to-text (2 when the fallback ran), `finish_reason` and `tool_calls` for a reply. The escalation is the `escalation` call inside `extract`; normalization's calls are the `classifier` and `embedder` calls inside `normalize` |

The time a step spent outside its model calls (reading the media, extracting the audio with ffmpeg, writing to Postgres) is the step's `duration_ms` minus its model calls'. Recording a failure is part of the run, not of a step.

**Chat** (`python -m app.agent.worker`). Every record of a try also has `chat_run_id`, a random id made for that try, and `job_try`. No id of the user, the message or an item is logged, and no text.

| Message | One per | Extra fields and outcomes |
|---|---|---|
| `chat_job_started` | try of a job | `queue_wait_ms` and `since_queued_ms`, as for indexing. No `duration_ms` |
| `chat_run_timed` | try | outcome: the `ChatOutcome` (`answered`, `already_sent`, `failed`, …) or `retry` |
| `chat_phase_timed` | part of a try | `phase`: `prepare` (reading the message, memory and profile, and the route's decision; outcome `answer`, `collection_hint`, `store_only` or a `ChatOutcome` that ends the try), `agent` (the whole agent run), `send` and `store`. A `send` has `kind` (`answer`, `collection_confirmation`, `deletion_done`, `error_message`), `results` and `complete`. One that delivered every message has `since_received_ms` from when the user sent the text; one stopped by the closed reply window ends `incomplete` without it, so the wait counts complete sends only |
| `agent_step_timed` | text-model call of the agent | `step` (the loop's step), `kind` (`tool_step`, `answer_step`), `tool_calls`. Outcome `tool_calls`, `reply`, or `error`: `SchemaOutputError` is an answer cut off at the output limit, which the agent asks for again |
| `agent_tool_timed` | tool call | `tool`: the tool's name, `unknown_tool` for a name the model made up (it may hold private text), or the toolbox's own `begin_turn` and `result_cards`. `offered_items` (a count) for a model's tool call. Outcome `error` also when the tool returned an error to the model (a bad argument, an unknown item or tool); its text is never logged |
| `model_call_timed` | model call | as for indexing, with `phase` (and `tool` inside a tool call) instead of `step`. The agent's own text-model calls appear here too (`role: text`), next to their `agent_step_timed` record |

#### Measure locally

The baseline and the after numbers are measured by Muhammed and Claude on the real models, outside the agent worktrees (SAV-22). Every model call costs money, so this is never run by an agent or in CI. Logs and the summary stay outside Git: they hold item ids and timings, and the reels and questions themselves are private.

1. In the checkout to measure, note the commit and the models: `git rev-parse HEAD`, and `DECISION_MODEL`, `TEXT_MODEL`, `TEXT_MODEL_PROVIDER`, `ESCALATION_MODEL`, `TRANSCRIPTION_MODEL`, `TRANSCRIPTION_FALLBACK_MODEL` and `EMBEDDING_MODEL` from `.env`. Keep `LOG_LEVEL=INFO` or lower.
2. Start everything as usual (`docker compose up --build --detach --wait` and the tunnel, see [Instagram webhook](#instagram-webhook)), then note the start: `SINCE=$(date -u +%Y-%m-%dT%H:%M:%SZ)`.
3. Share at least 10 reels to the bot, **one at a time**: wait for each "Saved as" note before the next, so no save waits behind another. Then send at least 10 questions, one at a time, each after the last answer. Note each case's kind and language.
4. Save the workers' logs outside the repo:
   ```bash
   mkdir -p ~/savedagent-timing/<label>
   docker compose logs --no-log-prefix --since "$SINCE" worker > ~/savedagent-timing/<label>/worker.jsonl
   docker compose logs --no-log-prefix --since "$SINCE" chat_worker > ~/savedagent-timing/<label>/chat_worker.jsonl
   ```
5. Summarize them; this reads the files only:
   ```bash
   python -m scripts.timing_summary ~/savedagent-timing/<label>/*.jsonl
   ```
   It prints one markdown table per timed part: the count, the median and the slowest in milliseconds, and every outcome other than success. "Indexing: share to saved note" (the `confirm` row) is the time the user waits for the note, over delivered notes only; "Chat: text to answer" (the `send / answer` row) is the time they wait for an answer, over complete sends only. Notes and answers that didn't arrive are counted under "Other outcomes" of the `confirm` step and the `send / answer` phase. "Model calls" counts the calls per step and role, for the before/after call counts.
6. Post on the ticket: the commit, the models and provider, how many cases of which kind and language, the summary's medians and slowest, and the failures. Not the reels, the questions or the logs.

For an after table, repeat the same cases with the same models and settings. If the commit or a model changed in between in a way that affects the comparison, measure the baseline again on the same setup and say so.

**A speed change** (such as SAV-65) must also save the same things, and both passes must start from the same database: the vocabulary is shared, so a second pass on top of the first finds the first pass's values as exact hits and makes fewer model calls. Before the first pass, dump the database outside the repo (`docker compose exec -T db sh -c 'pg_dump -U "$POSTGRES_USER" -Fc "$POSTGRES_DB"' > ~/savedagent-timing/start.dump`), and restore that dump before the second (`pg_restore --clean`), or run each pass on its own copy. Restoring replaces the local database, so do it only on one you can lose. After each pass, keep what the saves became and what they cost, outside the repo:

```bash
QUERY="SELECT created_at, status, type, category, tags, fields, summary FROM saved_item WHERE created_at >= '$SINCE' ORDER BY created_at"
docker compose exec -T db sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -A -F "|"' <<< "$QUERY" > ~/savedagent-timing/<label>/saves.txt
grep '"saved_item_indexed"' ~/savedagent-timing/<label>/worker.jsonl > ~/savedagent-timing/<label>/costs.jsonl
```

Compare `saves.txt` of the two passes line by line: the type, category, tags, fields and summary of each case should match. The text model's wording can vary between any two runs, so tell a difference caused by the change (another value for the same wording, a value matched in one pass and new in the other) from ordinary model variation, and note which. `costs.jsonl` gives each save's `cost_usd`, `model_calls` and `escalated`; post the totals and the medians, not the lines.

## Indexing pipeline

Every saved item is understood once, when it is saved (`docs/ARCHITECTURE.md` §3.3, decision record [0012](decisions/0012-indexing-pipeline.md)). The webhook queues one `index_saved_item` job per item, and the worker runs these steps:

1. **Fetch:** download the media from the link the platform sent and keep a 360p copy, a still picture, or a smaller image. A reel shared by DM comes without a file, so it is indexed from its caption only. Nothing is ever read from a post's page.
2. **Classify:** one decision-model call on the media, the caption and the collection hint: the built-in type (or none of them), and whether the post lists several things.
3. **Speech-to-text**, at the same time as classify (SAV-65, record [0022](decisions/0022-concurrent-indexing-steps.md)): both need only the fetched media. Each records its own result; if one fails in a way that may pass later, the other finishes first and the next run reuses it, while out of credits, a deleted user, the last try or the deadline stops both. Whether to transcribe, ffprobe decides: a file without an audio track has no speech. A file with one is always transcribed, by the default model and then the fallback. A final transcript with fewer than `TRANSCRIPT_MIN_SPEECH_CHARACTERS` letters and digits counts as no speech; letters of every script count, and so do digits and the marks that combine with letters, while spaces, punctuation and symbols such as ♪ don't. A model that fails is never taken as silence. If both models fail, or the default hears nothing and the fallback fails, the `transcribe` step is recorded as `failed` (with `outcome: failed` and the error) and the save **goes on without a transcript**, as for a reel with no speech; a successful empty or near-empty answer is recorded as `done` with `outcome: no_speech` instead. Out of credits (HTTP 402) is not a failed transcription: see below.
4. **Extract:** the text model fills in the type's schema and, in the same call, the **save note**: one short line in the user's language saying what was saved ("Saved: White Pizza, a pizza place in Maslak"), from the post's own facts (decision record [0021](decisions/0021-model-written-save-notes.md)). When a type needs an entity and none was named, the escalation model watches the media.
5. **Normalize:** open values (category, tags, cuisine, subject…) go through the shared vocabulary: exact hit, privacy gate, then match-or-new (§3.4). The values' model calls run at the same time, at most `VOCAB_NORMALIZE_CONCURRENCY` at once, with one embedding call for all of them; a field's values keep their order, so the results are those of one value at a time.
6. **Embed** the summary and transcript, mark the item `done`, and **confirm**: send the save note by DM, with the collection the user typed for the post, if any ("… · 📁 Food"). It is in the language the user last wrote in, or English until they have written anything. If the model wrote no usable note, a short English "Saved" goes out instead, and `save_note_fallback` logs why (`missing`, `empty` or `too_long`), never the note.

Each step's result is kept in `enrichment_run`, so a job that runs again continues where it stopped. A run that can't read its payload or item, or that passes `INDEXING_RUN_DEADLINE_SECONDS`, runs again too, and an ffmpeg or ffprobe run it was waiting for is stopped and reaped first. That deadline starts before the payload is read, so a slow start (for example, the user's row locked by "delete my data") uses the same budget as the steps. An item gets `INDEXING_MAX_TRIES` runs in all, a hard cap counted on the item across requeues and checked before each run starts; the last marks it `failed` as well as it can. **Out of credits is never retried** (SAV-47): a `ModelCreditsError` (HTTP 402) from any model, including either speech-to-text model, is recorded on its step and marks the item `failed` on the run it happened in, whatever tries are left. The fallback speech model is not asked after the default's 402, the job is not run again, and the worker logs one error line, `saved_item_indexing_out_of_credits`, with the step, operation and model only. A run after a later step failed asks speech-to-text again if it had failed, because only finished steps are skipped. Whatever a job couldn't write, the **stuck-item sweeper** repairs: an arq cron in the worker that, every `INDEXING_SWEEP_INTERVAL_SECONDS`, finds items still `pending` or `enriching` that no job has worked on for `INDEXING_STALE_AFTER_SECONDS`, and queues each again (tries left, payload still there) or marks it `failed`. An item marked `failed` that has a collection the user named gets one "Saved to …" message, from the indexer or the sweeper, whichever failed it (see [Collection names after a share](#collection-names-after-a-share)). It reads Postgres only, takes each owner's row lock with `SKIP LOCKED`, and is safe with several workers. The worker reads only the indexing queue; chat jobs wait in theirs. Logs hold, for each item, its type, whether it was escalated, and the cost of its model calls.

Run the worker on your machine (it reads `.env`, and needs ffmpeg, Postgres and Redis):

```bash
docker compose up --detach --wait db redis
python -m app.pipeline.worker
```

Under Compose, the `worker` service runs the same command from the image, which includes ffmpeg. It reads `.env` whole, because it needs nearly every setting, and overrides the database and Redis URLs and the media folder for the Compose network. With the dummy `OPENROUTER_API_KEY` from `.env.example`, every model call is refused, and the items it picks up end as `failed`.

**Media** is kept in `MEDIA_STORAGE_DIR` (`./media` on your machine, git-ignored; the `media_data` volume under Compose), in a folder per user and item. "Delete my data" removes the user's folder. A hosted object store comes with deployment.

**Prompts** are in [`app/pipeline/prompts.py`](../app/pipeline/prompts.py), in one `PipelinePrompts` object with a version. The version is stored with each step's result. Change the version with any change to the wording, and score the change on the eval set (AGENTS.md §4).

The worker reads `Settings`, `ModelSettings`, `MessengerSettings` and `PipelineSettings` (in [`app/config/`](../app/config/), one module per group). The pipeline's own variables:

| Variable | Meaning |
|---|---|
| `MEDIA_STORAGE_DIR` | The folder that stands in for object storage |
| `MEDIA_DOWNLOAD_TIMEOUT_SECONDS`, `MEDIA_MAX_DOWNLOAD_BYTES` | Time limit and largest size of one download. Larger media is skipped and the item indexed from its text |
| `MEDIA_STORED_HEIGHT_PIXELS` | Height of the stored copies (360). Smaller media keeps its size |
| `FFMPEG_PATH`, `FFPROBE_PATH`, `MEDIA_TOOL_TIMEOUT_SECONDS` | The two programs, and the time limit of one run |
| `MEDIA_TOOL_STOP_TIMEOUT_SECONDS` | A run that times out, or is cancelled by the run's deadline, stops its own child: SIGTERM, then SIGKILL if it hasn't exited within this time, then waits up to this time again for it to be reaped. A cancellation during that clean-up doesn't cut it short |
| `TRANSCRIPT_MIN_SPEECH_CHARACTERS` | The near-empty rule above |
| `CLASSIFY_IS_LIST_MIN_PROBABILITY` | A post counts as a list from this probability of yes |
| `EXTRACTION_TEMPERATURE`, `EXTRACTION_MAX_OUTPUT_TOKENS` | Sampling and reply length of extraction and the escalation |
| `VOCAB_PRIVACY_MIN_PROBABILITY` | Wording enters the shared vocabulary only with at least this probability of being generic |
| `VOCAB_ALIAS_MIN_PROBABILITY`, `VOCAB_ALIAS_MIN_USERS` | A candidate alias is verified after matches this confident from this many different users |
| `VOCAB_MAX_VALUE_LENGTH`, `VOCAB_PHONE_MIN_DIGITS` | Longer wording, or wording with a phone-like run of this many digits, never enters the vocabulary |
| `VOCAB_MATCH_CANDIDATES` | How many nearby values the decision model chooses from |
| `VOCAB_NORMALIZE_CONCURRENCY` | How many open values of one item are normalized at the same time (exact hit, privacy gate, match-or-new); each uses a database connection only while it reads or writes |
| `INDEXING_CONCURRENCY` | Jobs one worker runs at once; a bulk import fans out over every slot of every worker |
| `INDEXING_MAX_TRIES`, `INDEXING_RETRY_DELAY_SECONDS` | Runs of one job, and the wait before the next run, multiplied by the run's number |
| `INDEXING_RUN_DEADLINE_SECONDS` | How long one run may take, from before it reads the payload to the end of its last step. A run that passes it stops itself, records where it was, and runs again; the last try marks the item `failed` |
| `INDEXING_FAILURE_RECORDING_SECONDS` | How long recording a failure may take after that, from one deadline. If the database doesn't answer in time, the failure is only logged, the job still ends itself, and the sweeper repairs the item later |
| `INDEXING_CLEANUP_RESERVE_SECONDS` | Time kept free for clean-up after a stopped run, at least twice `MEDIA_TOOL_STOP_TIMEOUT_SECONDS` |
| `INDEXING_JOB_TIMEOUT_SECONDS` | arq's own limit on one run, a backstop that cancels without a retry. Must be longer than the run deadline, the recording time and the clean-up reserve together |
| `INDEXING_SWEEP_INTERVAL_SECONDS` | How often the stuck-item sweeper runs. It must divide a minute, or be whole minutes that divide an hour |
| `INDEXING_STALE_AFTER_SECONDS` | How long an unfinished item goes without any job working on it before the sweeper takes it. Longer than a whole run plus every retry wait |
| `INDEXING_SWEEP_BATCH_SIZE` | The most stuck items one sweep repairs. Items whose owner's row is locked are skipped and don't count, so a locked owner can't hold up other users |

## Models

Every model call goes through [OpenRouter](https://openrouter.ai) with one key, and every model sits behind a small interface in [`app/models/base.py`](../app/models/base.py). Which model serves a role is a setting, so a model is swapped in `.env` without a code change. The choices and their measurements are in decision record 0008 (SAV-7), and the escalation model's in [0022](decisions/0022-video-model.md) (SAV-61); how the clients work is in [0010](decisions/0010-model-clients.md).

| Interface | Role | Model (setting) | Endpoint |
|---|---|---|---|
| `Classifier.decide` | Fixed decisions: typed questions answered with probabilities | `google/gemini-decision-1` (`DECISION_MODEL`) | `POST /api/alpha/decisions`, its own contract, not chat completions |
| `Transcriber.transcribe` | Speech-to-text | `microsoft/mai-transcribe-2` (`TRANSCRIPTION_MODEL`), then `openai/gpt-transcribe` (`TRANSCRIPTION_FALLBACK_MODEL`) | `POST /api/v1/audio/transcriptions` |
| `Generator.generate` | Extraction and the response agent: text, JSON that follows a schema, tool calls | `deepseek/deepseek-v4.1-flash` (`TEXT_MODEL`), pinned to one provider | `POST /api/v1/chat/completions` |
| `Generator.generate` | Escalation: watch the video when the text gave no entity | `google/gemini-3.5-flash-lite` (`ESCALATION_MODEL`) | `POST /api/v1/chat/completions`, with the video inline |
| `Embedder.embed` | Embeddings | `openai/text-embedding-3-large` (`EMBEDDING_MODEL`) at `EMBEDDING_DIMENSION` | `POST /api/v1/embeddings` |

```python
from app.config.models import get_model_settings
from app.models.base import GenerationRequest, Message, YesNoQuestion
from app.models.factory import build_model_clients, open_http_client

settings = get_model_settings()
async with open_http_client(settings) as http_client:
    models = build_model_clients(settings, http_client)

    decision = await models.classifier.decide(
        ["the caption", video], [YesNoQuestion("is_list", "Is this a list of several things?")]
    )
    transcript = await models.transcriber.transcribe(audio)
    reply = await models.text_generator.generate(
        GenerationRequest(messages=[Message(role="user", content="…")])
    )
    vectors = await models.embedder.embed(["a cosy café"])
```

**The boundary.** Code outside `app/models/` imports only `app.models.base` (the interfaces), `app.models.errors` and `app.models.factory`. It never imports a model SDK, a client class or the HTTP transport. `tests/models/test_model_boundary.py` fails if it does.

**In tests, use the fakes** in [`app/models/fakes.py`](../app/models/fakes.py): `FakeClassifier`, `FakeTranscriber`, `FakeGenerator` and `FakeEmbedder`. They make no network call, return what the test scripted (or raise a scripted error), and record the calls they received.

**What the results tell you**

- **Decisions:** one answer per question, by key. A question the model refused, left out or answered unusably comes back as `Unanswered`; the others stay valid.
- **Transcripts:** `model` is the model whose answer it is, and `attempts` lists every model that was asked. `language`, `segments` and `words` are `None` when the model did not return them, which is always the case for the fallback model. **An empty transcript is a result, not an error:** it means no model heard words. A **failure** is raised as `TranscriptionFailedError`, and only when both models failed for a reason other than credits. **Out of credits** (HTTP 402) from either model is raised as `ModelCreditsError` itself: after the default's 402 the fallback is not asked, and a fallback's 402 is never wrapped in `TranscriptionFailedError` or turned into the default's empty transcript. The full table is in [record 0010](decisions/0010-model-clients.md#speech-to-text-an-empty-transcript-is-a-result-a-failure-is-an-error).
- **Generation:** `structured` holds the parsed JSON when a schema was requested. `tool_calls` holds the calls with parsed arguments.
- **Embeddings:** every vector has exactly `EMBEDDING_DIMENSION` components, or the call raises `EmbeddingDimensionError`.

**Errors** are all subclasses of `ModelError` ([`app/models/errors.py`](../app/models/errors.py)). A call that times out, is rate-limited or hits a server error is retried with a doubling wait (`OPENROUTER_MAX_ATTEMPTS`, `OPENROUTER_RETRY_*`); anything else fails at once. An HTTP 402 (`ModelCreditsError`) gets one attempt, and nothing above the transport retries it: not the speech-to-text fallback, not the indexing job.

| Error | Meaning |
|---|---|
| `ModelRequestError` | The request was rejected. Subclasses: `ModelAuthenticationError` (key refused), `ModelCreditsError` (out of credits; never retried, and it fails the item at once) |
| `ModelRateLimitError`, `ModelUnavailableError` | Still rate-limited, or timeouts and server errors, after the last attempt |
| `ProviderRouteUnavailableError` | The pinned provider cannot serve the call, and no other provider is allowed |
| `ProviderPinViolationError` | The reply does not prove that the pinned provider, and only it, served it. The reply is discarded |
| `ModelResponseError` | The answer was unusable. Subclasses: `SchemaOutputError`, `EmbeddingDimensionError` |
| `TranscriptionFailedError` | Both speech-to-text models failed, neither with a 402. The pipeline records a failed `transcribe` step and saves the item without a transcript |

**Nothing private is logged.** Logs and error messages hold the operation, the model, the HTTP status and the attempt number. They never hold the key, a caption, a transcript, a message, media, or a provider's own error text.

### The DeepSeek provider pin

DeepSeek's own API is hosted in China, and OpenRouter by default sends a model to whichever provider it likes. So the text model is **pinned to one provider endpoint hosted outside China**, and the pin is a setting:

```bash
TEXT_MODEL_PROVIDER=coreweave/fp8     # the endpoint's OpenRouter slug
TEXT_MODEL_PROVIDER_NAME=CoreWeave    # the name OpenRouter reports for it in routing metadata
```

- **Every request allows only that endpoint:** `provider: {"only": [slug], "order": [slug], "allow_fallbacks": false}`.
- **Every reply must prove where it was served.** Each request sends `X-OpenRouter-Metadata: enabled`, and OpenRouter then adds `openrouter_metadata` to the reply. The reply is used only if exactly one endpoint is `selected`, it is the pinned provider with the configured model (see dated ids below), and every attempt the router made went to that provider and model. After more than one attempt the history must be complete (one entry per attempt, the last one successful), or the earlier attempts are unidentified. Anything else (no metadata, malformed or ambiguous metadata, a missing or invalid attempt number, missing or incomplete history, another provider, a top-level `provider` field that disagrees) discards the reply with `ProviderPinViolationError`. Another provider listed only as an unselected candidate is fine: it was considered, not called.
- **Cache replays are refused.** OpenRouter strips the metadata from them, so they can't be proven. Keep response caching off for the text model.
- **No route means an error, never another host.** If the endpoint cannot serve a call (OpenRouter answers 404 or 503; a 503 is retried first), `generate` raises `ProviderRouteUnavailableError`.
- **Dated model ids** (SAV-50, [record 0010](decisions/0010-model-clients.md#dated-model-ids-sav-50)). OpenRouter can name the served model by its dated snapshot (`deepseek/deepseek-v4.1-flash-20260910`) while the request asked for the routable id (`deepseek/deepseek-v4.1-flash`). The served id counts as the configured model only when it is exactly `TEXT_MODEL`, or, when `TEXT_MODEL` is undated, the `canonical_slug` of `TEXT_MODEL`'s own model record (`GET {OPENROUTER_BASE_URL}/model/{TEXT_MODEL}`, whose `id` is "the routable slug used in API requests"). `app/models/openrouter/catalog.py` reads that record when a reply needs it, keeps the link for the life of the process, and fails closed: a record it cannot read discards the reply with `ProviderPinViolationError`. No spelling rule accepts an id: another date, a suffix or another letter case is refused.
- **Configure the undated id.** `.env.example` has `TEXT_MODEL=deepseek/deepseek-v4.1-flash`, which follows OpenRouter's current snapshot through the record. A dated `TEXT_MODEL` (last part eight digits, `...-20260910`) is a pinned snapshot: it is matched exactly, its record is never read, and it breaks when OpenRouter moves to a newer snapshot. A local `.env` switched to the dated id as the 24 Nov workaround goes back to the undated id.

**Why CoreWeave** (evidence read on 17 Nov 2026; the full comparison is in [record 0010](decisions/0010-model-clients.md#the-provider-that-serves-deepseek)):

- OpenRouter's provider list gives CoreWeave `datacenters: ["US"]`.
- CoreWeave's own list of all its availability zones has 60 zones in the United States, Canada and Europe, and none in China or elsewhere in Asia.
- CoreWeave lists DeepSeek V4.1 Flash among its hosted models, and OpenRouter's endpoint supports JSON-schema output and tool calls.

No page says which zone serves the endpoint. The owner-run live check at `b72c3716a959aae3167a097511de6e47ca159739` (28 Nov 2026, SAV-50) confirmed the route for one pinned chat completion: it was served by `CoreWeave` through `coreweave/fp8`, with the selected endpoint naming the dated id and the record linking it. The serving zone is still unproven, and the choice is waiting for the owner's confirmation. To change the provider, change both variables and add the new provider's serving-region evidence to a decision record. A company's home country alone is not evidence.

### Model settings

The model clients read these variables through `ModelSettings` in [`app/config/models.py`](../app/config/models.py), with `get_model_settings()`. It is a separate class from the API's `Settings`: the API and the migrations call no model, so they start without these. The same rules apply: no variable has a default, and an error names the variable without printing its value. The values in `.env.example` are the approved models; only `OPENROUTER_API_KEY` needs a real value, and only for real model calls.

| Variable | Meaning |
|---|---|
| `OPENROUTER_API_KEY` | The one key for every model call. Never commit a real one |
| `OPENROUTER_BASE_URL` | Base URL for chat completions, transcriptions and embeddings: `https://openrouter.ai/api/v1`. Must be `https` |
| `OPENROUTER_DECISIONS_URL` | Full URL of the decisions endpoint, which is not chat completions: `https://openrouter.ai/api/alpha/decisions`. Must be `https` |
| `OPENROUTER_MAX_ATTEMPTS` | How often one call is tried in total when it times out, is rate-limited or hits a server error. At least 1 |
| `OPENROUTER_RETRY_BASE_DELAY_SECONDS`, `OPENROUTER_RETRY_MAX_DELAY_SECONDS` | The wait before the second try, which doubles each time, and the longest wait |
| `DECISION_MODEL`, `DECISION_TIMEOUT_SECONDS` | Decision model id (`google/gemini-decision-1`) and the time limit of one request |
| `TEXT_MODEL`, `TEXT_TIMEOUT_SECONDS` | Text model id (`deepseek/deepseek-v4.1-flash`, undated: see [dated model ids](#the-deepseek-provider-pin)) and the time limit of one request, which also bounds the model-record read |
| `TEXT_MODEL_PROVIDER` | The one provider endpoint that may serve the text model, as an OpenRouter slug (`coreweave/fp8`). Must be hosted outside China. See [The DeepSeek provider pin](#the-deepseek-provider-pin) |
| `TEXT_MODEL_PROVIDER_NAME` | The name OpenRouter reports for that provider in a reply's routing metadata (`CoreWeave`). A reply not proven to come from it is discarded |
| `ESCALATION_MODEL`, `ESCALATION_TIMEOUT_SECONDS` | Video model id (`google/gemini-3.5-flash-lite`, chosen in record 0022) and the time limit of one request |
| `TRANSCRIPTION_MODEL`, `TRANSCRIPTION_RESPONSE_FORMAT` | Default speech-to-text model (`microsoft/mai-transcribe-2`) and its response format: `verbose_json` (with language and timestamps) or `json` |
| `TRANSCRIPTION_FALLBACK_MODEL`, `TRANSCRIPTION_FALLBACK_RESPONSE_FORMAT` | The model asked when the default fails or returns no words (`openai/gpt-transcribe`, which only accepts `json`) |
| `TRANSCRIPTION_TIMEOUT_SECONDS` | Time limit of one transcription request, for either model |
| `EMBEDDING_MODEL`, `EMBEDDING_TIMEOUT_SECONDS` | Embedding model id (`openai/text-embedding-3-large`) and the time limit of one request. The vector size is `EMBEDDING_DIMENSION` |
| `EMBEDDING_DIMENSION` | Shared with the database (see [Configuration](#configuration)): the vector size the embedding model is asked for, and the size every returned vector must have |

The Compose `api` service does not receive these variables, because the API calls no model. The `worker` service reads them from `.env` (see [Indexing pipeline](#indexing-pipeline)).

### Live smoke tests

`tests/live/` holds one real call per model client. They are **skipped** unless both `LIVE_MODEL_TESTS=1` and `OPENROUTER_API_KEY` are set, so `make check` never spends money. They send only invented text and one second of generated silence, and cost a fraction of a cent together. **A live run needs the owner's approval first.**

Tests do not read `.env`, so load it into your shell first:

```bash
set -a; source .env; set +a
LIVE_MODEL_TESTS=1 pytest -m live
```

The text-model test also checks, from the reply's routing metadata, that the pinned provider served it. Sending a video to the escalation model is not covered: the test sends text only.

### Live response agent check

`tests/live/test_response_agent_live.py` checks that the response agent, on the **real text model**, calls a search tool and answers with saved items (SAV-38). It asks four questions in English and Turkish ("What did i save?", "restaurants in Kadıköy", "kaydettiğim tatlıcılar", "netflixte ne izleyebilirim"), each three times, against the synthetic test saves; every question has matching saves, so each run must call `search_items` or `near` and send at least one item, and never more than `AGENT_MAX_RESULTS_PER_ANSWER`. "What did i save?" matches more saves than one answer shows, so its runs must also keep the rest for "show more". SAV-55 adds an Arabic question, a German one whose search falls back (its answer needs a notice), and the unclear English "Gave a restaurant", each three times: each run must answer, with no error, in the question's language, and make no call other than the agent's own steps (no wording translation). It also asks "delete my data" in Arabic and German: the model must write a question that the real decision model accepts, with the real number of minutes in it. The agent runs with the `AGENT_MAX_STEPS`, `AGENT_MAX_RESULTS_PER_ANSWER`, `AGENT_MAX_OUTPUT_TOKENS`, `AGENT_REASONING_MAX_TOKENS` and `DELETION_WORDING_MIN_PROBABILITY` of `.env.example`, not the unit tests' smaller ones. Search's filter normalization uses the real decision model too. Embeddings are offline (the test database stores 8-dimensional vectors), so ranking by meaning is not covered.

Every change to a model call or to the agent's prompts needs this check before its push (SAV-22, 24 Nov 2026). The owner runs it locally, never in CI and never in an agent's worktree, because the key must not go there. It is always skipped when `CI` is set (any value but empty, `0` or `false`), even with the live switch and a key, before any model client is built; `tests/live/test_response_agent_live_gate.py` checks this offline. It needs the live switch, the key and the test database; a run costs a few cents:

```bash
docker compose up --detach --wait db
set -a; source .env; set +a
LIVE_MODEL_TESTS=1 TEST_DATABASE_ADMIN_URL=postgresql+asyncpg://savely:change-me@localhost:5432/postgres \
  pytest tests/live/test_response_agent_live.py -v
```

`AGENT_REASONING_MAX_TOKENS` and `DELETION_WORDING_MIN_PROBABILITY` set in the environment override `.env.example` (e.g. `AGENT_REASONING_MAX_TOKENS=0` to compare with no reasoning budget); each run logs the effective settings (`live_settings`), never the environment itself. Add `-o log_cli=true --log-cli-level=INFO` to see each run's counts (`live_answer`, with model calls including failed and cut-off ones, cut-offs, completion and reasoning tokens and cost) and, for a person to read, the intros with a notice and the deletion questions with their button and "done" message. Each test id names the question and the run (`[en-What did i save?-2]`), so the passed runs per question are the rate to report. A failure says what happened, for example `no search tool was called: run=2 prompts=2026-11-25.1 answered_in=en model_calls=2 cut_offs=0 tools=[] items=0 kept_for_more=0`; `cut_offs` counts answers that were cut off and asked for again. Post the tested SHA, the text model and provider (`TEXT_MODEL`, `TEXT_MODEL_PROVIDER`), and the passed runs per question on the ticket.

### Live routing check

`tests/live/test_collection_routing_live.py` checks that the **real decision model** tells collection names from questions when they are sent right after a share (SAV-39, decision record 0018). It asks the production question (`ROUTING_PROMPTS`) about 28 synthetic texts in English, Turkish, Spanish and Japanese, half collection names ("Food", "Recipes to try", "Filmler", "para mi colección de viajes", "勉強") and half questions or small talk ("What did i save?", "restaurants in Kadıköy", "kaydettiğim tatlıcılar", "bu nerede?", "hola", "ありがとう"), and compares each probability with your `COLLECTION_HINT_MIN_PROBABILITY`. Short phrases that ask about saved things without a question mark are questions; short list names are collections. The new Spanish and Japanese pairs of that kind ("cafeterías en Malasaña" / "Cenas fáciles", "保存したラーメン屋" / "行きたいカフェ") are not quoted in the prompt, so they show whether it generalizes. It needs no database. A run costs a fraction of a cent.

Like the response agent check, it is opt-in, never runs in CI (it is skipped whenever `CI` is set, before any client is built; `tests/live/test_collection_routing_live_gate.py` checks this offline) and is skipped without the live switch and the key. The owner runs it locally, never in an agent's worktree. **Run it in the same session as SAV-38's check**, in the main checkout (the one with `.env`) at the SAV-39 head, which already contains SAV-38's head:

```bash
git switch --detach <SAV-39 head SHA>   # switch back to your branch afterwards
docker compose up --detach --wait db
set -a; source .env; set +a      # needs the COLLECTION_HINT_* and DECISION_* settings
LIVE_MODEL_TESTS=1 TEST_DATABASE_ADMIN_URL=postgresql+asyncpg://savely:change-me@localhost:5432/postgres \
  pytest tests/live/test_response_agent_live.py tests/live/test_collection_routing_live.py \
  -v --log-cli-level=INFO
```

Each test id names the language, the expected route and the text (`[ja-question-ありがとう]`), so the passed cases out of 28 are the accuracy. Report it per language, and every question stored as a collection: that is the harmful mistake. With `--log-cli-level=INFO` every case logs a `routing_case` line with its probability, which shows how close each text is to the threshold. A wrong route fails with, for example, `wrong route: language=en expected=question routed=collection probability=0.83 threshold=0.8 prompts=2026-11-25.1`.

Post on SAV-39: the tested SHA (and SAV-38's head it contains), the decision model and endpoint (`DECISION_MODEL`, `OPENROUTER_DECISIONS_URL`), the threshold, the accuracy overall and per language, and every wrong route with its probability. Post SAV-38's results on SAV-38.

### Live place extraction check

`tests/live/test_place_extraction_live.py` checks that the **real text model** leaves a place's name empty when the post doesn't name the venue, instead of writing the area there (SAV-49, decision record 0017, "Update"). It runs the production extraction (`PIPELINE_PROMPTS`, the place schema, `EXTRACTION_TEMPERATURE` and `EXTRACTION_MAX_OUTPUT_TOKENS` from `.env.example`) on synthetic captions: five that place a venue without naming it, in Turkish, English, Spanish, Japanese and Arabic ("Kadıköy'de yediğim en iyi lazanya…"), which must come back with a null name and the area as a hint; and four that name it ("Lucali in Carroll Gardens, Brooklyn…"), which must keep the name. It needs no database and calls no other model. A run costs a fraction of a cent.

Like the other checks it is opt-in, never runs in CI (`tests/live/test_place_extraction_live_gate.py` checks this offline) and is skipped without the live switch and the key. The owner runs it locally, never in an agent's worktree:

```bash
set -a; source .env; set +a      # needs the OPENROUTER_* and TEXT_* model settings
LIVE_MODEL_TESTS=1 pytest tests/live/test_place_extraction_live.py -v --log-cli-level=INFO
```

Each case logs an `unnamed_place_case` or `named_place_case` line with the names and hints the model wrote. Post the tested SHA, the text model (`TEXT_MODEL`), the passed cases out of nine per language, and every failure line on SAV-49.

### Live save-note check

`tests/live/test_save_note_live.py` checks what the **real text model** writes as the save note (SAV-45, decision record [0021](decisions/0021-model-written-save-notes.md)). It runs the production extract step on seven invented posts: a place with a name and an area (English user), a place without an area (Arabic user), a movie (German user), a study tip from speech (Turkish user), a post with no built-in type (Japanese user), a list of cafés (a user who hasn't written yet, so English), and a Turkish post for a Spanish user. Each has the collection hint "Test collection", which the note must not repeat. It needs no database, sends no DM and makes one text-model call per case; a run costs about a cent.

It fails a case when the model wrote no note, the note has a line break or doesn't fit a DM, it repeats the collection hint, or an Arabic or Japanese note is not in that script. A person reads the rest from the `save_note_case` log lines: does each note describe the post in plain words, name only what the post says, never add an area it doesn't give (the Arabic case has none), avoid a category label, and use the user's language whatever the post's?

Like the other live checks, it is opt-in, never runs in CI (it is skipped whenever `CI` is set, before any client is built; `tests/live/test_save_note_live_gate.py` checks this offline) and is skipped without the live switch and the key. The owner runs it locally, never in an agent's worktree, in the main checkout (the one with `.env`) at the reviewed head:

```bash
git switch --detach <SAV-45 head SHA>   # switch back to your branch afterwards
set -a; source .env; set +a             # needs the model and pipeline settings
LIVE_MODEL_TESTS=1 pytest tests/live/test_save_note_live.py -v --log-cli-level=INFO
```

Then check real reels end to end (the ticket asks for at least five, of different kinds): run the stack and the workers at the same head, share real reels to the bot by DM (a place that names its area, a place that doesn't, a movie, a study tip, something else), from an account that has written to the bot in a language other than English, and once with a collection name typed right after a share. Each note should describe the reel, name no area the reel doesn't say, mention no collection except the one typed (after 📁), and be in that language. `enrichment_run`'s `confirm` output shows `language`, `language_choice` and `note_problem` for each.

Post on SAV-45: the tested SHA, `TEXT_MODEL` and its provider, each live case's note (they are invented posts), and for the real reels each note with its kind and language; never a private caption or the user's messages.

## Content types

Every saved post gets an open **category** and **tags**, written by the text model in plain words and in any language ("restaurant", "car review", "ギターレッスン"). Nothing is picked from a list in code, and nothing is tied to a city, a country or a language (decision record 0005, SAV-26).

A **built-in type** exists only where a kind of post gets extra behaviour: more fields, a resolver or more search filters. Each one is a module in `app/types/` that declares a `ContentType`, and [`app/types/registry.py`](../app/types/registry.py) lists them. The rest of the code asks the registry and reads the declaration. It never checks for a type by name, and a test (`tests/types/test_content_type_registry.py`) fails if it does.

| Built-in type | Fields added to the schema | Resolver | Extra search filters |
|---|---|---|---|
| `place` | per venue: `name` (null when the post doesn't name the venue), `area_hint`, `cuisine` | `google_places` (Phase 2) | `area` (the entity's address, or the mention's `area_hint`), `near`, `open_now`, `cuisine`, `price` |
| `movie` (also series) | per title: `title`, `year_hint` | `tmdb` (Phase 2) | `genre`, `year`, `streaming`, `watched` |
| `study` | `subject`, `topic`, `format`, `key_points`, `resources`, `exam` | none | `subject`, `topic`, `format`, `exam` |
| *(no built-in type)* | none: `summary`, `category` and `tags` only | none | none |

A post that fits no built-in type is not an error and is not pushed into the nearest one. The decision model answers "none of these", the post has no type, and it keeps its summary, category and tags:

```python
from app.types.registry import CONTENT_TYPES

place = CONTENT_TYPES.get("place")
place.extraction_schema.model_validate(text_model_output)       # raises on malformed output
[search_filter.name for search_filter in place.search_filters]

CONTENT_TYPES.extraction_schema("place")   # PlaceExtraction
CONTENT_TYPES.extraction_schema(None)      # Extraction: summary, category, tags
```

A declaration has these parts (all defined in [`app/types/base.py`](../app/types/base.py)):

| Part | What it is |
|---|---|
| `name`, `description` | The name stored on a saved item, and the text the decision model sees when it picks a post's type |
| `extraction_schema` | The Pydantic model the text model fills in. It extends `Extraction`, so it always has `summary`, `category` and `tags`. Unknown keys, missing keys, blank text and wrong shapes are rejected. The values themselves are open |
| `resolver` | The name of the resolver in `app/resolvers/` that looks up the type's entities, or `None` |
| `search_filters` | The filters the type adds to search. `category` and `tags` work for every item and are not declared per type |

**Open values and the vocabulary.** A field such as `cuisine` or `subject` is open text. To keep "korean", "Korean food" and "Kore mutfağı" from becoming three values, the field is marked with `Vocabulary("cuisine")`. The normalization step (a later ticket) reads the marks with `vocabulary_fields(...)` and matches each new value against the shared vocabulary. A filter of kind `value` names the same vocabulary field, so a question in one language finds a value saved in another.

| Filter kind | Takes |
|---|---|
| `value` | An open value, normalized to one that exists in the user's own saves |
| `area` | A place name at any level, anywhere: country, region, city, district or neighbourhood |
| `location` | A point and a distance around it |
| `boolean`, `integer` | True or false, or a whole number |
| `text` | Free text that is matched as it is |

### How to add a new type

Add a type only when it needs something that the open category can't give: its own fields, a resolver or its own filters. Example: a `recipe` type.

1. **Create `app/types/recipe.py`.** Copy `study.py` for a type without a resolver, or `movie.py` for one with a resolver.
2. **Write the extraction schema.** Extend `Extraction` (it already has `summary`, `category` and `tags`) and give every field a `description`, because the text model reads it. If a post points at real-world things that a resolver looks up, extend `EntityExtraction` instead and put them in `entities`, with a mention class that extends `EntityMention`.
3. **Keep values open.** Never add an enum or a list of real-world values (diets, cuisines, cities…). Use `NonEmptyText`, and mark a field whose values should be kept consistent: `diet: Annotated[NonEmptyText | None, Vocabulary("diet")]`. Write examples in the description, not rules, and don't assume a language or a country.
4. **Declare the `ContentType`:** the name, a one-line description, the resolver name (or `None`) and the search filters. Give a `value` filter the same vocabulary field as the schema field it searches.
5. **Register it:** add it to `CONTENT_TYPES` in `app/types/registry.py`. This is the only existing file you change.
6. **Test it:** in `tests/types/test_content_type_schemas.py`, add a good example, values nobody listed in several languages, and malformed output. In `tests/types/test_content_type_registry.py`, add the expected resolver, filters and vocabulary fields.
7. **Update the docs:** the table above and `docs/ARCHITECTURE.md` §3.4.

A filter also declares its **source**, where search reads what it is checked against (`FilterSource`):

| Source | Search reads | Used by |
|---|---|---|
| `saved_values` (the default) | The key named after the filter: in the item's `fields` when the type's schema has it as a top-level field (study `subject`), otherwise in the linked entity's `data` or in that entity's own mention in `fields.entities` (place `cuisine`); for `area` the entities' address levels, for `location` their coordinates | most filters |
| `country_availability` | `entity_availability` for the asking user's country, offer kinds `flatrate`, `free` and `ads` only. Only for `value` filters | `streaming` |
| `user_status` | Whether the asking user marked the item's entity as done. Only for `boolean` filters | `watched` |
| `opening_hours` | The entity's opening hours. Only for `boolean` filters. Search rejects it until the place resolver stores hours | `open_now` |

A declaration that can't work fails when the module is imported, with a `ContentTypeDefinitionError`: a repeated filter or type name, a vocabulary field on a filter that is not a `value`, a source that cannot serve the filter's kind, or a resolver on a type whose schema has no `entities` (or the reverse).

## Search

[`app/agent/search/retrieval.py`](../app/agent/search/retrieval.py) searches one user's saves (ARCHITECTURE §3.5 and §3.6, decision record 0014). The response agent's tools (SAV-17) build a `SearchQuery` and call `HybridRetriever.search()`:

```python
result = await retriever.search(session, SearchQuery(
    user_id=user.id, country="US", type="movie",
    filters={"genre": "horror", "streaming": "netflx"},
))
result.hits                # item ids, best first, each with the level that found it
result.level               # L0, L1 or L2
result.normalized          # "netflx" → "Netflix", and how
result.availability_gaps   # (movie, country) rows to fetch or refresh (SAV-15)
```

1. **Check** the query against the content types: an unknown type or filter, or a value of the wrong kind, raises `SearchQueryError`. A streaming filter without the user's country raises `CountryRequiredError`, so the agent asks once.
2. **Normalize** what the user wrote to a value in **their own** saves: an exact hit (their value, or a canonical value or verified alias in the vocabulary) needs no model call; otherwise Gemini Decision 1 picks one of their values or "none of these". An area is compared with full Unicode case folding, with dotted and dotless i alike, and an area saved in several spellings ("Kadıköy" and "kadıköy") is offered once and matched in all of them; collections, categories, tags and other filters keep one exact value. No other user's values are ever read, and search never writes to the vocabulary.
3. **L0:** SQL/PostGIS filters, then pgvector ranking by the query text. The type's filters must all hold on the same place or title of a list post. Without a text, places near a point come nearest first, and everything else newest first.
4. **L1:** if the embedding or the vector search fails, the same filters plus Postgres full-text search on the caption, summary and transcript.
5. **L2:** with fewer than `SEARCH_MIN_RESULTS` results, a district or neighbourhood of a linked place widens to its city for linked places (mentions without an entity keep matching the area as written), tags and the type's other filters are dropped (a keyword match from L1 is kept), and items that are not fully indexed yet are searched by the words of the query. The result lists what was relaxed.

**Where filters read their values.** Each mention of a post (`fields.entities[i]`) is judged on its own. A mention linked to an entity (`item_entity.position = i`) is judged by the entity: an area by its address levels, a cuisine or genre by `entity.data` or the mention itself. A mention with no entity, which is every place in Phase 1 because the resolvers come in Phase 2, is judged by what the post said: `cuisine` by the mention's own value, and `area` by the parts of its `area_hint`. The hint is split on any comma or semicolon of any script (",", "،", "、", "，", "；" …), so "Kadıköy, İstanbul" matches both "Kadıköy" and "İstanbul", and "渋谷、東京" matches "渋谷" and "東京". Hyphens, slashes and full stops stay inside a part ("Saint-Germain-des-Prés"), and the whole hint is never a value of its own. Normalization offers the same parts, from the asking user's own mentions only. Filters that need an entity (`near`, `open_now`, `streaming`, `watched`) never match a mention without one (decision record 0017).

Every step up the ladder is logged as `search_fallback` with its level and reason, never with the query's text. The whole search runs within `SEARCH_TIME_BUDGET_SECONDS`; when it runs out, the result has what was found and `incomplete=True`.

The wording sent to the decision model is `RETRIEVAL_PROMPTS` in [`app/agent/search/prompts.py`](../app/agent/search/prompts.py), version `2026-11-18.1`, approved by the owner. Any change to it bumps the version and is scored on the evaluation set.

A streaming filter matches a title only when it's watchable on that platform in the user's country without paying extra: listed under the offer kind `flatrate`, `free` or `ads` in `entity_availability.providers` (`{"<offer kind>": ["<provider name>", …]}`). `rent` and `buy` offers are stored for replies but never match.

| Variable | Meaning |
|---|---|
| `SEARCH_TIME_BUDGET_SECONDS` | How long one search may take in total, model calls included |
| `SEARCH_MAX_RESULTS` | The most items one search returns |
| `SEARCH_MIN_RESULTS` | Fewer results than this climb to L2. At most `SEARCH_MAX_RESULTS` |
| `FILTER_NORMALIZATION_MIN_PROBABILITY` | The decision model's lowest probability for a value that counts as what the user meant, 0 to 1 |
| `FILTER_NORMALIZATION_MAX_OPTIONS` | The most saved values offered to the decision model for one filter |
| `AVAILABILITY_MAX_AGE_DAYS` | Streaming availability older than this is reported as stale for that country |

They are read through `RetrievalSettings` in [`app/config/retrieval.py`](../app/config/retrieval.py), with `get_retrieval_settings()`, with the same rules as the other settings classes.

### Filter normalization evals

[`scripts/run_normalization_evals.py`](../scripts/run_normalization_evals.py) measures how often normalization picks the value the user meant (SAV-30). [`evals/normalization_cases.jsonl`](../evals/normalization_cases.jsonl) holds about 100 synthetic cases, one per line: the filter slot, one user's saved values for it (near-misses included on purpose), what the user wrote, and the value they meant, or `null` when the right answer is "none of these". Each case also has a kind (`exact`, `typo`, `synonym`, `translation`, `granularity`, `no_match`, `large_list`) and the wording's language. A case may list `verified_aliases` (alias → saved value) that the shared vocabulary already holds.

The runner creates a throwaway database `savely_eval_<random>` on the Postgres server of `DATABASE_URL`, migrates it, and drops it at the end; it never touches the tables of the database you develop against. Each case gets its own user, and its rows are rolled back before the next case. Normalization runs with the configured `FILTER_NORMALIZATION_MIN_PROBABILITY`, `FILTER_NORMALIZATION_MAX_OPTIONS` and prompt version, unchanged. The markdown report goes to standard output, ready to paste into a ticket:

- correct, **wrong pick** (a different value was used), **missed** (a value was expected and the wording was kept) and **false match** (none was expected and a value was used), overall, per kind and per language;
- **shortlist recall**: how often the expected value was among the options shown to the decision model;
- how each case was resolved (`saved_value`, `vocabulary`, `decision`, `unchanged`) and how often the model was called;
- a **threshold sweep** at 0.5–0.9, computed from the probabilities the model returned, so it needs no extra calls;
- latency per case, and the cost the provider reported;
- every case that was not correct.

Run it from the repository root with `db` running and the settings in `.env` or the environment:

```bash
docker compose up --detach --wait db

# Offline: fake models, no key, no cost. The decision model never answers, so this
# checks the setup and shows what exact hits alone get right.
python -m scripts.run_normalization_evals

# Real models through OpenRouter: reads OPENROUTER_API_KEY and the model settings.
python -m scripts.run_normalization_evals --live > normalization-report.md
```

A live run makes at most one decision call and one embedding call per case, plus a few calls to embed the vocabulary values first: well under $1 for the whole set. It needs the owner's approval like every live call. `--cases <file>` runs another case file, and `--database-url <url>` points at another Postgres server (any database on it; only `CREATE DATABASE` and `DROP DATABASE` run there).

## Response agent

The response agent answers a user's DM about their saves ([`ARCHITECTURE.md`](ARCHITECTURE.md) §3.5, decision record [0015](decisions/0015-response-agent.md)). It never queries the database: the text model (DeepSeek V4.1 Flash) calls the tools in [`app/agent/tools.py`](../app/agent/tools.py), and the tools search and write.

In production the chat worker builds and runs it (see [Chat worker](#chat-worker)); the core of one turn is:

```python
toolbox = build_toolbox(sessions, redis, classifier=models.classifier, embedder=models.embedder,
                        settings=settings, pipeline_settings=pipeline_settings,
                        chat_settings=chat_settings)  # app/agent/worker.py
agent = ResponseAgent(generator=models.text_generator, classifier=models.classifier,
                      toolbox=toolbox, prompts=AGENT_PROMPTS, settings=get_agent_settings())
answer = await agent.answer(AgentTurn(user_id=sender_id, country=user.country,
                                      text="only the cheap ones", history=history,
                                      working_set=last_ids, working_set_shown=5,
                                      working_set_searches=last_searches,
                                      home_area=user.home_area, message_number=number))
await send_answer(AnswerSender(messenger), toolbox, sender_id, igsid, answer,
                  last_user_message_at, last_message_number)
```

| Tool | What it does |
|---|---|
| `search_items` | Hybrid search: collection, type, category, tags, the type's filters, text, platform, date |
| `near` | Search around a point, for the types that have a location filter (places) |
| `get_item` | One item's details: open values with their paths, entities, links, streaming in the user's country |
| `update_item` | Correct one open value of one item. Only that item changes; no synonym is created |
| `set_status` | Mark the place or title behind an item as done (visited, watched, read) or wanted; an item without one (e.g. a study post) keeps the status on itself (`saved_item.user_status`) |
| `set_profile` | Keeps where the user lives (`user.home_area`) and their country (`user.country`), when they tell it |
| `request_data_deletion` | "Delete my data" in any words or language: the bot asks a confirmation question the model writes in the user's language and the code checks |
| `confirm_data_deletion` | Deletes everything of the sender, only on an explicit confirmation of a delivered question, in time |

- **Ownership comes from the DM.** `Toolbox.for_user` binds the tools to the sender's `user_id` and country. No tool takes a user id, and another user's item is answered like a missing one.
- **Tool steps and the answer step.** A call that offers the tools sends no answer format (`tool_choice="auto"`): with both, the configured model skipped the tools and answered at once (SAV-38). When the model stops calling tools, a reply that is already a valid answer object is used; otherwise one more call, the answer step, sends the answer format with tool calls forbidden (`tool_choice="none"`). The last call is always an answer step.
- **Long answers.** An answer lists at most `AGENT_MAX_RESULTS_PER_ANSWER` items: the answer format has `maxItems`, the prompt says so, and the code shows only that many whatever the model lists. The rest are kept in order for "show more" (`AgentAnswer.more_item_ids`): the items the answer listed beyond the cap, then the unlisted results of the searches the answer presents. Each item the answer lists, beyond the cap too, belongs to the latest search that returned it, so after "everything", then "restaurants", only the restaurant results are kept; an answer drawn from two searches keeps both, even when one of them appears only beyond the cap. When the answer continues the last results without a new search ("show more"), the last results not shown yet are kept. An answer cut off at `AGENT_MAX_OUTPUT_TOKENS` is no JSON (`SchemaOutputError`); it is asked for again, shorter (`agent_answer_cut_off` in the log, with the finish reason and token counts, which also count in the turn's totals). The first such retry of a turn gets one call beyond `AGENT_MAX_STEPS`, so a cut-off at the last step still recovers; a prose reply cut off in a tool step is dropped rather than kept as the draft (SAV-38 live check, 25 Nov 2026).
- **Hidden reasoning** counts in `AGENT_MAX_OUTPUT_TOKENS`. Every step sends `AGENT_REASONING_MAX_TOKENS` as OpenRouter's `reasoning.max_tokens`, so some of the limit is left for the reply. A reply that still reached the limit with no text and no tool call (`OutputTruncatedError`), in a tool step or the answer step, is asked for again in the same step (`agent_reply_cut_off` in the log, with the finish reason and the completion and reasoning tokens); it shares the one extra call above. A malformed reply (`ModelResponseError`) is not asked again (SAV-55, record 0020). `agent_answered` and `agent_step_limit_reached` give the turn's model calls, cut-offs, tokens, cost and the reason codes of refused answers (`agent_answer_rejected`); none of them holds the user's or the model's text.
- **The answer is checked** before it is sent: it may only list items the tools returned or the user's last results, it must carry a notice when a search fell back (`backup_mode`, `broader_results`, `may_be_incomplete`), its `outcome` must match its items (`results` lists at least one, `no_results` lists none, `other` is anything else), and it must fit in one DM. The model reports `outcome` itself, so the check works in any language without reading the reply. A malformed answer is asked for again in the answer step; any other wrong answer goes back to a tool step, so the model can search first. All within `AGENT_MAX_STEPS`, plus the one retry of a cut-off answer.
- **Any language.** The model replies in the language of the user's message and names it. Every word the user reads is the model's: the reply, the notice and the deletion question. There is no fixed chat wording and no translation call; the result lines have no words (record 0020). The one fixed line is the chat worker's English error message (`EMERGENCY_ERROR_TEXT`), sent when the model itself failed.
- **Sending** (`app/agent/replies/answers.py`): an intro, then one reply per result that quotes the saved reel, at most `AGENT_MAX_RESULTS_PER_ANSWER`. A refused quote falls back to the post link (a preview card), then to the name with its Maps or TMDB link (decision record 0004). Meta answers an accepted reply the same way whether or not Instagram shows the quoted reel, so only a refused reply falls back (record 0015, Q7).
- **"Delete my data" takes two steps, enforced in code; the model can never delete on its own word.** `request_data_deletion` makes the answer the deletion question, with one button (a quick reply with the fixed payload `DELETION_CONFIRM_PAYLOAD`). The model writes it in the user's language as the answer's `deletion` object: what is deleted (saves, stored media, the conversation, the profile), a warning that it can't be undone, how to confirm with `{button}` and `{minutes}`, the button's label, and the "done" message (`app/agent/replies/deletion.py`). The code refuses empty parts, stray placeholders, any digit and labels over 20 characters, builds the question with the real time limit and the warning after "⚠️", and asks the decision model whether it clearly says the deletion can't be undone and how many minutes are left (`DELETION_WORDING_MIN_PROBABILITY`, above 0; a check the decision model leaves unanswered always refuses the question). A question that fails is written again within the step limit, never sent otherwise; the decision model's probabilities are logged (`agent_deletion_wording_checked`), the text never. The "done" message is kept with the request from then on. The request is planned right before sending, with its deadline `DATA_DELETION_CONFIRM_SECONDS` later (`app/agent/send.py`), and stored in Redis (`app/agent/deletion_requests.py`) only after the whole answer was sent; the chat worker stores it with the answer's exchange, trying again after a failure (see [Chat worker](#chat-worker)). The request waits for the user's next message after the question was sent, by its number from ingestion (see [Chat worker](#chat-worker)); only that message's turn takes it out, so "no", a share or any other message in between cancels it, whatever order the jobs run in. The Instagram adapter keeps a tapped button's payload as `ChatMessage.quick_reply_payload`; the chat worker (`app/agent/chat.py`) sets `AgentTurn.deletion_confirmed` only when `confirms_deletion(payload)` holds. `confirm_data_deletion` erases only with that confirmation and before the deadline, checked right before erasing and again by the eraser once it holds the user's row lock, which it may have to wait for; a typed "yes" shows the question and its button again and deletes nothing. It then runs `UserDataEraser` (`app/db/deletion.py`): ingestion's Redis state and jobs, the pending request, short-term memory and the stored media first, then the Postgres rows (the profile and `conversation_msg` go with the `user` row). A failure outside Postgres leaves Postgres unchanged, and a repeat succeeds. A successful erasure ends the turn at once with the prepared "done" message, sent to `AgentAnswer.deleted_recipients` (read before the deletion); no model or tool runs after it. The log lines `data_deletion_requested`, `data_deletion_confirmation_delivered` and `user_data_deleted` hold only the event and the number of items, and the agent's own lines (`agent_tool_called`, `agent_answered`) hold no user id; `tests/agent/test_data_deletion.py` checks that no id or message text is logged during a deletion.
- **Corrections** (`app/pipeline/vocabulary/corrections.py`) go through the vocabulary's normal steps, keep the user's wording marked as set by hand, and count against the alias that produced the wrong value (`correction_count`, and `corrected_alias_ids` on the corrected path's normalize-step provenance). A corrected candidate alias is never verified. A verified alias that `VOCAB_ALIAS_REVIEW_MIN_USERS` different users corrected is logged as `vocabulary_alias_flagged_for_review`; one user's repeated corrections count once (record 0015, Q4).

The wording sent to the text model, and the decision model's questions about the deletion question, are `AGENT_PROMPTS` in [`app/agent/prompts.py`](../app/agent/prompts.py), version `2026-12-01.1` (SAV-55: the deletion question, the cut-off note, no wording translation; record 0020). Before it, the owner approved `2026-11-20.3` for now (record 0015, Q3), SAV-18 added the profile, the follow-up rules and the working set's searches (record 0016), and SAV-38 added "search before you answer", `outcome`, the answer step, the item cap and the cut-off retry (record 0015, SAV-38 update). The unit tests use a fake model, so they check the loop and the tools, not the model's behaviour; the [live response agent check](#live-response-agent-check) asks the real model, and the wording is scored on the evaluation set when SAV-19/20 exist.

| Variable | Meaning |
|---|---|
| `AGENT_MAX_STEPS` | The most model calls one answer may take, tool rounds included; at least 2. One more is allowed once, to ask again for an answer that was cut off |
| `AGENT_MAX_RESULTS_PER_ANSWER` | The most saved items one answer lists and sends back (also the answer format's `maxItems`); the rest are kept for "show more" |
| `AGENT_MAX_OUTPUT_TOKENS` | The longest reply the text model may write per call, its hidden reasoning included |
| `AGENT_REASONING_MAX_TOKENS` | The most of that the text model may spend on hidden reasoning per call (OpenRouter's `reasoning.max_tokens`); below `AGENT_MAX_OUTPUT_TOKENS`; 0 sends no budget |
| `VOCAB_ALIAS_REVIEW_MIN_USERS` | Different users whose corrections flag a verified vocabulary alias for review; at least 2 |
| `DATA_DELETION_CONFIRM_SECONDS` | How long a delivered "delete my data" question may be confirmed, counted from when sending it began |
| `DELETION_WORDING_MIN_PROBABILITY` | How sure the decision model must be, above 0 and at most 1, that the model's deletion question says it can't be undone and gives the time limit in minutes; otherwise it is written again and never sent |

They are read through `AgentSettings` in [`app/config/agent.py`](../app/config/agent.py), with `get_agent_settings()`, with the same rules as the other settings classes.

## Chat worker

The chat worker answers the texts users write to the bot (decision records [0015](decisions/0015-response-agent.md) Q5 and [0016](decisions/0016-short-term-memory-and-chat-worker.md)). It runs `answer_chat_message` jobs from the chat queue (`arq:queue:chat`), separate from indexing:

```bash
python -m app.agent.worker
```

Under Compose, the `chat_worker` service runs the same command. Like the indexing worker it reads `.env` whole, and it shares the media volume, because "delete my data" from a DM also erases stored media. It reads `Settings`, `ModelSettings`, `PipelineSettings`, `RetrievalSettings`, `AgentSettings`, `MessengerSettings`, `ChatSettings`, `AuthSettings`, `AuthProviderSettings` and `SignupCleanupSettings`.

It also runs the signup gate's `send_signup_reply` jobs, from the same queue (see [Signup gate](#signup-gate)), and the [signup cleanup](#signup-cleanup) as a cron.

For each text ([`app/agent/chat.py`](../app/agent/chat.py)):

1. Read the message and its receipt from ingestion's state; none means the user was deleted, and the job stops.
2. Load the sender's profile (their IGSID, country, home area and language), then settle the route of a text sent right after a share ([`app/ingestion/text_routing.py`](../app/ingestion/text_routing.py), decision record [0018](decisions/0018-model-decides-collection-hints.md)); see [Collection names after a share](#collection-names-after-a-share). A collection name is not answered.
3. For chat, load the sender's short-term memory (the last messages and the working set).
4. Run the response agent for that user only, with the user taken from the DM's sender. `deletion_confirmed` is set only when the message is a tap on the "Yes, delete" button, and the message's number must be the one the delivered question waits for: the sender's next message after it was sent. A "no", a share or any other message in between uses the question up, also when the tap's job runs first.
5. Send the answer within Instagram's 24-hour window, counted from when the user sent the text.
6. Store the exchange and the new working set in Redis, the messages in `conversation_msg`, and the language the user wrote in as `user.language` (the save confirmations use it).

**One answer at a time per sender.** Steps 5 and 6 run while the job holds the sender's Postgres advisory lock (`ConversationStore.one_answer_at_a_time`), on a connection of its own that also runs the send and store transactions. The sender's next answer, or the bot's error message, waits until this one was sent and stored, so the working set is always the list the user saw last. The agent runs still overlap, and other users, ingestion and "delete my data" never wait for this lock.

**Retention.** `conversation_msg` keeps every exchange until "delete my data" (Phase 1, record 0016); the Redis session expires after `SESSION_TTL_SECONDS`.

**Answers never outlive "delete my data".** Steps 5 and 6 run while the job holds the user's row with `FOR KEY SHARE` ([`ConversationStore.hold`](../app/memory/conversation.py)), which the erasure's `FOR UPDATE` waits for, and only if the user still exists. An answer whose user was deleted first is neither sent nor stored; an erasure that starts while an answer is being sent or stored waits, then erases what was stored. Ingestion and other answers of the same user don't wait for this hold. Only the "done" message after a deletion is sent without it.

**Short-term memory** ([`app/memory/session.py`](../app/memory/session.py)) keeps three keys per user, `savely:memory:<user id>:history|working_set|replies`, for `SESSION_TTL_SECONDS` after the last exchange. The history is the last `SESSION_HISTORY_MESSAGES` messages. The working set is the last answer's results in their numbered order, how many were shown, and the searches (tool and arguments) they came from: the model sees them by number for "the second one", knows which were not shown for "show more", and repeats the search with one more filter for "only the cheap ones". An answer that lists no items keeps the last working set. `replies` records per message how far its answer got: `sending` (it may have arrived, so it is never sent again), kept with the exchange the answer adds once sent; `delivered` (sent, and whether all of it was), and `stored`.

**The profile** is the `user` row: `set_profile` keeps `home_area` and `country` when the user tells them ("I live in Beşiktaş"), and the model asks once when a question needs one it doesn't know. The home area is shown to the model on every turn.

**Retries.** Preparing an answer has `CHAT_RUN_DEADLINE_SECONDS`. A failure there that may pass (a model outage, the deadline, Redis or Postgres) runs the job again after `CHAT_RETRY_DELAY_SECONDS` × the try's number, up to `CHAT_MAX_TRIES`; the last try sends the bot's error message instead. That message is the one fixed line of the chat, in English for every user, because the model may be what failed (`EMERGENCY_ERROR_TEXT`, record 0020). A failure that would repeat (a rejected request, the step limit) sends the error message at once. A send that fails is logged (`chat_answer_send_failed`) and not tried again. A "Yes, delete" tap whose turn fails deletes nothing, because the request was used up: the user asks again.

**Storing after sending.** Right before sending, the `sending` mark keeps the exchange the answer adds: the messages, the working set, the language, and a deletion question's request, already planned with the message it waits for and its deadline (counted from before sending, so storing it late never gives more time or lets a later message confirm). Once the answer was sent, storing it is tried up to `CHAT_MAX_TRIES` times, `CHAT_RETRY_DELAY_SECONDS` × the attempt apart (`chat_exchange_store_failed`):

1. Postgres: the `conversation_msg` rows, with ids made from the message's receipt, and `user.language` when they are new. The rows are written only after sending, so they also prove the answer was sent.
2. Redis: the reply moves from `sending` to `delivered`, in one step that changes nothing if the reply was erased.
3. Redis, holding the user: the deletion request becomes confirmable, and the history and working set are stored in the script that marks the reply `stored`.

**A late store never undoes newer state.** Each answer gets a delivery order when its sending starts. When an older answer is stored after newer ones, its messages are merged into the history by time (keeping the last `SESSION_HISTORY_MESSAGES`, with no duplicates), and its working set is kept only if no answer sent later set one. Its deletion request is stored only if no newer request is there and it wasn't already used up: taking a request leaves a used-up mark until its deadline. So a late retry can't make an old question confirmable again, replace a newer question, or change the list "the second one" refers to.

Every step can be repeated without doubling anything. If a store stays down, the job runs again later and only stores, without running the agent or sending: it finds a `delivered` mark, or a `sending` mark next to the exchange's rows in Postgres. A `sending` mark without rows means it can't tell whether the answer arrived, so it stores nothing; that happens only when both stores failed after sending. The last try gives up (`chat_exchange_not_stored`).

**"Delete my data"** goes through the one `UserDataEraser` that `build_toolbox` builds with every store outside Postgres: ingestion's Redis state and jobs, the pending deletion request, short-term memory, signup's keys and the media store. The profile fields, `conversation_msg` rows and the `web_identity` are deleted with the `user` row, and so are the pairing requests the user's accounts claimed or their email opened.

| Variable | Meaning |
|---|---|
| `SESSION_TTL_SECONDS` | How long short-term memory lives after the last exchange (about 24 hours) |
| `SESSION_HISTORY_MESSAGES` | How many of the last messages the response agent reads (about 20) |
| `CHAT_CONCURRENCY` | Messages one chat worker answers at once |
| `CHAT_MAX_TRIES` | Runs of one message's job before the error message is sent; also the attempts to store a sent answer in one run |
| `CHAT_RETRY_DELAY_SECONDS` | The wait before a failed job runs again, times the try's number; also between attempts to store |
| `CHAT_RUN_DEADLINE_SECONDS` | How long one try may take to prepare an answer; sending is not cut off |
| `CHAT_JOB_TIMEOUT_SECONDS` | arq's own limit on one try; longer than the run deadline, only a backstop |
| `COLLECTION_HINT_DECISION_TIMEOUT_SECONDS` | How long that decision may take, the decision model's retries included, before the text is answered as chat. At most half of `CHAT_RUN_DEADLINE_SECONDS`; `10` in `.env.example`. **New in SAV-39: add it to your `.env`** |
| `COLLECTION_HINT_MIN_PROBABILITY` | How sure the decision model must be, above 0 and at most 1, that a text right after a share names its collection; below it the text is answered. `0.8` in `.env.example`, the owner's choice from the first [live routing check](#live-routing-check) (25 Nov 2026). **New in SAV-39: add it to your `.env`, or the chat worker won't start** |

They are read through `ChatSettings` in [`app/config/chat.py`](../app/config/chat.py), with `get_chat_settings()`. The log lines (`text_route_decided`, `text_route_decision_failed`, `text_route_decision_timed_out`, `collection_confirmation_failed`, `chat_answer_retry`, `chat_answer_failed`, `chat_answer_send_failed`, `chat_exchange_store_failed`, `chat_exchange_not_stored`, `user_profile_updated`) hold error class names and field names only, never a message, a place or an id. `chat_answer_failed` and `chat_answer_retry` also say why (`failure_details` in `app/agent/chat.py`): a model error's operation, status, provider label and its own message (which never carries request or response content), and for the step limit its steps, cut-offs and the reason codes of the refused answers.

### Collection names after a share

A user may name a collection right after sharing a post ("Food", "for my Movies collection", "Filmler", "勉強"), or ask a question ("What did i save?"). The webhook can't tell them apart without a model, and calls none: it binds the text to the share sent before it, within `COLLECTION_HINT_WINDOW_SECONDS`, and queues it like any text. The chat worker then decides once, before the response agent runs (decision record [0018](decisions/0018-model-decides-collection-hints.md)):

| Situation | Route | Model call |
|---|---|---|
| No share within the window before the text, or its item already has a collection | Chat: answered | None |
| The decision model's yes is at or above `COLLECTION_HINT_MIN_PROBABILITY` | Collection: stored as the item's `collection`, exactly as written; not answered | One yes/no question (`ROUTING_PROMPTS` in [`app/ingestion/prompts.py`](../app/ingestion/prompts.py)) |
| Below the threshold, unanswered, the call failed, or it took longer than `COLLECTION_HINT_DECISION_TIMEOUT_SECONDS` | Chat: answered, in the same try | One, or a failed or stopped one |

- **Once:** the decision is written to the text's receipt under the user's row lock, together with the collection. A retried job, an overlapping one or a repeated webhook follows the receipt and never asks again; for a hint it sets the collection again first, in case the write that decided it rolled back.
- **Time to answer:** the decision gets at most `COLLECTION_HINT_DECISION_TIMEOUT_SECONDS`, the provider's retries included, and at most half of `CHAT_RUN_DEADLINE_SECONDS`. A stalled decision model makes the text chat, kept in the receipt, and the response agent answers it in the rest of the run.
- **Confirmation:** the indexer reads the item's collection and marks its save confirmation `started` in `enrichment_run` under the same lock, then sends. A collection set before that is in the save note ("Saved: Kronotrop, a café in Bebek · 📁 Food"). One set after it gets one short message from the chat worker ("Saved to Food", "Food koleksiyonuna kaydedildi"), in the user's language (English while unknown), sent once: a later try finds the reply mark and sends nothing.
- **Failed indexing:** an item whose indexing failed for good gets no save confirmation. If it failed before the label, the chat worker sends "Saved to Food". If the label came first, whatever marks the item `failed` (the indexer's last try, an item whose tries are spent, or the stuck-item sweeper) marks the confirm step `started` in the same transaction and sends it after the commit (`collection_acknowledged_after_failure`), holding the user's row `FOR KEY SHARE` like an answer does: a user deleted after the claim gets nothing (`collection_acknowledgment_dropped`), "delete my data" waits for a send in progress, and the webhook doesn't. The item's confirm-step row is locked during the send, so an overlapping send of the same claim sends nothing. Both decide under the user's row lock from the same mark, so the user gets it once. A retried failure isn't final: if indexing recovers, the save confirmation names the collection.
- **Logs:** `text_route_decided` has the route, the reason (`above_threshold`, `below_threshold`, `unanswered`, `decision_failed`, `item_labelled`), the probability and the prompts version, never the text.

## Project layout

```
app/
  main.py             # FastAPI app factory and GET /health
  config/             # settings from environment variables, one module per group:
                      # base (the API's Settings), models, messenger, pipeline, retrieval, agent, chat,
                      # auth, auth_provider, signup_cleanup
  logging_config.py   # JSON logging setup, and timing records (`timed`, `log_context`)
  adapters/
    base.py           # CaptureEvent, ChatMessage and SenderMessage: what every adapter outputs
    instagram.py      # signature check, webhook parsing → CaptureEvent / ChatMessage / SenderMessage
    instagram_profiles.py # a sender's username, from Meta's User Profile API (for signup)
  api/
    webhooks.py       # GET and POST /webhooks/instagram
  auth/               # the auth provider (Stytch): email codes and sessions, behind one interface
    base.py           # AuthProvider and its errors
    stytch.py         # Stytch's REST API over httpx
    fakes.py          # an in-memory provider for tests
  web/                # the signup website (see "Signup website")
    signup.py         # the pages under /signup: cookies, CSRF, headers
    forms.py          # urlencoded forms and the CSRF check
    templates/        # Jinja2 templates
  signup/             # signup and pairing (see "Signup gate")
    gate.py           # every message's first stop: LINK codes, confirmation taps, invitations
    codes.py          # pairing codes: generated, read from `LINK <code>`, stored as digests
    repository.py     # linked senders; claim, confirm and cancel a pairing request on Instagram
    web_repository.py # open, confirm and cancel a pairing request on the website
    linking.py        # the link transaction, once both sides confirmed
    website.py        # what the website's pages do: sign-in, codes, confirmation
    masking.py        # masks the email for the Instagram confirmation
    state.py          # Redis keys: reminder limit, wrong-code count, queued replies, codes per email
    replies.py        # fixed English replies and the confirmation buttons' payloads
    delivery.py       # the send_signup_reply job's work
    erasure.py        # erases signup's Redis keys for "delete my data"
    cleanup.py        # the signup cleanup: old pairing requests, Stytch users to delete
  ingestion/
    service.py        # stores captures, routes texts, queues jobs
    repository.py     # users on first contact, saved items, collection hints
    jobs.py           # job names, ids and queues (one arq queue per job name)
    session_state.py  # per-user state in Redis: payloads, text receipts, recent shares
    erasure.py        # erases a user's Redis state and jobs for "delete my data"
  pipeline/           # indexing: the arq worker, indexer and prompts at the top (see "Indexing pipeline")
    steps/            # fetch, classify, transcribe, extract, embed, confirm
    media/            # ffprobe/ffmpeg tools and the media store
    vocabulary/       # open values, normalization and the shared vocabulary
    recovery/         # per-item run state and the stuck-item sweeper
  types/              # content-type registry: one module per built-in type
  models/             # model interfaces, errors, factory, fakes and timing wrappers (see "Models")
    openrouter/       # the shared HTTP transport, routing checks, JSON helpers
    clients/          # one client per model role
  agent/
    agent.py          # the response agent's tool-calling loop and answer checks
    tools.py          # search_items, near, get_item, update_item, set_status, set_profile, deletion tools
    chat.py           # answers one chat message: memory in, agent, send, memory out
    worker.py         # the chat worker (arq): answers, signup replies, the eraser of every store
    send.py           # sends an answer; a delivered deletion question becomes confirmable
    prompts.py        # versioned wording for the text model
    deletion_requests.py # pending "delete my data" requests, with their deadline
    search/
      retrieval.py    # hybrid search: normalize, filter, rank, fallback L1–L2, time budget
      query.py        # SearchQuery, checked against the content types
      conditions.py   # SQL/PostGIS/pgvector conditions and rankings
      saved_values.py # a user's own values for a filter, ranked by meaning among them
      normalization.py # "netflx" → Netflix: exact hit, then the decision model
      fallback.py     # fallback levels, reasons and their log line
      prompts.py      # versioned wording for the decision model
    replies/
      messenger.py    # Instagram Send API client: DMs, quick replies, replies to saved reels
      templates.py    # fixed save-flow wording in the user's language
      deletion.py     # the model's "delete my data" question: structural checks, button payload
      answers.py      # an answer: the intro, then one wordless reply per result, with fallbacks
  memory/
    session.py        # short-term memory in Redis: history, working set, reply marks
    conversation.py   # the sender's profile and `conversation_msg` in Postgres
  db/
    models.py         # SQLAlchemy models
    session.py        # the API's engine and session factory
    types.py          # column types for pgvector and PostGIS
    deletion.py       # "delete my data" for one user
    migrations/       # Alembic environment and revisions
alembic.ini           # Alembic configuration
scripts/spikes/       # reproducible experiments behind decision records (see its README)
scripts/ci/           # helpers the CI workflows run: the mutation report, a pull request's head
scripts/timing_summary.py # summarizes the workers' timing records (see "Timing")
tests/                # pytest suite, in folders that mirror app/
docker/postgres/      # Postgres 16 image with PostGIS and pgvector
docker-compose.yml    # local stack: db, redis, api, worker, chat_worker
Dockerfile            # the image of the API and the workers
Makefile              # install, fmt, lint, typecheck, test, coverage, mutation, check, run, migrate, up, down
.github/
  workflows/          # CI checks, PR title check and mutation testing (see "Continuous integration")
  actions/            # shared steps: set up the project, start the test services, report mutants, test a pull request's head
README.md             # product front page for visitors
assets/               # the logo
docs/
  ARCHITECTURE.md     # the design (source of truth)
  development.md      # this guide
  decisions/          # decision records
```

The full target layout is in [`docs/ARCHITECTURE.md` §6](ARCHITECTURE.md#6-repository-layout). Folders are added when a ticket needs them.
