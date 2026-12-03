# Spikes

Small, reproducible experiments that back a decision record. They are not part of the deployed app.

## `model_choices`: speech-to-text and embedding comparison (SAV-7)

This spike repeats round 2 of SAV-7: the same audio clips go to four speech-to-text models, and the same sentences go to two embedding models, all through OpenRouter. The results and the models Muhammed chose are in [`docs/decisions/0008-model-choices.md`](../../docs/decisions/0008-model-choices.md).

### Safe by default

```bash
python -m scripts.spikes.model_choices --media-dir /path/outside/the/repo/fleurs
```

Run it from the repository root, in the project's virtualenv. Without `--live`, **nothing is sent and no key is needed**. The command checks every clip against the recorded hashes, then logs the plan: how many requests a live run would send and the most they could cost.

### A live run costs money and needs Muhammed's approval

SAV-22 §8: no live API calls and no spending without the owner's approval on the issue. With that approval:

```bash
export OPENROUTER_API_KEY=...   # in your shell only; never in a file in this repo

python -m scripts.spikes.model_choices \
  --media-dir /path/outside/the/repo/fleurs \
  --output-dir /path/outside/the/repo/results \
  --live \
  --spent-so-far <total charged so far>
```

| Option | Meaning |
|---|---|
| `--media-dir` | Folder with the FLEURS `manifest.json` and the WAV clips (see below) |
| `--unreferenced-dir` | Optional folder of extra PCM WAV clips without reference transcripts, such as audio taken from private reels |
| `--output-dir` | Where `report.json` is written. Needed with `--live`. Use a new folder: a folder that already holds a `report.json` is refused, so an earlier report is never overwritten |
| `--live` | Send real, paid requests |
| `--spent-so-far` | US dollars already charged for SAV-7 in earlier runs. Needed with `--live`. It was `0.08541` after rounds 1 and 2; later rounds add to it, so use the latest total in record 0008 |
| `--spend-cap` | Cumulative limit. Defaults to the owner's $2.00; it can be lowered but not raised |

What keeps a live run inside the rules:

- **The spending cap is cumulative.** Earlier spending plus this run's whole plan must fit under the cap before the first request. Each request is checked again before it is sent, and its estimate is set aside at that moment. Only a usable charge in the response replaces the estimate, so a request that fails, is cancelled, or reports no charge still counts at its estimate. Estimates are twice the catalog price. If a response charges more than expected and the total reaches the cap, the run stops before the next request and still writes what it measured.
- **The key** is read from the `OPENROUTER_API_KEY` environment variable only. The spike never reads `.env`, and never logs or writes the key.
- **Amounts must be real numbers.** `nan`, `inf` and negative values for `--spent-so-far` and `--spend-cap` are refused before anything is sent. A response whose charge is missing, not finite or negative is also counted at its estimate.
- **The report is secured before the first request.** The output folder is created and `report.json` is claimed up front; if that fails, nothing is sent. If the run breaks or is cancelled part-way, the report is still written with what was spent (`run_finished` is then `false`), and the spending is logged as well. `unconfirmed_this_run_usd` then includes the estimate of the request that was cut off: it may have been charged, so add it to `--spent-so-far` for the next run.
- **Media and results stay outside the repository.** A `--media-dir`, `--unreferenced-dir` or `--output-dir` inside the repository is refused.
- **Private clips stay private.** Clips from `--unreferenced-dir` are labelled by position (`unreferenced-1`), and their transcripts are never written. Only success, latency, cost and metadata are kept for them.
- **Failures stay visible.** No request is retried. An error response or an empty transcript is a failed request and scores as the whole reference deleted.

### What it measures

**Speech-to-text.** Every clip goes to `x-ai/grok-stt-2.0`, `microsoft/mai-transcribe-2`, `openai/gpt-transcribe` and `meta/muse-voice-transcribe-1.0` (`POST /api/v1/audio/transcriptions`). `report.json` holds:

- a model × language table: word error rate (character error rate for Japanese), successes, median and slowest latency, returned charge, and charged dollars per audio minute;
- per model: failed requests, empty transcripts, and how many responses carried a detected language, word timestamps and segment timestamps;
- every request.

**Scoring** is the same for every model (`scoring.py`): Unicode NFKC; case folding, with Turkish dotted and dotless I handled the Turkish way; punctuation, symbols and separators become spaces; spaces are collapsed. Accents, combining marks and digits are kept. Numbers are not spelled out and nothing is transliterated. The rate is all edit errors over all reference words (or characters) of a language's clips.

**Embeddings.** The reference sentences are embedded by `openai/text-embedding-3-large` and `qwen/qwen3-embedding-8b`, once with `dimensions=1024` and once at full size (`POST /api/v1/embeddings`). The returned vectors must have the expected size and be finite and non-zero. Then, for each sentence, the spike checks whether its translation ranks first in each other language, and whether its translations fill the top places among all sentences in the other languages.

**Not repeated by this spike:** the round 1 access checks (Gemini Decision 1, DeepSeek V4.1 Flash, the Gemini 2.5 Flash escalation), the automated judging of private-reel transcripts, and round 3 (the escalation and text-model comparison). The Reviewer ran those by hand; record 0008 has the results.

### The test clips

The clips are from Google's **FLEURS** test set: the same three sentences (ids 1914, 1771 and 1669) in English, Turkish, Arabic, Spanish, Hindi and Japanese.

> FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech. Conneau et al. (2022), Google. Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Source: <https://huggingface.co/datasets/google/fleurs>, revision `70bb2e84b976b7e960aa89f1c648e09c59f894dd`, test split.

The audio and the sentences are not in this repository. [`model_choices/fleurs_provenance.json`](model_choices/fleurs_provenance.json) records, for each of the 18 clips, the language, the sentence id, the dataset's file name, the clip length, and the SHA-256 of the converted audio and of the reference sentence. The spike refuses to run if a clip or a sentence doesn't match.

To rebuild the media folder:

1. For each language (`en_us`, `tr_tr`, `ar_eg`, `es_419`, `hi_in`, `ja_jp`), take `data/<language>/test.tsv` at the revision above. Find the rows with ids 1914, 1771 and 1669 whose file name matches `original_file` in the provenance file. The third column is the reference sentence.
2. Take those audio files from the same revision's test audio. Convert each to mono 16 kHz PCM16 WAV without trimming, and name it `<language>-<id>.wav`. The recorded clips were converted with macOS `afconvert`; the hash check tells you whether your conversion matches.
3. Write `manifest.json` next to the clips:

   ```json
   {
     "dataset": "google/fleurs",
     "revision": "70bb2e84b976b7e960aa89f1c648e09c59f894dd",
     "split": "test",
     "samples": [
       {"language": "en_us", "id": 1914, "reference_raw": "<the sentence>", "audio_file": "en_us-1914.wav"}
     ]
   }
   ```

Extra keys in the manifest are ignored. Only the file name of `audio_file` is used, and it is looked up in `--media-dir`.

### Tests

`tests/spikes/` covers the scoring, the spending cap, the clip checks, the request shapes and the command line. The tests use synthetic clips and a mocked HTTP transport, so `pytest` stays offline.

## `video_models`: which video model for the escalation (SAV-61)

On 1 Dec 2026 OpenRouter removed `google/gemini-2.5-flash`, the escalation model, and every save that needed it failed with HTTP 404. This spike compares the candidates for `ESCALATION_MODEL` on real saves labelled by hand, of every kind: places, movies, study material, sport, music, scenery and anything else. The results and the model Muhammed chooses go into [`docs/decisions/0022-video-model.md`](../../docs/decisions/0022-video-model.md).

**Version A (Muhammed, 2 Dec 2026):** at most $1.50 in total, so each case runs **once** on **five candidates** (DeepSeek was dropped), over a ten-reel subset: at most 100 requests (an eleventh reel made it 110 in the run of 2 Dec). One run per case means **no consistency measurement**; the reports say so. The results and Muhammed's choice, `google/gemini-3.5-flash-lite`, are in record 0022.

### Safe by default

```bash
python -m scripts.spikes.video_models --cases /path/outside/the/repo/cases.jsonl
```

Run it from the repository root, in the project's virtualenv, on a machine with `ffmpeg` and `ffprobe` (the worker image has both; `--ffmpeg` and `--ffprobe` take other paths). Without `--live`, **nothing is sent and no key is needed**. The command checks every case and measures every video (sampling frames only if a candidate takes them; none does in version A), then logs the plan: the most calls a live run would send (cases × 5 models × 1 run × 2 steps, so 100 for ten cases), and the most they could cost, in total and per model.

### A live run costs money and needs Muhammed's approval

SAV-22 §8: no live API calls and no spending without the owner's approval on the issue. Claude and Muhammed run it locally, outside the agent worktrees. With that approval:

```bash
export OPENROUTER_API_KEY=...   # in your shell only; never in a file in this repo

python -m scripts.spikes.video_models \
  --cases /path/outside/the/repo/cases.jsonl \
  --output-dir /path/outside/the/repo/results \
  --live \
  --spent-so-far <total charged for SAV-61 so far> \
  --spend-cap <the amount Muhammed approved>
```

| Option | Meaning |
|---|---|
| `--cases` | The labelled cases (below), outside the repository |
| `--output-dir` | A new folder for `report.md` and `report.json`. Needed with `--live`. A folder that already holds either report is refused |
| `--live` | Send real, paid requests |
| `--spent-so-far` | US dollars already charged for SAV-61 in earlier runs. Needed with `--live` |
| `--spend-cap` | The cumulative limit Muhammed approved on SAV-61. Needed with `--live`; there is no default |

What keeps a live run inside the rules:

- **It refuses CI.** With `CI` set in the environment, `--live` stops before a report is created or a client opened.
- **The key** is read from `OPENROUTER_API_KEY` only, never from `.env`, and is never logged or written.
- **The spending cap is cumulative**, with the SAV-7 spending ledger: the whole plan must fit under it before the first call, and each call's estimate is set aside before it is sent and replaced only by a usable charge from OpenRouter. Estimates are generous: about 300 tokens per second of video, 1,600 per image or frame, two characters per token, the wording of both steps and the largest schema, the full output limit, each model's most expensive OpenRouter endpoint, then doubled.
- **Reports are secured first.** Both are claimed before the first call and written even if the run breaks (`run_finished` is then `false`).
- **Private data stays out of the repository.** Cases, media and results inside it are refused. Captions and transcripts are never logged or written to the reports.

### What each model gets

Each attempt is two calls to the same candidate, mirroring production's classify step and then its extract step. **The label is never sent**: the request is the same whatever the case's label says, and the label is read only after both calls, to score.

1. **The type step.** The system message is production's type question (`classify_type_question`). The model reads the post's collection, caption and transcript, in production's `extraction_input` wording, plus the media. It answers with one option in a JSON schema: every registered type, with its description, or "none of these" (`classify_none_option`). A test checks that these are the options production's `PostClassifier` asks.
2. **The extraction step.** Production's escalation request for the type the model picked, sent through `Extractor.ask_escalation_model`. That's the same wording, the type's schema with the save note and the same settings as `extract`, for any type, including `study` and none. A test checks that its request equals the one `extract` sends. `extract` itself is unchanged, so the live bot is not affected.

The cases record no user language, so both steps ask for the save note in production's fallback language (`FALLBACK_LANGUAGE`), as production does for a user whose language is not known yet. The note isn't scored.

The clients come from `app.models.factory.build_model_clients`, with production's settings read from the committed `.env.example` and checked by `ModelSettings` and `PipelineSettings` (`production.py`). Their environment, `.env` and secrets sources are switched off, so no `.env` is ever opened, and a setting missing from `.env.example` is an error, never filled in from the environment. Only the key, the escalation model and the attempts per call (one, no retry) differ. A failed step ends the attempt; the extraction step is sent only after a usable type.

The media:

- models that take video get the stored MP4;
- a model that takes images only would get **8 separate JPEG frames** in both steps. Each is the first frame at or after the middle of one of 8 equal stretches of the video, taken with an exact seek, and no taller than 720 px (never enlarged; stored videos are 360 px tall). Every run uses the same frames. `deepseek/deepseek-v4.1-flash-1017` (OpenRouter offers it no video input) was that candidate until Muhammed dropped it on 2 Dec 2026; no candidate takes frames now, so none are sampled;
- an image case is shown as it is to every model.

Models without audio input still get the speech through the transcript. Calls go run by run, case by case, model by model, four attempts at a time.

The candidates and their prices (OpenRouter's public catalog, checked on 1 Dec 2026) are in [`video_models/settings.py`](video_models/settings.py). Check both again before a live run; they change.

### The cases file

One JSON object per line ([`cases.schema.json`](video_models/cases.schema.json); an invented example is [`cases.example.jsonl`](video_models/cases.example.jsonl)):

| Field | Meaning |
|---|---|
| `id` | A short label for the report. Not a real post id |
| `media_path` | Absolute path of the stored `.mp4` video or `.jpg`/`.jpeg` image (what the fetch step stores), outside the repository. The worker's media folder holds these |
| `caption`, `transcript`, `collection` | What production reads next to the media; `null` when there is none |
| `expected.type` | The type a correct answer picks: `place`, `movie`, `study`, or `none` for a post without a built-in type (sport, music, scenery that isn't a venue, ...) |
| `expected.category` | Every wording of the open category that counts as right, e.g. `["cafe", "coffee shop"]` |
| `expected.name` | Every wording of the venue, title, team or player that counts as right, or `"none"` |
| `expected.area` | Every wording of the area that counts as right, or `"none"` |
| `expected.notes` | Free text for the reader |

The videos are Muhammed's real saves, so neither they nor the labels are ever committed.

### What it measures

Per model: the **type** correct; the named thing correct; hallucinated names (a name given when the label says none); the category correct; the area correct; invalid or empty output; the error rate; median and 90th-percentile latency of both calls together; the cost per save; how many cases ended the same way in every run (with one run per case, the version A setting, this is **not measured**, and the reports say so: `report.md` in its header and the "Stable cases" column, `report.json` with `consistency_measured: false` and `stable_cases: null`); and the providers that served it (the models are not pinned). `report.md` also has a per-case table, the pending name checks, and every failed attempt with its step and charge. `report.json` has every attempt with its calls and the model's answer.

**The scoring contract.** The label is read only after both calls.
- **Type:** correct when the attempt was answered and the type the model picked equals the label's. A right type followed by a failed or invalid extraction earns no credit; the picked type stays in `report.json`. The type answer must be exactly the one-field object its schema allows; any other field makes it invalid, and no extraction is sent.
- **Name and area:** read through the schema of the type the model picked, never the label's. With mentions, the name is looked for in their name fields (a place's `name`, a movie's `title`) and the area in the field the type's area filter reads (a place's `area_hint`), as search reads them; a name only in the summary doesn't count there. An answer without mentions (no type, `study`), or an area its schema has no field for (a movie's), is looked for anywhere in the answer's text.
- **Category:** the answer's `category`.
- **Matching:** a wording counts when it appears as whole words, after case, accents and punctuation are folded (`scoring.py`).
- **Failures:** a failed or invalid attempt counts as wrong for type, name, category and area.

**Hallucinated names** are checked automatically when the answer has mentions: a mention with a name on a case labelled `"none"` is invented. A free-text answer can name a team or a player in any sentence, which only a person can tell, so its check is **pending**: listed under "Pending name checks", shown next to the rate as unscored, and never counted as clean. No model judges it.

**Costs.** Every call records where its cost comes from:
- **measured:** OpenRouter's `usage.cost` on the reply;
- **unknown:** a reply without usage;
- **estimate:** no reply reached the spike. That includes a reply that isn't JSON at all, because the provider client rejects it and its usage with it. Muhammed accepted this on 2 Dec 2026 rather than changing the shared model code.

The **cost per save** is the mean cost of an attempt (both calls) over attempts whose every call was measured, answered or invalid, since a rejected reply is paid for too. The counts of attempts with an unknown or estimated call sit next to it, and the ledger keeps their estimates. The report's spending section counts calls of each kind and says how to reconcile with OpenRouter: add up the run's generations on its activity page (or compare the key's usage before and after). The difference from the measured total is what the unknown and estimate calls really cost.

### Judging pending name checks

After a live run, read each answer under "Pending name checks" in `report.md` and write one line per answer to a JSON Lines file outside the repository ([`judgments.example.jsonl`](video_models/judgments.example.jsonl)):

```json
{"case_id": "match-01", "model_id": "google/gemini-3.5-flash-lite", "run": 2, "invented_name": true, "note": "names two teams the video doesn't show"}
```

Then score the finished run again; nothing is sent and no key is needed:

```bash
python -m scripts.spikes.video_models \
  --cases /path/outside/the/repo/cases.jsonl \
  --rescore /path/outside/the/repo/results/report.json \
  --judgments /path/outside/the/repo/judgments.jsonl \
  --output-dir /path/outside/the/repo/results-judged
```

A judgment can only settle a pending check. One that matches no pending check, or judges an attempt twice, is refused. Checks without a judgment stay pending.

### Tests

`tests/spikes/test_video_*.py` cover:
- the cases file and the frames;
- the scoring and judgments;
- the two steps, through the real `app/models` clients over a mocked HTTP transport: production's type question and options, the extraction request for the picked type, no label leakage, and the charges;
- the settings isolation, the report, and the command line, including the CI refusal, mixed runs and re-scoring.

`tests/pipeline/steps/test_extract_escalation_model.py` checks that `Extractor.ask_escalation_model` sends exactly the request `extract` sends. The replies come from [`tests/fixtures/openrouter/video_models/`](../../tests/fixtures/openrouter/video_models/), so `pytest` stays offline.

`test_video_frames_ffmpeg.py` runs real ffmpeg on an invented 16-second, 24 fps video whose brightness tells the time, and checks that each frame shows the middle of its stretch (1, 3, …, 15 s). It is skipped where ffmpeg is missing; CI installs ffmpeg and fails on skipped tests. On a machine without ffmpeg, run the spike's tests in the worker image with networking off. The image has no pytest, so mount a folder holding the project's own pure-Python test tools from your virtualenv (`pytest`, `_pytest`, `py.py`, `pytest_asyncio`, `pluggy`, `iniconfig`, `packaging`, `pygments` and their `.dist-info` folders):

```bash
docker run --rm --network none \
  -v "$PWD":/work:ro -v /path/to/test-tools:/opt/testlibs:ro -w /work \
  -e PYTHONPATH=/opt/testlibs -e PYTHONDONTWRITEBYTECODE=1 -e HOME=/tmp \
  --entrypoint python <worker image> -m pytest -p no:cacheprovider tests/spikes
```

## `collection_caption_probe.py`: the caption of a collection-saved reel (SAV-43)

A reel saved into a collaborative collection shared with the bot arrives as `unsupported_type` with only an MP4 link, so it has no caption (record [0003](../../docs/decisions/0003-collaborative-collections.md)). This probe tries the official read-only Graph API routes that weren't tested before: the message by its Graph id, its edges, and an IG Media lookup by the `asset_id` in the MP4 link, on v27.0 and v21.0. Record 0003's SAV-43 section lists every step and what Meta's documentation predicts for it.

The script uses only the standard library, so it needs Python 3.12 but no virtualenv or dependency. macOS's own `python3` is older, so the commands below use `uv run --no-project --python 3.12 python`; any Python 3.12 works the same. **Copy it to a folder outside every Git repository and worktree and run it there.** It refuses webhook files and raw folders inside a Git tree.

### 1. Record the samples (Muhammed, about 10 minutes)

Run a signature-checking recorder behind ngrok as in record 0002 ("How to record again"). Keep raw bodies in a private folder such as `~/savedagent-probe/` (not in a repo). Then, from the tester account, with no other messages in between and **at least 30 seconds between the three steps** (a clock helps):

1. **C1:** save a third-party reel **that has a caption** into the collection shared with the bot. Save the webhook body as `c1.json`.
2. **S1:** send **the same reel** to the bot with the Send button. Save it as `s1.json`. Its caption is the reference the probe looks for; it is never printed.
3. **C3 (optional):** save a reel **published by the bot account, with a caption**, into the collection. Save it as `c3.json`. Skip it if the bot has no such reel.

Why the gap: the probe attributes a webhook to a Graph message only when exactly one message from the tester was created within 10 seconds of it, and that message is within 10 seconds of no other recording. Recordings closer than 30 seconds make the message steps (M3–M5) **inconclusive**, and the dry run warns about it ("Record again"). Why not wait longer: only the 20 newest messages of a chat can be read. Three recordings 30–60 seconds apart, with no other messages, stay far inside that limit; run the probe within a few minutes of the last one.

### 2. Dry run (no token, nothing sent)

```bash
cd ~/savedagent-probe
uv run --no-project --python 3.12 python -I collection_caption_probe.py --collection-webhook c1.json --send-webhook s1.json \
    --own-collection-webhook c3.json
```

It prints the webhook facts (step W1) and the plan with placeholders. It must say 30 requests or fewer.

### 3. Live run (read-only, needs Muhammed's approval on SAV-43)

```bash
uv run --no-project --python 3.12 python -I collection_caption_probe.py --collection-webhook c1.json --send-webhook s1.json \
    --own-collection-webhook c3.json --live
```

Paste the bot's token from **API setup with Unified login → Generate access tokens** at the hidden prompt. It is sent only in the `Authorization` header, never stored, and never printed. Redirects are never followed (a 3xx is reported as "redirect not followed"), so the token can't be carried to another host or over plain HTTP. If the terminal can't hide what you type, the probe stops before reading anything; run it in an interactive terminal such as Terminal.app.

- `--host instagram` repeats the run on `graph.instagram.com`. It needs a token from Business Login for Instagram; the existing Unified-login token is rejected there (record 0013, B0). Getting a new token needs Muhammed's approval.
- `--versions v27.0,v21.0` is the default.
- `--raw-dir <folder outside any repo>` keeps raw responses for the owner's private check, with the token redacted. Delete them after the results are posted.

### 4. Post the results

The output is a Markdown table that holds only steps, request templates, statuses, error codes, field names, string lengths, whether a `caption` field came back, and where the S1 caption was found, if anywhere. M2 lists the whole chat, the Send share included, so it is never searched as a whole: its evidence is the `M2m` row, built from the attributed collection message only. The notes under the table say for each sample whether it was attributed or why it is inconclusive. Check it once for anything private, then post it on SAV-43 with the date, the host and versions, and which samples were used. Then delete `c1.json`, `s1.json`, `c3.json` and any raw folder.

Tests: `tests/spikes/test_collection_caption_probe.py` uses the anonymized fixtures and a fake Graph API, so `pytest` stays offline.
