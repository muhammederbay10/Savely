# 0025: The video model for the escalation

- Status: accepted. Muhammed chose `google/gemini-3.5-flash-lite` on 2 Dec 2026 ("Yes, keep it").
- Date: 2026-12-01; comparison redesigned on 2026-12-02 under Muhammed's decisions, then cut to version A for the budget; run and decided on 2026-12-02
- Ticket: SAV-61
- Number: written as 0022, which SAV-65's record also took; SAV-79 moved it to 0025 on 4 Dec 2026, the next number free on `main` and on open work (SAV-48 holds 0024). The content is unchanged.

## Context

On 1 Dec 2026 OpenRouter removed `google/gemini-2.5-flash`, the `ESCALATION_MODEL` chosen in [record 0008](0008-model-choices.md). From then on every save that needed the video model failed after its retries with HTTP 404. As a stopgap, Muhammed set his own `.env` to `google/gemini-3.5-flash-lite`. This record picks the long-term model with evidence.

Round 3 of record 0008 compared five models on three reels and three muted copies, with a schema of its own. `z-ai/glm-5.3-flash` rejected video with HTTP 400 on the route it reached (it needed reasoning on), `qwen/qwen3.8-flash` was slow (28 s median), and every working model claimed speech in muted videos. Nobody had labelled the reels, so names were not scored.

## Candidates (OpenRouter's public catalog, 1 Dec 2026, no paid call)

`GET /api/v1/models` and `GET /api/v1/models/{id}/endpoints` were read without a key. All six ids exist; `google/gemini-2.5-flash` does not. The candidates are not pinned to a provider, so any listed endpoint may serve a request, and prices differ by endpoint.

| Model | Input modalities | Endpoints | $ per M tokens, input / output: model price; range over endpoints | Sent |
|---|---|---|---|---|
| `google/gemini-3.5-flash-lite` (stopgap, baseline) | text, image, video, file, audio | 6 (Google, Google AI Studio) | 0.30 / 2.50; 0.15–0.54 / 1.25–4.50 | the MP4 |
| `google/gemini-2.5-flash-lite` | text, image, file, audio, video | 3 (Google AI Studio) | 0.10 / 0.40, audio 0.30; 0.05–0.18 / 0.20–0.72 | the MP4 |
| `meta/muse-ember` | text, image, video, file, audio | 2 (Google, Meta) | 0.10 / 0.50 on both | the MP4 |
| `qwen/qwen3.8-flash` | text, image, video | 3 (Alibaba, Featherless) | 0.15 / 0.47; up to 0.15 / 0.50 | the MP4 |
| `z-ai/glm-5.3-flash` | text, image, video | 39 | 0.0356 / 0.0815; up to 0.225 / 0.75 | the MP4 |
| `deepseek/deepseek-v4.1-flash-1017` | text, image | 55 | 0.02 / 0.20; up to 0.60 / 2.40. DeepSeek's own endpoint is the ticket's 0.15 / 0.60, which doubles at peak hours | dropped in version A (decision 5); it would get 8 separate JPEG frames |

The catalog lists modalities per model, not per endpoint, so it cannot show which routes accept video; SAV-7 found one GLM route that did not. The live run records each request's serving provider, and a route that rejects video shows as errors for that model. The spike's estimates use each model's most expensive endpoint.

## Muhammed's decisions of 2 Dec 2026

1. **Costs: accept estimates.** No change to shared model code. When a reply isn't JSON, its measured charge is lost and its estimate is kept. The report says which costs are estimates, and OpenRouter's dashboard gives the real total.
2. **Coverage: no restrictions.** The comparison covers every kind of reel: sport, music, scenery, untyped and anything else, not only places and movies. The model works out the type itself, from the post and its media, and type accuracy is scored.
3. **DeepSeek: frames are its only route** (OpenRouter offers it no video input). The frame count and layout are the Developer's choice, recorded here.
4. **Shared code:** minimal, tested changes that don't alter the live bot are approved.
5. **Budget, version A** (later on 2 Dec): at most **$1.50 in total**. Each case runs **once**, and `deepseek/deepseek-v4.1-flash-1017` is dropped: it sees only 8 still frames with no sound, and it was the second most expensive in the estimate. Five candidates remain. The run uses a ten-reel subset of the 30 labelled cases; the dry-run estimate is about $0.93 worst case for at most 100 requests. **One run per case means no consistency measurement.** An eleventh case was added before the run (a movie clip whose title appears only as on-screen text, which the live bot had just missed), making the plan 110 requests at up to $1.05.

## How the comparison works

`scripts/spikes/video_models` ([README](../../scripts/spikes/README.md#video_models-which-video-model-for-the-escalation-sav-61)) asks each candidate to do what production's classify and extract steps do together. Each attempt is two calls to the same model:

1. **The type step.** Production's type question (`classify_type_question`), with the post's collection, caption and transcript and its media. The model answers with one of production's options: every registered type with its description, or "none of these". A test checks the options against `PostClassifier`'s.
2. **The extraction step.** Production's escalation request (the same wording, schema and settings as `extract`) for the type the model picked, through the new `Extractor.ask_escalation_model`.

The label is never sent, and the requests are the same whatever it says; it is read only after both calls, to score. Each case goes to each model once (decision 5), with no retry. The settings are production's, from `.env.example`. Models without audio still get the speech through the transcript. A model that takes images only would get 8 separate JPEG frames, each the first frame at or after the middle of one of 8 equal stretches of the video, at most 720 px tall; a real-ffmpeg regression checks this (a 16-second clip gives 1, 3, …, 15 s). With DeepSeek dropped no candidate takes frames, so the run samples none.

**Scores per model:**
- type correct, credited only to answered attempts;
- named thing correct;
- hallucinated names: automatic for answers with mentions; for free text, judged by hand offline and reported as pending until then;
- category correct;
- area correct;
- invalid or empty output;
- error rate;
- median and 90th-percentile latency of both calls;
- cost per save, from fully measured attempts, with unknown and estimated attempts counted next to it;
- cases stable over repeated runs: **not measured** in version A, since each case runs once. The reports say so instead of showing a rate;
- serving providers.

Name and area are read through the schema of the type the model picked. A failed or invalid attempt counts as wrong.

The cases are eleven of Muhammed's own saves, chosen from 30 labelled by Claude and corrected by Muhammed: by label, 5 places (restaurants), 1 movie and 5 without a built-in type (two scenery reels, two football reels, one religious talk). Eight labels name a thing and six give an area. The labels don't record the language of the speech. The videos, labels, answers, judgments and reports stay outside the repository; this record keeps only totals.

### The one shared-code change

`Extractor.ask_escalation_model(type_name, post, media)` sends only the escalation request, for any type and with the media given directly. It is added at the end of the class; `extract` is unchanged, and the live pipeline never calls it. A test checks that its request equals the one `extract` sends for the same type, post and media. SAV-45 also edits `app/pipeline/steps/extract.py` and already conflicts with `main` there; the new method falls inside one of those existing conflicts. SAV-45 changes `_input_text` to take a note language, so whichever lands second passes it through the method; mypy and the equality test would catch a mismatch.

### What the measurement can't see

1. **The charge of a reply that is not JSON.** `ChatCompletionsGenerator` rejects it inside `app/models` before its `usage.cost` is read, so that call keeps its estimate, marked `estimate`. Muhammed accepted this (decision 1). Reconcile with the run's generations on OpenRouter's activity page.
2. **Hallucinated names in free text need a person.** A team or player named in any sentence can't be told from other words without a judge, and no model judges it, so those checks stay pending until a judgment file is applied with `--rescore`.
3. **Consistency.** Each case runs once (decision 5), so the results don't show whether a model gives the same answer every time. A right answer may be luck, and a wrong one a bad draw.
4. **The type step is not production's decision call.** Production asks Gemini Decision 1 through the decisions endpoint, before speech-to-text. Here the candidate answers the same question and options through chat completions, with the transcript too. It measures whether the video model could take on the type decision, not how Decision 1 does.

## Results

Claude and Muhammed ran version A locally on 2 Dec 2026, finishing at 15:36 UTC: spike code at `e9c1e78`, 11 cases × 5 models × 1 run, two calls per attempt (SAV-61 comment `01a23766-b518-7833-824b-5e30efa1b889`). Muhammed accepted this run as the ticket's live check. The nine pending name checks were then judged by hand (each answer named no thing, only descriptions) and applied offline with `--rescore`; no model was called.

| Model | Type | Name | Category | Area | Hallucinated names | Invalid or empty | Errors | Median / p90 latency | Cost per save (measured) | Unknown / estimate | Served by |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `google/gemini-3.5-flash-lite` (stopgap) | 9/11 | **6/8** | **11/11** | 4/6 | 0/3 | **0/11** | 0/11 | **4.2 / 5.4 s** | $0.0014 | 0 / 0 | Google AI Studio |
| `google/gemini-2.5-flash-lite` | **10/11** | 5/8 | 7/11 | 4/6 | 0/3 | 0/11 | 0/11 | 7.2 / 9.7 s | $0.0015 | 0 / 0 | Google AI Studio |
| `meta/muse-ember` | 5/11 | 3/8 | 4/11 | 0/6 | 0/2 | 6/11 | 0/11 | 8.5 / 11.8 s | $0.0011 | 0 / 6 | Meta |
| `qwen/qwen3.8-flash` | 3/11 | 3/8 | 4/11 | 0/6 | 0/3 | 5/11 | 0/11 | 31.3 / 40.8 s | $0.0010 | 0 / 5 | Alibaba |
| `z-ai/glm-5.3-flash` | 4/11 | 4/8 | 3/11 | 2/6 | 0/2 | 3/11 | 0/11 | 19.0 / 24.1 s | $0.0006 | 0 / 3 | DeepInfra, Makora, Pareto Inference, Wafer |

How to read it: name is over the 8 cases whose label names a thing, area over the 6 that give one, hallucinated names over answered attempts on the 3 cases labelled "none". A failed or invalid attempt counts as wrong. Cost per save is over attempts whose every call OpenRouter priced. Consistency between runs was **not measured** (one run per case).

**What was seen:**
- **Every invalid reply was in the extraction step.** `meta/muse-ember` (6), `qwen/qwen3.8-flash` (5) and `z-ai/glm-5.3-flash` (2) returned replies with no text and no tool calls; one more `z-ai/glm-5.3-flash` reply was not JSON. No request failed outright, and no type step was invalid.
- **Hallucinated names: none.** After the nine judgments no check is pending, and no model named a thing on a case labelled "none".
- **Type misses of the two Gemini models** were all on cases labelled "none": `google/gemini-3.5-flash-lite` picked `place` twice, `google/gemini-2.5-flash-lite` picked `study` once.
- **No model read the movie title shown only as on-screen text**, and none found a restaurant name that was only spoken or written in the caption.

**Spending:** $0.053 charged as OpenRouter measured it, plus $0.067 kept at its estimate for the 14 replies the provider client rejected (the empty and non-JSON replies above, whose charges it drops; decision 1). Together **at most $0.12** of the $1.50 cumulative cap. The estimates are deliberately high, so the real charge of those 14 calls is lower; it was not reconciled with OpenRouter's dashboard.

## Decision

**`ESCALATION_MODEL` is `google/gemini-3.5-flash-lite`**, the stopgap in use since 1 Dec 2026, now kept for good (Muhammed, 2 Dec 2026, following Claude's recommendation on SAV-61).

Why, in this sample:
- it was the most accurate on the named thing (6/8) and the category (11/11), and tied on area (4/6);
- it was the fastest (4.2 s median) and gave no invalid or empty replies;
- `google/gemini-2.5-flash-lite` was better on type (10/11 against 9/11), but production decides the type with Gemini Decision 1, not the escalation model;
- the three non-Google models often returned empty extraction replies, which rules them out as they are.

**Price** (OpenRouter's public catalog, read on 2 Dec 2026 without a key): $0.30 per million input tokens for text, images, audio and video, and $2.50 per million output tokens. The model is not pinned to a provider. Its six endpoints at Google and Google AI Studio charge $0.15 / $1.25 on the flex routes, $0.30 / $2.50 on the standard routes and $0.54 / $4.50 on the priority routes, so a request's price depends on its route. In this run every reply came from Google AI Studio, at about $0.0014 per save.

**Limits of this evidence.** 11 cases and one run per case: one answer more or less changes a rate by 9 to 17 points, and nothing shows how often a model repeats an answer. The type step is not production's decision call (gap 4). The result says which candidate did best on these saves; it doesn't show how any of them does on others. The project's labelled evaluation set (`evals/labeled_saves.jsonl`, SAV-19/20) doesn't exist yet, so no before-and-after eval score exists for this change; `google/gemini-2.5-flash`, the model it replaces, can no longer be called.

**Follow-up for Muhammed to decide, not part of this record:** no model read on-screen titles or names that were only spoken, which points to the escalation prompt rather than the model.

## Alternatives

- **Keep the stopgap without measuring.** It works today, but nothing shows it finds names better than models that cost a third as much, or that it doesn't invent them.
- **One call that returns the type and every type's fields at once.** It is cheaper, but it needs a combined schema production never sends, and strict schemas with nested alternatives are where models differ most. Two calls keep the extraction request exactly production's.
- **Give the model the labelled type** (the first design). Simpler, but it measures less than Muhammed asked for and limits the cases to types production escalates.
- **Propagate the charge of rejected replies through `ModelResponseError`.** It would close gap 1, but it changes the shared provider interface; Muhammed declined it.
- **Three runs per case on all six candidates and all 30 labelled cases** (the plan before decision 5). It would measure consistency and DeepSeek's frames, but its dry run planned 1,080 requests at up to $18.55, well over the $1.50 Muhammed set.
- **Retry failed requests,** as production does. It would hide how often a model fails and inflate its latency.

## Consequences

- One additive shared-code change, `Extractor.ask_escalation_model`; the live bot's requests, routing and outputs are unchanged.
- The live run sends up to two calls per attempt: in version A with 11 cases, at most 110 requests (11 cases × 5 models × 1 run × 2 steps), estimated at up to $1.05 under Muhammed's $1.50 total cap; it spent at most $0.12. The spike refuses to run without `--spend-cap`, refuses a plan whose worst case doesn't fit under it, and refuses in CI.
- `.env.example`'s `ESCALATION_MODEL`, the model tables in `docs/ARCHITECTURE.md` (§3.9 and §5) and `docs/development.md` name `google/gemini-3.5-flash-lite`. The setting has no default in `app/config/models.py`; it is required from the environment, as every model setting is. Earlier records (0008, 0012) keep their history.
- Turning the video model into a pipeline tool that is called whenever the text isn't enough is a later ticket.
