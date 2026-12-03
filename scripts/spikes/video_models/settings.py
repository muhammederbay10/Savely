"""Fixed values of the SAV-61 spike: candidate models, prices, frames and estimates.

These are the spike's own constants. The production escalation model is
`ESCALATION_MODEL` in `app/config/models.py`; the spike compares candidates for it.
"""

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
API_KEY_ENVIRONMENT_VARIABLE = "OPENROUTER_API_KEY"

# One attempt per request: a retry would hide an error and inflate the latency.
# Every other model and pipeline setting is production's, from `.env.example`
# (`production.py`).
MAX_ATTEMPTS = 1

# Each case goes to each model this many times. One run fits Muhammed's $1.50 cap
# for the ten-case run (2 Dec 2026); it measures no consistency between runs.
RUNS_PER_CASE = 1
# Requests in flight at the same time.
CONCURRENT_REQUESTS = 4

# A model that takes no video gets this many separate JPEG frames, one from the
# middle of each equal stretch of the video, each no taller than this. Eight
# frames cover a 60-second reel every 7.5 s. Frames are never enlarged, and the
# stored copies are `MEDIA_STORED_HEIGHT_PIXELS` tall (360 in `.env.example`).
FRAMES_PER_VIDEO = 8
FRAME_MAX_HEIGHT_PIXELS = 720
FRAME_MIME_TYPE = "image/jpeg"
MEDIA_TOOL_TIMEOUT_SECONDS = 60.0
MEDIA_TOOL_STOP_TIMEOUT_SECONDS = 5.0
DEFAULT_FFMPEG_PATH = "ffmpeg"
DEFAULT_FFPROBE_PATH = "ffprobe"

# Rough token counts for the worst-case estimate; each is generous on purpose.
# Gemini documents about 300 tokens per second of video with sound at default resolution.
VIDEO_TOKENS_PER_SECOND = 300
# Per frame, and for an image case.
IMAGE_TOKENS = 1600
# Two characters per token is generous for Latin scripts and close for others.
TEXT_CHARACTERS_PER_TOKEN = 2
TOKENS_PER_MILLION = 1_000_000
# Catalog prices can lag behind routing, so every estimate is doubled.
ESTIMATE_SAFETY_FACTOR = 2.0

# Latency percentile reported next to the median.
LATENCY_PERCENTILE = 0.9

# Set by CI services, including GitHub Actions. A live run refuses to start when it is set.
CI_ENVIRONMENT_VARIABLE = "CI"


class MediaInput(StrEnum):
    """What a candidate model is shown of a video.

    Attributes:
        VIDEO: The stored video file itself, as production sends it.
        FRAMES: `FRAMES_PER_VIDEO` separate JPEG frames, for a model that takes
            images only.
    """

    VIDEO = "video"
    FRAMES = "frames"


@dataclass(frozen=True)
class CandidateModel:
    """One video model in the comparison.

    Attributes:
        model_id: The exact OpenRouter model id.
        media_input: What the model is shown of a video. An image is shown as it is.
        hears_audio: Whether the model takes the video's sound. A model that
            does not still gets the speech through the transcript.
        input_usd_per_million: The highest input price per million tokens over
            the model's OpenRouter endpoints and input kinds. For estimates only.
        output_usd_per_million: The highest output price per million tokens
            over its endpoints. For estimates only.
    """

    model_id: str
    media_input: MediaInput
    hears_audio: bool
    input_usd_per_million: float
    output_usd_per_million: float


# The candidates of SAV-61. Prices are the most expensive endpoint in OpenRouter's
# public catalog (`/api/v1/models/{id}/endpoints`) on 1 Dec 2026: the models are
# not pinned to a provider, so any endpoint may serve a request. The first
# candidate is the stopgap in use since 1 Dec, the baseline. Muhammed dropped
# `deepseek/deepseek-v4.1-flash-1017` on 2 Dec 2026: it saw only frames, with no
# sound, and was the second most expensive in the estimate.
CANDIDATE_MODELS: tuple[CandidateModel, ...] = (
    CandidateModel("google/gemini-3.5-flash-lite", MediaInput.VIDEO, True, 0.54, 4.50),
    # Its endpoints charge up to $0.18 for text and video, and $0.30 for audio.
    CandidateModel("google/gemini-2.5-flash-lite", MediaInput.VIDEO, True, 0.30, 0.72),
    CandidateModel("meta/muse-ember", MediaInput.VIDEO, True, 0.10, 0.50),
    CandidateModel("qwen/qwen3.8-flash", MediaInput.VIDEO, False, 0.15, 0.50),
    CandidateModel("z-ai/glm-5.3-flash", MediaInput.VIDEO, False, 0.225, 0.75),
)
BASELINE_MODEL_ID = CANDIDATE_MODELS[0].model_id
