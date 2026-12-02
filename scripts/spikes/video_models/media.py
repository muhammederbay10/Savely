"""Reads each case's media once, before any request, and samples frames for image-only models.

Every model sees the same bytes in every run: the stored file as it is, or, for
a model that takes no video, the same `FRAMES_PER_VIDEO` separate JPEG frames.
Frames are sampled only when a candidate takes frames; otherwise ffmpeg only
measures each video's length.

**Where the frames come from.** The video is cut into `FRAMES_PER_VIDEO` equal
stretches of length S, and from each the first frame at or after its middle,
(i + 1/2) x S, is taken. Each frame is one ffmpeg run with an exact seek (`-ss`
before `-i`, which decodes up to that point and drops the frames before it).
Frames are scaled down to at most `FRAME_MAX_HEIGHT_PIXELS`, never up. The rule
depends only on the video's length, so the frames are the same in every run and
every case is sampled the same way. `tests/spikes/test_video_frames_ffmpeg.py`
checks it with real ffmpeg.

The length comes from ffprobe through the pipeline's `FfmpegMediaTools`.
"""

import asyncio
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from app.models.base import Image, Video
from app.pipeline.media.tools import FfmpegMediaTools, MediaToolError
from scripts.spikes.video_models.cases import MediaKind, VideoCase
from scripts.spikes.video_models.settings import (
    FRAME_MAX_HEIGHT_PIXELS,
    FRAME_MIME_TYPE,
    FRAMES_PER_VIDEO,
    CandidateModel,
    MediaInput,
)

logger = logging.getLogger(__name__)

_SECONDS_DECIMALS = 6
_FFMPEG_QUIET = ("-nostdin", "-hide_banner", "-loglevel", "error")
_ONE_JPEG_TO_STDOUT = ("-frames:v", "1", "-f", "image2pipe", "-c:v", "mjpeg", "pipe:1")
_VIDEO_MIME_TYPE = "video/mp4"
_IMAGE_MIME_TYPE = "image/jpeg"


class MediaPreparationError(RuntimeError):
    """A case's media could not be read, measured or sampled."""


class MediaReader(Protocol):
    """Measures a video and takes single frames from it."""

    async def duration_seconds(self, source: Path) -> float | None:
        """Return a video's length; `None` if it cannot be told.

        Raises:
            MediaPreparationError: If the file cannot be probed.
        """
        ...

    async def frame(self, source: Path, at_seconds: float) -> bytes:
        """Return the first frame at or after a point of a video, as a JPEG.

        Raises:
            MediaPreparationError: If the frame cannot be taken.
        """
        ...


@dataclass(frozen=True)
class PreparedMedia:
    """What the models are shown for one case.

    Attributes:
        case_id: The case.
        kind: Video or image.
        original: The stored file as it is.
        frames: The sampled frames of a video; empty for an image, or when no
            candidate takes frames.
        duration_seconds: The video's length; `None` for an image.
    """

    case_id: str
    kind: MediaKind
    original: Video | Image = field(repr=False)
    frames: tuple[Image, ...] = field(repr=False)
    duration_seconds: float | None

    def parts_for(self, media_input: MediaInput) -> list[Video | Image]:
        """Return the media parts a model with this kind of input is shown.

        Args:
            media_input: Whether the model takes the video or frames.

        Returns:
            The frames of a video for an image-only model; otherwise the file itself.
        """
        if self.kind is MediaKind.VIDEO and media_input is MediaInput.FRAMES:
            return list(self.frames)
        return [self.original]


class FfmpegMediaReader(MediaReader):
    """`MediaReader` on ffprobe (through the pipeline's tools) and ffmpeg."""

    def __init__(
        self,
        *,
        ffmpeg_path: str,
        ffprobe_path: str,
        timeout_seconds: float,
        stop_timeout_seconds: float,
    ) -> None:
        """Create the reader.

        Args:
            ffmpeg_path: The `ffmpeg` program, a name on `PATH` or a path.
            ffprobe_path: The `ffprobe` program.
            timeout_seconds: Time limit of one program run.
            stop_timeout_seconds: How long a stopped probe waits for ffprobe to exit.
        """
        self._ffmpeg_path = ffmpeg_path
        self._timeout_seconds = timeout_seconds
        self._tools = FfmpegMediaTools(
            ffmpeg_path=ffmpeg_path,
            ffprobe_path=ffprobe_path,
            timeout_seconds=timeout_seconds,
            stop_timeout_seconds=stop_timeout_seconds,
        )

    async def duration_seconds(self, source: Path) -> float | None:
        """Return a video's length as ffprobe reports it.

        Args:
            source: The video.

        Returns:
            Its length; `None` if ffprobe reports none.

        Raises:
            MediaPreparationError: If ffprobe fails.
        """
        try:
            probe = await self._tools.probe(source)
        except MediaToolError as error:
            raise MediaPreparationError(f"ffprobe failed: {error}") from error
        return probe.duration_seconds

    async def frame(self, source: Path, at_seconds: float) -> bytes:
        """Return the first frame at or after a point, as a JPEG no taller than 720 px.

        Args:
            source: The video.
            at_seconds: Where in the video.

        Returns:
            The JPEG's bytes.

        Raises:
            MediaPreparationError: If ffmpeg cannot start, fails, times out or writes nothing.
        """
        return await self._run_ffmpeg(
            (
                *_FFMPEG_QUIET,
                "-ss",
                f"{at_seconds:.{_SECONDS_DECIMALS}f}",
                "-i",
                str(source),
                "-vf",
                f"scale=-2:'min({FRAME_MAX_HEIGHT_PIXELS},ih)'",
                *_ONE_JPEG_TO_STDOUT,
            )
        )

    async def _run_ffmpeg(self, arguments: Sequence[str]) -> bytes:
        try:
            process = await asyncio.create_subprocess_exec(
                self._ffmpeg_path,
                *arguments,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
            )
        except OSError as error:
            raise MediaPreparationError("ffmpeg could not be started") from error
        try:
            output, _ = await asyncio.wait_for(process.communicate(), self._timeout_seconds)
        except TimeoutError:
            _kill(process)
            await process.wait()
            raise MediaPreparationError("ffmpeg took too long to take a frame") from None
        except asyncio.CancelledError:
            # The run is being stopped: end ffmpeg too, without waiting for it.
            _kill(process)
            raise
        if process.returncode != 0 or not output:
            raise MediaPreparationError(f"ffmpeg took no frame (exit code {process.returncode})")
        return output


def frame_times(duration_seconds: float) -> tuple[float, ...]:
    """Return where frames are taken: the middle of each equal stretch.

    Args:
        duration_seconds: The video's length, above zero.

    Returns:
        `FRAMES_PER_VIDEO` points in seconds, in order.
    """
    stretch = duration_seconds / FRAMES_PER_VIDEO
    return tuple(stretch * (index + 0.5) for index in range(FRAMES_PER_VIDEO))


def _kill(process: asyncio.subprocess.Process) -> None:
    if process.returncode is None:
        process.kill()


async def prepare_media(
    cases: Sequence[VideoCase], reader: MediaReader, models: Sequence[CandidateModel]
) -> tuple[PreparedMedia, ...]:
    """Read every case's media, one case at a time, and measure every video.

    A video's frames are sampled only when one of `models` takes frames.

    Args:
        cases: The cases.
        reader: Measures videos and takes frames.
        models: The candidates the media is for.

    Returns:
        One entry per case, in the same order.

    Raises:
        MediaPreparationError: If a file cannot be read, a video's length is
            unknown, or a frame cannot be taken. The message names the case.
    """
    sample_frames = any(model.media_input is MediaInput.FRAMES for model in models)
    prepared = []
    for case in cases:
        try:
            prepared.append(await _prepare(case, reader, sample_frames))
        except MediaPreparationError as error:
            raise MediaPreparationError(f"case {case.id}: {error}") from error
    return tuple(prepared)


async def _prepare(case: VideoCase, reader: MediaReader, sample_frames: bool) -> PreparedMedia:
    try:
        data = await asyncio.to_thread(case.media_path.read_bytes)
    except OSError as error:
        raise MediaPreparationError("the media file cannot be read") from error
    if case.media_kind is MediaKind.IMAGE:
        return PreparedMedia(
            case_id=case.id,
            kind=MediaKind.IMAGE,
            original=Image(data=data, mime_type=_IMAGE_MIME_TYPE),
            frames=(),
            duration_seconds=None,
        )
    duration_seconds = await reader.duration_seconds(case.media_path)
    if duration_seconds is None or duration_seconds <= 0:
        raise MediaPreparationError("the video's length is unknown")
    frames: tuple[Image, ...] = ()
    if sample_frames:
        frames = tuple(
            [
                Image(
                    data=await reader.frame(case.media_path, at_seconds),
                    mime_type=FRAME_MIME_TYPE,
                )
                for at_seconds in frame_times(duration_seconds)
            ]
        )
    logger.info(
        "case_media_prepared",
        extra={"case": case.id, "duration_seconds": duration_seconds, "frames": len(frames)},
    )
    return PreparedMedia(
        case_id=case.id,
        kind=MediaKind.VIDEO,
        original=Video(data=data, mime_type=_VIDEO_MIME_TYPE),
        frames=frames,
        duration_seconds=duration_seconds,
    )
