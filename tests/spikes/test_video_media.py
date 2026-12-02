import stat
from pathlib import Path

import pytest

from app.models.base import Image, Video
from scripts.spikes.video_models.cases import VideoCase
from scripts.spikes.video_models.media import (
    FfmpegMediaReader,
    MediaPreparationError,
    frame_times,
    prepare_media,
)
from scripts.spikes.video_models.settings import FRAMES_PER_VIDEO, CandidateModel, MediaInput
from tests.spikes.video_support import (
    FRAME_BYTES,
    VIDEO_SECONDS,
    FakeMediaReader,
    case_line,
    write_media,
)

VIDEO_MODEL = CandidateModel("test/video", MediaInput.VIDEO, True, 1.0, 1.0)
FRAMES_MODEL = CandidateModel("test/frames", MediaInput.FRAMES, False, 1.0, 1.0)


def media_case(tmp_path: Path, name: str = "cafe.mp4", case_id: str = "cafe") -> VideoCase:
    return VideoCase.model_validate(
        case_line(write_media(tmp_path / "media", name), case_id=case_id)
    )


def test_frames_are_taken_at_the_middle_of_equal_stretches() -> None:
    assert frame_times(16.0) == (1.0, 3.0, 5.0, 7.0, 9.0, 11.0, 13.0, 15.0)


async def test_a_video_is_kept_whole_and_sampled_into_separate_frames(tmp_path: Path) -> None:
    reader = FakeMediaReader()

    (prepared,) = await prepare_media([media_case(tmp_path)], reader, [VIDEO_MODEL, FRAMES_MODEL])

    assert prepared.original == Video(data=b"synthetic video", mime_type="video/mp4")
    assert prepared.duration_seconds == VIDEO_SECONDS
    assert reader.frames_at == list(frame_times(VIDEO_SECONDS))
    assert len(prepared.frames) == FRAMES_PER_VIDEO
    assert set(prepared.frames) == {Image(data=FRAME_BYTES, mime_type="image/jpeg")}
    assert prepared.parts_for(MediaInput.VIDEO) == [prepared.original]
    assert prepared.parts_for(MediaInput.FRAMES) == list(prepared.frames)


async def test_no_frames_are_taken_when_every_candidate_takes_video(tmp_path: Path) -> None:
    reader = FakeMediaReader()
    case = media_case(tmp_path)

    (prepared,) = await prepare_media([case], reader, [VIDEO_MODEL])

    assert reader.probed == [case.media_path]
    assert prepared.duration_seconds == VIDEO_SECONDS
    assert reader.frames_at == []
    assert prepared.frames == ()
    assert prepared.parts_for(MediaInput.VIDEO) == [prepared.original]


async def test_an_image_is_shown_as_it_is_to_every_model(tmp_path: Path) -> None:
    reader = FakeMediaReader()

    (prepared,) = await prepare_media(
        [media_case(tmp_path, "poster.jpg")], reader, [VIDEO_MODEL, FRAMES_MODEL]
    )

    assert reader.probed == []
    assert reader.frames_at == []
    image = Image(data=b"synthetic video", mime_type="image/jpeg")
    assert prepared.parts_for(MediaInput.VIDEO) == [image]
    assert prepared.parts_for(MediaInput.FRAMES) == [image]


async def test_a_video_of_unknown_length_is_refused_with_its_case(tmp_path: Path) -> None:
    with pytest.raises(MediaPreparationError, match="case cafe: the video's length is unknown"):
        await prepare_media(
            [media_case(tmp_path)], FakeMediaReader(duration_seconds=None), [VIDEO_MODEL]
        )


def fake_program(folder: Path, script: str) -> str:
    path = folder / "fake-ffmpeg"
    path.write_text("#!/bin/sh\n" + script + "\n", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return str(path)


def reader_for(program: str, timeout_seconds: float = 5.0) -> FfmpegMediaReader:
    return FfmpegMediaReader(
        ffmpeg_path=program,
        ffprobe_path=program,
        timeout_seconds=timeout_seconds,
        stop_timeout_seconds=1.0,
    )


async def test_a_frame_is_an_exact_seek_and_one_jpeg_on_standard_output(tmp_path: Path) -> None:
    # Prints the arguments ffmpeg was given, one per line.
    program = fake_program(tmp_path, 'for argument in "$@"; do echo "$argument"; done')
    source = tmp_path / "cafe.mp4"

    output = await reader_for(program).frame(source, 3.0)

    arguments = output.decode().splitlines()
    assert arguments.index("-ss") < arguments.index("-i")
    assert arguments[arguments.index("-ss") + 1] == "3.000000"
    assert arguments[arguments.index("-i") + 1] == str(source)
    assert arguments[arguments.index("-vf") + 1] == "scale=-2:'min(720,ih)'"
    assert arguments[-7:] == ["-frames:v", "1", "-f", "image2pipe", "-c:v", "mjpeg", "pipe:1"]


@pytest.mark.parametrize(
    ("script", "timeout_seconds", "problem"),
    [
        ("exit 1", 5.0, "exit code 1"),
        ("exit 0", 5.0, "exit code 0"),
        ("exec sleep 5", 0.2, "too long"),
    ],
)
async def test_ffmpeg_that_fails_writes_nothing_or_hangs_is_an_error(
    tmp_path: Path, script: str, timeout_seconds: float, problem: str
) -> None:
    program = fake_program(tmp_path, script)

    with pytest.raises(MediaPreparationError, match=problem):
        await reader_for(program, timeout_seconds).frame(tmp_path / "cafe.mp4", 1.0)


async def test_a_missing_ffmpeg_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(MediaPreparationError, match="could not be started"):
        await reader_for(str(tmp_path / "no-such-program")).frame(tmp_path / "cafe.mp4", 1.0)
