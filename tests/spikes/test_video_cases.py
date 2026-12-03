import json
from pathlib import Path

import pytest

from app.pipeline.steps.classify import NONE_OF_THESE
from scripts.spikes.video_models import cases as cases_module
from scripts.spikes.video_models.cases import (
    NONE_LABEL,
    CaseFileError,
    MediaKind,
    VideoCase,
    load_cases,
)
from scripts.spikes.video_models.settings import REPOSITORY_ROOT
from tests.spikes.video_support import PRIVATE_CAPTION, case_line, write_cases, write_media

SPIKE_FOLDER = Path(cases_module.__file__).parent


def test_a_valid_file_loads_every_case_in_order(tmp_path: Path) -> None:
    video = write_media(tmp_path / "media")
    image = write_media(tmp_path / "media", "poster.JPG")
    path = write_cases(
        tmp_path,
        [
            case_line(video),
            case_line(image, case_id="film", type_name="movie", name=NONE_LABEL, area="none"),
        ],
    )

    loaded = load_cases(path, REPOSITORY_ROOT)

    assert [case.id for case in loaded] == ["cafe-sign-only", "film"]
    assert loaded[0].media_kind is MediaKind.VIDEO
    assert loaded[0].expected.name == ("Example Roasters",)
    assert loaded[1].media_kind is MediaKind.IMAGE
    assert loaded[1].expected.name == NONE_LABEL


@pytest.mark.parametrize("type_name", ["place", "movie", "study", "none"])
def test_a_label_of_any_type_loads_with_any_area(tmp_path: Path, type_name: str) -> None:
    line = case_line(write_media(tmp_path / "m"), type_name=type_name, area=("Istanbul",))

    (case,) = load_cases(write_cases(tmp_path, [line]), REPOSITORY_ROOT)

    assert case.expected.type == type_name
    assert case.expected.area == ("Istanbul",)


def test_the_none_label_is_productions_none_of_these_option() -> None:
    assert NONE_LABEL == NONE_OF_THESE


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        ({"expected": {"type": "recipe"}}, "type"),
        ({"expected": {"category": []}}, "category"),
        ({"expected": {"name": "Example Roasters"}}, "name"),
        ({"expected": {"area": []}}, "area"),
        ({"surprise": 1}, "surprise"),
    ],
)
def test_an_invalid_case_names_its_line_and_field_but_not_its_content(
    tmp_path: Path, change: dict[str, object], problem: str
) -> None:
    line = case_line(write_media(tmp_path / "m"))
    for key, value in change.items():
        if isinstance(value, dict):
            line[key] = {**line[key], **value}  # type: ignore[dict-item]
        else:
            line[key] = value
    path = write_cases(tmp_path, [line])

    with pytest.raises(CaseFileError) as raised:
        load_cases(path, REPOSITORY_ROOT)

    assert "line 1" in str(raised.value)
    assert problem in str(raised.value)
    assert PRIVATE_CAPTION not in str(raised.value)


def test_a_line_that_is_not_json_is_refused_without_quoting_it(tmp_path: Path) -> None:
    path = tmp_path / "cases.jsonl"
    path.write_text(PRIVATE_CAPTION + "\n", encoding="utf-8")

    with pytest.raises(CaseFileError, match="line 1 is not a valid case: not JSON") as raised:
        load_cases(path, REPOSITORY_ROOT)

    assert PRIVATE_CAPTION not in str(raised.value)


def test_media_inside_the_repository_is_refused(tmp_path: Path) -> None:
    path = write_cases(tmp_path, [case_line(REPOSITORY_ROOT / "README.md")])

    with pytest.raises(CaseFileError, match="outside the repository"):
        load_cases(path, REPOSITORY_ROOT)


@pytest.mark.parametrize(
    ("media", "problem"),
    [
        (Path("relative/cafe.mp4"), "absolute"),
        (Path("/nowhere/sav61/cafe.mp4"), "does not exist"),
    ],
)
def test_media_that_cannot_be_found_is_refused(tmp_path: Path, media: Path, problem: str) -> None:
    path = write_cases(tmp_path, [case_line(media)])

    with pytest.raises(CaseFileError, match=problem):
        load_cases(path, REPOSITORY_ROOT)


@pytest.mark.parametrize("name", ["notes.txt", "clip.mov", "poster.png"])
def test_media_the_fetch_step_does_not_store_is_refused(tmp_path: Path, name: str) -> None:
    path = write_cases(tmp_path, [case_line(write_media(tmp_path / "m", name))])

    with pytest.raises(CaseFileError, match="what the fetch step stores"):
        load_cases(path, REPOSITORY_ROOT)


def test_repeated_case_ids_are_refused(tmp_path: Path) -> None:
    media = write_media(tmp_path / "m")
    path = write_cases(tmp_path, [case_line(media), case_line(media)])

    with pytest.raises(CaseFileError, match="repeated: cafe-sign-only"):
        load_cases(path, REPOSITORY_ROOT)


def test_an_empty_or_missing_file_is_refused(tmp_path: Path) -> None:
    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n", encoding="utf-8")

    with pytest.raises(CaseFileError, match="no cases"):
        load_cases(empty, REPOSITORY_ROOT)
    with pytest.raises(CaseFileError, match="cannot be read"):
        load_cases(tmp_path / "missing.jsonl", REPOSITORY_ROOT)


def test_the_committed_example_line_is_a_valid_case() -> None:
    lines = (SPIKE_FOLDER / "cases.example.jsonl").read_text(encoding="utf-8").splitlines()

    (case,) = [VideoCase.model_validate_json(line) for line in lines if line.strip()]

    assert not case.media_path.is_relative_to(REPOSITORY_ROOT)


def test_the_committed_schema_matches_the_case_model() -> None:
    committed = json.loads((SPIKE_FOLDER / "cases.schema.json").read_text(encoding="utf-8"))

    assert committed == VideoCase.model_json_schema()
