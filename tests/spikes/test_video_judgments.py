import json
from dataclasses import replace
from pathlib import Path

import pytest

from scripts.spikes.video_models import judgments as judgments_module
from scripts.spikes.video_models.judgments import (
    JudgmentError,
    NameJudgment,
    apply_judgments,
    load_judgments,
)
from scripts.spikes.video_models.runner import (
    Attempt,
    AttemptOutcome,
    CallRecord,
    ChargeSource,
    Step,
)
from scripts.spikes.video_models.scoring import AnswerScore, NameCheck
from scripts.spikes.video_models.settings import BASELINE_MODEL_ID, REPOSITORY_ROOT

INVENTED_TEAM = {"summary": "Galatasaray beat Fenerbahçe 3-1.", "category": "football match"}


def pending_attempt(run: int = 1) -> Attempt:
    return Attempt(
        case_id="match",
        model_id=BASELINE_MODEL_ID,
        run=run,
        outcome=AttemptOutcome.ANSWERED,
        failed_step=None,
        inferred_type="none",
        calls=(
            CallRecord(Step.TYPE, 0.5, 0.0004, ChargeSource.MEASURED, BASELINE_MODEL_ID, None),
            CallRecord(Step.EXTRACTION, 1.0, 0.001, ChargeSource.MEASURED, BASELINE_MODEL_ID, None),
        ),
        error=None,
        answer={**INVENTED_TEAM, "tags": []},
        score=AnswerScore(
            name_correct=None,
            hallucinated_name=NameCheck.PENDING,
            category_correct=True,
            area_correct=None,
        ),
    )


def write_judgments(folder: Path, lines: list[dict[str, object]]) -> Path:
    path = folder / "judgments.jsonl"
    path.write_text("\n".join(json.dumps(line) for line in lines) + "\n", encoding="utf-8")
    return path


def judgment(run: int = 1, invented: bool = True) -> dict[str, object]:
    return {
        "case_id": "match",
        "model_id": BASELINE_MODEL_ID,
        "run": run,
        "invented_name": invented,
        "note": "names two teams the video doesn't show",
    }


def test_a_judgment_scores_a_pending_name_check(tmp_path: Path) -> None:
    attempts = [pending_attempt(1), pending_attempt(2), pending_attempt(3)]
    path = write_judgments(tmp_path, [judgment(1, invented=True), judgment(2, invented=False)])

    judged = apply_judgments(attempts, load_judgments(path, REPOSITORY_ROOT))

    checks = [item.score.hallucinated_name for item in judged if item.score is not None]
    assert checks == [NameCheck.INVENTED, NameCheck.CLEAN, NameCheck.PENDING]


def test_a_judgment_for_no_pending_check_is_refused(tmp_path: Path) -> None:
    scored = pending_attempt()
    assert scored.score is not None
    automatic = replace(scored, score=replace(scored.score, hallucinated_name=NameCheck.CLEAN))

    with pytest.raises(JudgmentError, match="no pending name check"):
        apply_judgments(
            [automatic], load_judgments(write_judgments(tmp_path, [judgment()]), REPOSITORY_ROOT)
        )
    with pytest.raises(JudgmentError, match="no pending name check"):
        apply_judgments(
            [pending_attempt()],
            load_judgments(write_judgments(tmp_path, [judgment(run=7)]), REPOSITORY_ROOT),
        )


def test_two_judgments_of_one_attempt_are_refused(tmp_path: Path) -> None:
    path = write_judgments(tmp_path, [judgment(), judgment(invented=False)])

    with pytest.raises(JudgmentError, match="judged twice"):
        load_judgments(path, REPOSITORY_ROOT)


def test_a_malformed_judgment_names_its_line_but_not_its_content(tmp_path: Path) -> None:
    path = write_judgments(tmp_path, [{**judgment(), "invented_name": "Galatasaray"}])

    with pytest.raises(JudgmentError, match="line 1") as raised:
        load_judgments(path, REPOSITORY_ROOT)

    assert "Galatasaray" not in str(raised.value)


def test_judgments_inside_the_repository_are_refused() -> None:
    with pytest.raises(JudgmentError, match="outside the repository"):
        load_judgments(REPOSITORY_ROOT / "judgments.jsonl", REPOSITORY_ROOT)


def test_the_committed_example_line_is_a_valid_judgment() -> None:
    example = Path(judgments_module.__file__).parent / "judgments.example.jsonl"
    lines = example.read_text(encoding="utf-8").splitlines()

    (judgment_line,) = [NameJudgment.model_validate_json(line) for line in lines if line.strip()]

    assert judgment_line.invented_name is True
