"""A person's judgments of pending name checks, applied offline to a finished run.

A free-text answer on a case labelled "no name" (a post without a type, such as
sport or music) can name a team or a player in any sentence. The spike can't
tell a name from other words without a model judge, which is not part of this
comparison, so the check stays `PENDING` until a person reads the answer in
`report.md` and writes a judgment. Re-scoring (`--rescore`) applies them and
writes new reports; nothing is sent anywhere.

One judgment per line of a JSON Lines file kept outside the repository, for
example:

    {"case_id": "match-01", "model_id": "google/gemini-3.5-flash-lite", "run": 2,
     "invented_name": true, "note": "names two teams the video doesn't show"}

A judgment can only settle a pending check: an automatic result is never
overwritten, and a judgment that matches no pending check is an error.
"""

import json
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

from scripts.spikes.video_models.runner import Attempt
from scripts.spikes.video_models.scoring import NameCheck

AttemptKey = tuple[str, str, int]


class JudgmentError(ValueError):
    """The judgments cannot be used: missing, malformed, repeated or matching nothing pending."""


class NameJudgment(BaseModel):
    """A person's reading of one answer.

    Attributes:
        case_id: The case.
        model_id: The candidate model.
        run: Which run, from 1.
        invented_name: Whether the answer names a thing the post doesn't show.
        note: Why, for the record.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    case_id: Annotated[str, StringConstraints(min_length=1)]
    model_id: Annotated[str, StringConstraints(min_length=1)]
    run: int = Field(ge=1)
    invented_name: bool
    note: str = ""

    @property
    def key(self) -> AttemptKey:
        """Return the attempt this judgment is about."""
        return (self.case_id, self.model_id, self.run)


def load_judgments(path: Path, repository_root: Path) -> tuple[NameJudgment, ...]:
    """Read and check a judgments file.

    Args:
        path: The JSON Lines file, outside the repository. Blank lines are skipped.
        repository_root: The repository; a file inside it is refused.

    Returns:
        The judgments, in file order.

    Raises:
        JudgmentError: If the file is inside the repository or cannot be read, a
            line is not a valid judgment, or one attempt is judged twice. The
            message names the line, never its content.
    """
    if path.resolve().is_relative_to(repository_root):
        raise JudgmentError("judgments must stay outside the repository")
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise JudgmentError("the judgments file cannot be read") from error
    judgments = [
        _parse_line(line, number) for number, line in enumerate(lines, start=1) if line.strip()
    ]
    keys = [judgment.key for judgment in judgments]
    repeated = sorted({key for key in keys if keys.count(key) > 1})
    if repeated:
        raise JudgmentError(f"an attempt is judged twice: {_label(repeated[0])}")
    return tuple(judgments)


def apply_judgments(
    attempts: Sequence[Attempt], judgments: Sequence[NameJudgment]
) -> list[Attempt]:
    """Settle pending name checks with a person's judgments.

    Args:
        attempts: Every attempt of a finished run.
        judgments: The judgments to apply.

    Returns:
        The attempts, in the same order, with each judged check set to
        `INVENTED` or `CLEAN`. Checks without a judgment stay `PENDING`.

    Raises:
        JudgmentError: If a judgment matches no attempt with a pending check.
    """
    pending = {
        (attempt.case_id, attempt.model_id, attempt.run)
        for attempt in attempts
        if attempt.score is not None and attempt.score.hallucinated_name is NameCheck.PENDING
    }
    by_key = {judgment.key: judgment for judgment in judgments}
    unmatched = sorted(set(by_key) - pending)
    if unmatched:
        raise JudgmentError(f"a judgment matches no pending name check: {_label(unmatched[0])}")
    return [_judged(attempt, by_key) for attempt in attempts]


def _judged(attempt: Attempt, by_key: dict[AttemptKey, NameJudgment]) -> Attempt:
    judgment = by_key.get((attempt.case_id, attempt.model_id, attempt.run))
    if judgment is None or attempt.score is None:
        return attempt
    check = NameCheck.INVENTED if judgment.invented_name else NameCheck.CLEAN
    return replace(attempt, score=replace(attempt.score, hallucinated_name=check))


def _parse_line(line: str, number: int) -> NameJudgment:
    try:
        return NameJudgment.model_validate(json.loads(line))
    except json.JSONDecodeError:
        raise JudgmentError(f"line {number} is not a valid judgment: not JSON") from None
    except ValidationError as error:
        fields = ", ".join(
            ".".join(map(str, issue["loc"])) or "line"
            for issue in error.errors(include_input=False, include_url=False)
        )
        raise JudgmentError(f"line {number} is not a valid judgment: check {fields}") from None


def _label(key: AttemptKey) -> str:
    case_id, model_id, run = key
    return f"case {case_id}, model {model_id}, run {run}"
