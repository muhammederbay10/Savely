"""The model's "delete my data" wording is checked by its structure, in any language.

No word is read: the checks look at empty parts, placeholders, digits and
lengths only (decision record 0020). Every text is synthetic.
"""

import pytest

from app.agent.replies.deletion import (
    DELETION_CONFIRM_PAYLOAD,
    PROVIDER_DELETION_PENDING_TEXT,
    WARNING_SIGN,
    DeletionWording,
    DeletionWordingProblem,
    confirms_deletion,
    with_provider_deletion_pending,
)
from app.agent.replies.messenger import MAX_QUICK_REPLY_TITLE_CHARACTERS, MAX_TEXT_BYTES

MINUTES = 10
ARABIC = DeletionWording(
    deletes="سيتم حذف كل محفوظاتك ووسائطها ومحادثتنا وملفك الشخصي.",
    warning="لا يمكن التراجع عن ذلك.",
    confirm="للتأكيد اضغط «{button}» خلال {minutes} دقائق؛ أي رسالة أخرى تلغي الطلب.",
    button="نعم، احذف",
    done="تم حذف كل بياناتك. إذا كتبت مرة أخرى ستبدأ من جديد.",
)
GERMAN = DeletionWording(
    deletes="Das löscht alle deine Speicherungen, ihre Medien, unseren Chat und dein Profil.",
    warning="Das kann nicht rückgängig gemacht werden.",
    confirm="Tippe innerhalb von {minutes} Minuten auf „{button}“; alles andere bricht ab.",
    button="Ja, löschen",
    done="Erledigt: Alle deine Daten sind gelöscht.",
)


@pytest.mark.parametrize("wording", [ARABIC, GERMAN], ids=["ar", "de"])
def test_wording_in_any_language_is_accepted(wording: DeletionWording) -> None:
    assert wording.problem(MINUTES) is None


def test_the_question_shows_the_real_time_limit_the_warning_and_the_button() -> None:
    question = GERMAN.question(MINUTES)

    deletes, warning, confirm = question.text.split("\n\n")
    assert deletes == GERMAN.deletes
    assert warning == f"{WARNING_SIGN} {GERMAN.warning}"
    assert confirm == "Tippe innerhalb von 10 Minuten auf „Ja, löschen“; alles andere bricht ab."
    (button,) = question.quick_replies
    assert (button.title, button.payload) == ("Ja, löschen", DELETION_CONFIRM_PAYLOAD)


@pytest.mark.parametrize(
    ("payload", "confirms"),
    [
        (DELETION_CONFIRM_PAYLOAD, True),
        (None, False),
        ("yes", False),
        ("Yes, delete", False),
        (GERMAN.button, False),
        ("نعم", False),
        (f"{DELETION_CONFIRM_PAYLOAD} ", False),
    ],
)
def test_only_the_buttons_payload_confirms_whatever_the_words(
    payload: str | None, confirms: bool
) -> None:
    assert confirms_deletion(payload) is confirms


@pytest.mark.parametrize(
    ("changes", "problem"),
    [
        ({"warning": "   "}, DeletionWordingProblem.EMPTY_PART),
        ({"done": ""}, DeletionWordingProblem.EMPTY_PART),
        ({"confirm": "Tap {button} soon."}, DeletionWordingProblem.BAD_PLACEHOLDERS),
        ({"confirm": "Tap within {minutes} minutes."}, DeletionWordingProblem.BAD_PLACEHOLDERS),
        (
            {"confirm": "Tap {button} within {minutes} minutes, {minutes} only."},
            DeletionWordingProblem.BAD_PLACEHOLDERS,
        ),
        (
            {"confirm": "Tap {button} in {minutes:.0} minutes."},
            DeletionWordingProblem.BAD_PLACEHOLDERS,
        ),
        (
            {"confirm": "Tap {button} in {minutes!r} minutes."},
            DeletionWordingProblem.BAD_PLACEHOLDERS,
        ),
        (
            {"confirm": "Tap {button} in {minutes} minutes {"},
            DeletionWordingProblem.BAD_PLACEHOLDERS,
        ),
        (
            {"warning": "It can't be undone within {minutes}."},
            DeletionWordingProblem.BAD_PLACEHOLDERS,
        ),
        ({"done": "Deleted {item}."}, DeletionWordingProblem.BAD_PLACEHOLDERS),
        # Only the code's number may appear, so the model can't state another limit.
        ({"warning": "Gone after 5 minutes."}, DeletionWordingProblem.HAS_DIGITS),
        ({"warning": "لا رجعة فيه بعد \u0665 دقائق"}, DeletionWordingProblem.HAS_DIGITS),
        ({"confirm": "{button} दबाएँ, {minutes} मिनट, ५"}, DeletionWordingProblem.HAS_DIGITS),
        ({"button": "Yes 1"}, DeletionWordingProblem.HAS_DIGITS),
        (
            {"button": "x" * (MAX_QUICK_REPLY_TITLE_CHARACTERS + 1)},
            DeletionWordingProblem.BUTTON_TOO_LONG,
        ),
        ({"deletes": "x" * MAX_TEXT_BYTES}, DeletionWordingProblem.TOO_LONG),
        ({"done": "é" * MAX_TEXT_BYTES}, DeletionWordingProblem.TOO_LONG),
    ],
)
def test_wording_that_breaks_a_rule_is_refused(
    changes: dict[str, str], problem: DeletionWordingProblem
) -> None:
    wording = DeletionWording(**{**GERMAN.__dict__, **changes})

    assert wording.problem(MINUTES) is problem


def test_a_button_of_exactly_the_limit_is_accepted() -> None:
    wording = DeletionWording(
        **{**GERMAN.__dict__, "button": "x" * MAX_QUICK_REPLY_TITLE_CHARACTERS}
    )

    assert wording.problem(MINUTES) is None


def test_the_done_message_is_kept_trimmed() -> None:
    wording = DeletionWording(**{**GERMAN.__dict__, "done": "  Erledigt.  "})

    assert wording.done_text() == "Erledigt."


def test_a_pending_sign_in_deletion_is_added_after_the_models_done_message() -> None:
    text = with_provider_deletion_pending(ARABIC.done_text())

    assert text == f"{ARABIC.done_text()}\n\n{PROVIDER_DELETION_PENDING_TEXT}"


def test_a_done_message_too_long_for_the_pending_line_is_replaced_by_a_short_one() -> None:
    long_done = "x" * MAX_TEXT_BYTES

    text = with_provider_deletion_pending(long_done)

    assert len(text.encode()) <= MAX_TEXT_BYTES
    assert long_done not in text
    assert text.endswith(PROVIDER_DELETION_PENDING_TEXT)
