"""Signup's fixed replies and the payloads of the confirmation buttons."""

import uuid
from datetime import timedelta

import pytest

from app.agent.replies.deletion import DELETION_CONFIRM_PAYLOAD
from app.agent.replies.messenger import MAX_QUICK_REPLY_TITLE_CHARACTERS
from app.signup.replies import (
    NO_BUTTON,
    YES_BUTTON,
    SignupAnswer,
    SignupReplies,
    SignupReply,
    SignupTap,
    read_signup_tap,
    signup_payload,
)

SIGNUP_URL = "https://signup.example.test/"
REQUEST_ID = uuid.UUID("5b7a2c1e-0000-4000-8000-000000000001")
FIXED_REPLIES = [reply for reply in SignupReply if reply is not SignupReply.CONFIRM_LINK]
REPLIES_WITH_THE_LINK = (
    SignupReply.INVITE,
    SignupReply.INVITE_AFTER_SHARE,
    SignupReply.CODE_NOT_WORKING,
    SignupReply.CODE_USED,
    SignupReply.NOT_OPEN,
    SignupReply.FINISH_ON_WEBSITE,
)


@pytest.fixture
def replies() -> SignupReplies:
    return SignupReplies(SIGNUP_URL, timedelta(minutes=10))


@pytest.mark.parametrize("answer", list(SignupAnswer))
def test_a_button_payload_reads_back_as_the_same_tap(answer: SignupAnswer) -> None:
    payload = signup_payload(answer, REQUEST_ID)

    assert read_signup_tap(payload) == SignupTap(answer, REQUEST_ID)


@pytest.mark.parametrize(
    "payload",
    [
        None,
        DELETION_CONFIRM_PAYLOAD,
        f"savely:signup:maybe:{REQUEST_ID}",
        f"savely:signup:yes:{REQUEST_ID}:extra",
        f"x-savely:signup:yes:{REQUEST_ID}",
        "savely:signup:yes:not-a-uuid",
        "savely:signup:yes",
    ],
)
def test_a_payload_that_is_not_signups_is_not_a_tap(payload: str | None) -> None:
    assert read_signup_tap(payload) is None


@pytest.mark.parametrize("reply", REPLIES_WITH_THE_LINK)
def test_replies_that_send_the_user_to_the_website_carry_its_address(
    replies: SignupReplies, reply: SignupReply
) -> None:
    assert replies.fixed(reply).text.endswith(SIGNUP_URL)


@pytest.mark.parametrize("reply", FIXED_REPLIES)
def test_every_fixed_reply_is_a_plain_message(replies: SignupReplies, reply: SignupReply) -> None:
    message = replies.fixed(reply)

    assert message.text.strip()
    assert message.quick_replies == ()


def test_the_invitation_also_speaks_to_someone_who_deleted_their_data(
    replies: SignupReplies,
) -> None:
    assert "deleted your data" in replies.fixed(SignupReply.INVITE).text


def test_code_lifetime_is_shown_in_whole_minutes_rounded_up() -> None:
    replies = SignupReplies(SIGNUP_URL, timedelta(seconds=90))

    assert "2 minutes" in replies.fixed(SignupReply.CODE_NOT_WORKING).text


def test_confirmation_names_the_masked_email_and_answers_only_its_request(
    replies: SignupReplies,
) -> None:
    message = replies.confirm_link("j***@g***.com", REQUEST_ID)

    assert "j***@g***.com" in message.text
    assert [
        (button.title, read_signup_tap(button.payload)) for button in message.quick_replies
    ] == [
        (YES_BUTTON, SignupTap(SignupAnswer.YES, REQUEST_ID)),
        (NO_BUTTON, SignupTap(SignupAnswer.NO, REQUEST_ID)),
    ]
    assert all(
        len(button.title) <= MAX_QUICK_REPLY_TITLE_CHARACTERS for button in message.quick_replies
    )


def test_the_confirmation_cannot_be_built_without_a_request(replies: SignupReplies) -> None:
    with pytest.raises(ValueError, match="needs a request"):
        replies.fixed(SignupReply.CONFIRM_LINK)
