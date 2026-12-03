import pytest

from app.auth.base import AuthProviderError, InvalidCodeError, SessionInvalidError
from app.auth.fakes import FAKE_EMAIL_CODE, FakeAuthProvider

EMAIL = "synthetic.user@example.test"


async def test_the_fake_signs_in_with_its_code_and_keeps_one_account_per_email() -> None:
    provider = FakeAuthProvider()

    first = await provider.send_email_code(EMAIL)
    again = await provider.send_email_code(EMAIL)
    signed_in = await provider.sign_in_with_code(first.method_id, FAKE_EMAIL_CODE, 30)

    assert first == again
    assert signed_in.session.provider_user_id == first.provider_user_id
    assert signed_in.session.email == EMAIL
    assert await provider.verify_session(signed_in.session_token) == signed_in.session
    assert provider.sent_emails == [EMAIL, EMAIL]


async def test_the_fake_refuses_a_wrong_code_and_a_revoked_session() -> None:
    provider = FakeAuthProvider()
    sent = await provider.send_email_code(EMAIL)

    with pytest.raises(InvalidCodeError):
        await provider.sign_in_with_code(sent.method_id, "999999", 30)
    signed_in = await provider.sign_in_with_code(sent.method_id, FAKE_EMAIL_CODE, 30)
    await provider.revoke_session(signed_in.session_token)
    with pytest.raises(SessionInvalidError):
        await provider.verify_session(signed_in.session_token)


async def test_a_scripted_failure_is_raised_once() -> None:
    provider = FakeAuthProvider(fail_next={"send_email_code": AuthProviderError("down")})

    with pytest.raises(AuthProviderError, match="down"):
        await provider.send_email_code(EMAIL)
    await provider.send_email_code(EMAIL)


async def test_deleting_an_account_ends_its_sessions_and_the_email_gets_a_new_one() -> None:
    provider = FakeAuthProvider()
    sent = await provider.send_email_code(EMAIL)
    signed_in = await provider.sign_in_with_code(sent.method_id, FAKE_EMAIL_CODE, 30)

    await provider.delete_user(sent.provider_user_id)

    with pytest.raises(SessionInvalidError):
        await provider.verify_session(signed_in.session_token)
    assert (await provider.send_email_code(EMAIL)).provider_user_id != sent.provider_user_id
    assert provider.deleted_users == [sent.provider_user_id]
