"""The Instagram side of a pairing in the database: claims, confirmations and cancellations."""

import asyncio
import uuid
from datetime import timedelta

import pytest
from sqlalchemy import URL, delete
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from app.db.models import PairingRequest, PairingStatus
from app.signup.codes import pairing_code_digest
from app.signup.repository import (
    AnswerOutcome,
    Claim,
    ClaimOutcome,
    cancel_on_instagram,
    claim_pairing_request,
    confirm_on_instagram,
    find_masked_email,
    is_linked,
    record_claimed_handle,
)
from tests.signup.support import (
    MASKED_EMAIL,
    NOW,
    PLATFORM,
    PROVIDER,
    add_linked_account,
    add_pairing_request,
    add_web_identity,
    new_code,
    new_provider_user_id,
    new_sender,
)

SENDER_ID = "1000000000000101"
OTHER_SENDER_ID = "1000000000000102"
AFTER_EXPIRY = NOW + timedelta(hours=1)


async def claim(session: AsyncSession, code: str, sender_id: str = SENDER_ID) -> ClaimOutcome:
    result = await claim_pairing_request(
        session, pairing_code_digest(code), PLATFORM, sender_id, NOW
    )
    return result.outcome


async def test_a_sender_with_a_platform_account_is_linked(db_session: AsyncSession) -> None:
    await add_linked_account(db_session, SENDER_ID)

    assert await is_linked(db_session, PLATFORM, SENDER_ID)
    assert not await is_linked(db_session, PLATFORM, OTHER_SENDER_ID)


async def test_the_first_sender_of_an_open_code_claims_it(db_session: AsyncSession) -> None:
    code = new_code()
    request = await add_pairing_request(db_session, code)

    result = await claim_pairing_request(
        db_session, pairing_code_digest(code), PLATFORM, SENDER_ID, NOW
    )

    assert (result.outcome, result.request_id) == (ClaimOutcome.CLAIMED, request.id)
    assert request.status == PairingStatus.CLAIMED
    assert (request.claimed_platform, request.claimed_platform_user_id) == (PLATFORM, SENDER_ID)


async def test_the_same_sender_sending_the_code_again_gets_the_same_claim(
    db_session: AsyncSession,
) -> None:
    code = new_code()
    request = await add_pairing_request(db_session, code)
    await claim(db_session, code)

    result = await claim_pairing_request(
        db_session, pairing_code_digest(code), PLATFORM, SENDER_ID, NOW
    )

    assert (result.outcome, result.request_id) == (ClaimOutcome.CLAIMED, request.id)


async def test_a_second_sender_cannot_take_a_claimed_code(db_session: AsyncSession) -> None:
    code = new_code()
    request = await add_pairing_request(db_session, code)
    await claim(db_session, code)

    assert await claim(db_session, code, OTHER_SENDER_ID) is ClaimOutcome.USED
    assert request.claimed_platform_user_id == SENDER_ID


async def test_an_unknown_code_is_not_found(db_session: AsyncSession) -> None:
    assert await claim(db_session, new_code()) is ClaimOutcome.NOT_FOUND


async def test_an_expired_code_cannot_be_claimed_and_its_request_expires(
    db_session: AsyncSession,
) -> None:
    code = new_code()
    request = await add_pairing_request(db_session, code, expires_at=NOW)

    assert await claim(db_session, code) is ClaimOutcome.EXPIRED
    assert request.status == PairingStatus.EXPIRED
    assert request.claimed_platform_user_id is None


@pytest.mark.parametrize("status", [PairingStatus.CANCELLED, PairingStatus.LINKED])
async def test_a_finished_request_cannot_be_claimed(
    db_session: AsyncSession, status: PairingStatus
) -> None:
    code = new_code()
    await add_pairing_request(db_session, code, status=status, claimed_by=OTHER_SENDER_ID)

    assert await claim(db_session, code) is ClaimOutcome.USED


async def test_yes_confirms_the_senders_claim_once(db_session: AsyncSession) -> None:
    request = await add_pairing_request(
        db_session, new_code(), status=PairingStatus.CLAIMED, claimed_by=SENDER_ID
    )

    first = await confirm_on_instagram(db_session, request.id, PLATFORM, SENDER_ID, NOW, PROVIDER)
    second = await confirm_on_instagram(
        db_session, request.id, PLATFORM, SENDER_ID, NOW + timedelta(minutes=1), PROVIDER
    )

    assert (first, second) == (AnswerOutcome.CONFIRMED, AnswerOutcome.CONFIRMED)
    assert request.instagram_confirmed_at == NOW
    assert request.status == PairingStatus.CLAIMED


async def test_yes_from_another_sender_changes_nothing(db_session: AsyncSession) -> None:
    request = await add_pairing_request(
        db_session, new_code(), status=PairingStatus.CLAIMED, claimed_by=SENDER_ID
    )

    outcome = await confirm_on_instagram(
        db_session, request.id, PLATFORM, OTHER_SENDER_ID, NOW, PROVIDER
    )

    assert outcome is AnswerOutcome.NOT_OPEN
    assert request.instagram_confirmed_at is None


async def test_yes_after_expiry_is_refused_and_expires_the_request(
    db_session: AsyncSession,
) -> None:
    request = await add_pairing_request(
        db_session, new_code(), status=PairingStatus.CLAIMED, claimed_by=SENDER_ID
    )

    outcome = await confirm_on_instagram(
        db_session, request.id, PLATFORM, SENDER_ID, AFTER_EXPIRY, PROVIDER
    )

    assert outcome is AnswerOutcome.NOT_OPEN
    assert request.status == PairingStatus.EXPIRED
    assert request.instagram_confirmed_at is None


async def test_yes_for_an_unknown_request_is_refused(db_session: AsyncSession) -> None:
    outcome = await confirm_on_instagram(
        db_session, uuid.uuid4(), PLATFORM, SENDER_ID, NOW, PROVIDER
    )

    assert outcome is AnswerOutcome.NOT_OPEN


async def test_no_cancels_the_senders_claim_and_a_repeat_says_the_same(
    db_session: AsyncSession,
) -> None:
    request = await add_pairing_request(
        db_session, new_code(), status=PairingStatus.CLAIMED, claimed_by=SENDER_ID
    )

    first = await cancel_on_instagram(db_session, request.id, PLATFORM, SENDER_ID, NOW)
    second = await cancel_on_instagram(db_session, request.id, PLATFORM, SENDER_ID, NOW)

    assert (first, second) == (AnswerOutcome.CANCELLED, AnswerOutcome.CANCELLED)
    assert request.status == PairingStatus.CANCELLED


async def test_yes_after_no_is_refused(db_session: AsyncSession) -> None:
    request = await add_pairing_request(
        db_session, new_code(), status=PairingStatus.CLAIMED, claimed_by=SENDER_ID
    )
    await cancel_on_instagram(db_session, request.id, PLATFORM, SENDER_ID, NOW)

    outcome = await confirm_on_instagram(db_session, request.id, PLATFORM, SENDER_ID, NOW, PROVIDER)

    assert outcome is AnswerOutcome.NOT_OPEN
    assert request.instagram_confirmed_at is None


@pytest.mark.parametrize(
    ("status", "sender_id"),
    [(PairingStatus.LINKED, SENDER_ID), (PairingStatus.CLAIMED, OTHER_SENDER_ID)],
)
async def test_no_cannot_cancel_a_linked_request_or_someone_elses(
    db_session: AsyncSession, status: PairingStatus, sender_id: str
) -> None:
    request = await add_pairing_request(db_session, new_code(), status=status, claimed_by=SENDER_ID)

    outcome = await cancel_on_instagram(db_session, request.id, PLATFORM, sender_id, NOW)

    assert outcome is AnswerOutcome.NOT_OPEN
    assert request.status == status


async def test_the_masked_email_is_given_only_to_the_claiming_sender_before_expiry(
    db_session: AsyncSession,
) -> None:
    request = await add_pairing_request(
        db_session, new_code(), status=PairingStatus.CLAIMED, claimed_by=SENDER_ID
    )

    assert await find_masked_email(db_session, request.id, PLATFORM, SENDER_ID, NOW) == MASKED_EMAIL
    assert await find_masked_email(db_session, request.id, PLATFORM, OTHER_SENDER_ID, NOW) is None
    assert (
        await find_masked_email(db_session, request.id, PLATFORM, SENDER_ID, AFTER_EXPIRY) is None
    )


async def test_the_handle_is_kept_only_on_an_open_claim_of_that_sender(
    db_session: AsyncSession,
) -> None:
    request = await add_pairing_request(
        db_session, new_code(), status=PairingStatus.CLAIMED, claimed_by=SENDER_ID
    )

    assert not await record_claimed_handle(
        db_session, request.id, PLATFORM, OTHER_SENDER_ID, "intruder", NOW
    )
    assert await record_claimed_handle(db_session, request.id, PLATFORM, SENDER_ID, "fan", NOW)
    assert request.claimed_handle == "fan"


async def test_two_senders_claiming_one_code_at_once_leave_exactly_one_claim(
    migrated_database_url: URL,
) -> None:
    # Separate connections, so the two claims really run in parallel transactions.
    engine = create_async_engine(migrated_database_url, poolclass=NullPool)
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    code = new_code()
    async with sessions.begin() as session:
        request_id = (await add_pairing_request(session, code)).id

    async def claim_as(sender_id: str) -> ClaimOutcome:
        async with sessions.begin() as session:
            return await claim(session, code, sender_id)

    try:
        outcomes = await asyncio.gather(claim_as(SENDER_ID), claim_as(OTHER_SENDER_ID))
    finally:
        async with sessions.begin() as session:
            await session.execute(delete(PairingRequest).where(PairingRequest.id == request_id))
        await engine.dispose()

    assert sorted(outcomes) == sorted([ClaimOutcome.CLAIMED, ClaimOutcome.USED])


async def test_a_sender_whose_account_has_an_email_claims_nothing(
    db_session: AsyncSession,
) -> None:
    sender_id = new_sender()
    user_id = await add_linked_account(db_session, sender_id)
    await add_web_identity(db_session, user_id, new_provider_user_id())
    code = new_code()
    request = await add_pairing_request(db_session, code)

    claim = await claim_pairing_request(
        db_session, pairing_code_digest(code), PLATFORM, sender_id, NOW
    )

    assert claim == Claim(ClaimOutcome.ALREADY_LINKED)
    assert request.status == PairingStatus.OPEN


async def test_a_grandfathered_sender_without_an_email_can_claim(db_session: AsyncSession) -> None:
    sender_id = new_sender()
    await add_linked_account(db_session, sender_id)
    code = new_code()
    request = await add_pairing_request(db_session, code)

    claim = await claim_pairing_request(
        db_session, pairing_code_digest(code), PLATFORM, sender_id, NOW
    )

    assert claim == Claim(ClaimOutcome.CLAIMED, request.id)


async def test_yes_after_the_websites_confirmation_links(db_session: AsyncSession) -> None:
    sender_id = new_sender()
    request = await add_pairing_request(
        db_session,
        new_code(),
        status=PairingStatus.CLAIMED,
        claimed_by=sender_id,
        handle="synthetic.handle",
        web_confirmed_at=NOW,
    )

    first = await confirm_on_instagram(db_session, request.id, PLATFORM, sender_id, NOW, PROVIDER)
    again = await confirm_on_instagram(db_session, request.id, PLATFORM, sender_id, NOW, PROVIDER)
    stranger = await confirm_on_instagram(
        db_session, request.id, PLATFORM, new_sender(), NOW, PROVIDER
    )

    assert (first, again) == (AnswerOutcome.LINKED, AnswerOutcome.LINKED)
    assert stranger is AnswerOutcome.NOT_OPEN
    assert request.status == PairingStatus.LINKED
    assert await is_linked(db_session, PLATFORM, sender_id)
