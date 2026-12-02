import dataclasses

import pytest

from app.agent.replies.messenger import MAX_QUICK_REPLIES, MAX_TEXT_BYTES, QuickReply
from app.agent.replies.templates import (
    ChoiceOption,
    ImportCount,
    ReplyWording,
    ReplyWordingUnavailableError,
    collection_confirmation,
    has_built_in_wording,
    import_progress,
    reply_wording,
    save_note,
    which_one_question,
)

ENGLISH = reply_wording("en")
TURKISH = reply_wording("tr")
# Wording a caller (the response agent, SAV-17) supplies for a language with no
# built-in wording. Japanese stands for any such language.
JAPANESE = ReplyWording(
    saved_to="{collection}に保存しました",
    which_one="どれを保存しましたか",
    none_of_these="どれでもない",
    import_progress="{done}/{total}件をインポートしました…",
    import_progress_with_counts="{done}/{total}件をインポートしました…これまでに{counts}",
    list_separator="、",
)


# --- language --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("language", "expected"),
    [("en", ENGLISH), ("en-GB", ENGLISH), ("tr", TURKISH), ("tr-TR", TURKISH), ("TR", TURKISH)],
)
def test_built_in_wording_is_found_by_the_primary_language_subtag(
    language: str, expected: ReplyWording
) -> None:
    assert has_built_in_wording(language)
    assert reply_wording(language) == expected


@pytest.mark.parametrize("language", ["ja", "ja-JP", "de", "pt_BR"])
def test_language_without_built_in_or_supplied_wording_is_an_explicit_error(
    language: str,
) -> None:
    assert not has_built_in_wording(language)

    with pytest.raises(ReplyWordingUnavailableError) as raised:
        reply_wording(language)

    assert raised.value.language == language


def test_supplied_wording_is_used_for_a_language_without_built_in_wording() -> None:
    assert reply_wording("ja-JP", localized=JAPANESE) is JAPANESE


def test_supplied_wording_takes_precedence_over_built_in_wording() -> None:
    assert reply_wording("en", localized=JAPANESE) is JAPANESE


@pytest.mark.parametrize("language", ["", "  "])
def test_empty_language_is_refused(language: str) -> None:
    with pytest.raises(ValueError, match="language"):
        reply_wording(language)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("saved_to", "{collection} {name}"),  # unknown placeholder
        ("import_progress", "{done} of {total"),  # malformed
        ("which_one", "Which {item}?"),  # no placeholder allowed here
        ("none_of_these", "   "),
        ("list_separator", ""),
        ("saved_to", "Saved"),  # {collection} missing
    ],
)
def test_supplied_wording_with_wrong_placeholders_or_empty_text_is_refused(
    field: str, value: str
) -> None:
    with pytest.raises(ValueError, match=field):
        dataclasses.replace(JAPANESE, **{field: value})


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("saved_to", "Saved to {collection:{unknown}}"),  # nested field: KeyError when rendered
        ("saved_to", "Saved to {collection!z}"),  # invalid conversion: ValueError when rendered
        ("saved_to", "Saved to {collection:.0}"),  # format spec that cuts the name to nothing
        ("saved_to", "Saved to {collection!r}"),  # valid conversion that still changes the value
        ("saved_to", "Saved to {collection:>40}"),  # padding
        ("saved_to", "Saved to {collection[0]}"),  # index: keeps one character
        ("import_progress", "{done.real}/{total}"),  # attribute access
        ("import_progress_with_counts", "{done}/{total}… {counts!s}"),
    ],
)
def test_supplied_wording_allows_only_bare_named_placeholders(field: str, value: str) -> None:
    # Refused when the wording is built, before any message is rendered.
    with pytest.raises(ValueError, match=field):
        dataclasses.replace(JAPANESE, **{field: value})


def test_bare_placeholders_keep_the_whole_caller_value() -> None:
    wording = dataclasses.replace(ENGLISH, saved_to="Saved → {collection} ✓")

    assert collection_confirmation("Spirited Away: 千と千尋の神隠し", wording).text == (
        "Saved → Spirited Away: 千と千尋の神隠し ✓"
    )


# --- save note -------------------------------------------------------------------------------


def test_a_save_note_without_a_collection_says_nothing_about_collections() -> None:
    message = save_note("Saved: White Pizza, a pizza place in Maslak", None)

    assert message.text == "Saved: White Pizza, a pizza place in Maslak"
    assert message.quick_replies == ()
    assert message.reply_to_message_id is None


@pytest.mark.parametrize(
    ("note", "collection", "text"),
    [
        ("Saved: Inception, a sci-fi movie", "Food", "Saved: Inception, a sci-fi movie · 📁 Food"),
        ("保存しました 一蘭、ラーメン店", "勉強", "保存しました 一蘭、ラーメン店 · 📁 勉強"),
        ("تم الحفظ: نصيحة للمذاكرة", "دراسة", "تم الحفظ: نصيحة للمذاكرة · 📁 دراسة"),
    ],
)
def test_a_save_note_shows_the_collection_the_user_named_as_given_with_no_words(
    note: str, collection: str, text: str
) -> None:
    assert save_note(note, collection).text == text


def test_a_save_note_longer_than_one_dm_is_refused() -> None:
    with pytest.raises(ValueError, match="bytes"):
        save_note("a" * MAX_TEXT_BYTES, "Food")


@pytest.mark.parametrize(
    ("wording", "text"),
    [
        (ENGLISH, "Saved to for my Movies collection"),
        (TURKISH, "for my Movies collection koleksiyonuna kaydedildi"),
        (JAPANESE, "for my Movies collectionに保存しました"),
    ],
    ids=["en", "tr", "supplied"],
)
def test_collection_confirmation_is_one_short_message_in_the_users_language(
    wording: ReplyWording, text: str
) -> None:
    message = collection_confirmation("for my Movies collection", wording)

    assert message.text == text
    assert message.quick_replies == ()
    assert message.reply_to_message_id is None


# --- which one? ------------------------------------------------------------------------------


def test_which_one_question_numbers_the_options_and_adds_none_of_these() -> None:
    options = [
        ChoiceOption(label="Kronotrop Bebek", payload="choice:bebek"),
        ChoiceOption(label="Kronotrop Karaköy", payload="choice:karakoy"),
    ]

    message = which_one_question(options, none_payload="choice:none", wording=ENGLISH)

    assert message.text == "Which one did you save?\n1. Kronotrop Bebek\n2. Kronotrop Karaköy"
    assert message.quick_replies == (
        QuickReply(title="1. Kronotrop Bebek", payload="choice:bebek"),
        QuickReply(title="2. Kronotrop Karaköy", payload="choice:karakoy"),
        QuickReply(title="None of these", payload="choice:none"),
    )


def test_which_one_question_in_turkish() -> None:
    options = [ChoiceOption(label="Dune (2021)", payload="tmdb:1")]

    message = which_one_question(options, none_payload="none", wording=TURKISH)

    assert message.text == "Hangisini kaydettin?\n1. Dune (2021)"
    assert message.quick_replies[-1] == QuickReply(title="Hiçbiri", payload="none")


@pytest.mark.parametrize("count", [0, MAX_QUICK_REPLIES])
def test_which_one_question_needs_room_for_every_button(count: int) -> None:
    options = [ChoiceOption(label=f"Option {n}", payload=str(n)) for n in range(count)]

    with pytest.raises(ValueError, match="options"):
        which_one_question(options, none_payload="none", wording=ENGLISH)


def test_which_one_question_accepts_as_many_options_as_buttons_allow() -> None:
    options = [ChoiceOption(label=f"Option {n}", payload=str(n)) for n in range(12)]

    message = which_one_question(options, none_payload="none", wording=ENGLISH)

    assert len(message.quick_replies) == MAX_QUICK_REPLIES


# --- import progress -------------------------------------------------------------------------


def test_import_progress_lists_what_was_found_so_far() -> None:
    counts = [
        ImportCount(label="places", count=61),
        ImportCount(label="movies", count=40),
        ImportCount(label="study posts", count=25),
        ImportCount(label="recipes", count=0),
    ]

    message = import_progress(230, 500, counts, ENGLISH)

    assert message.text == "Imported 230/500… 61 places, 40 movies, 25 study posts so far"


def test_import_progress_in_turkish_and_without_counts() -> None:
    counts = [ImportCount(label="mekan", count=3)]

    assert import_progress(5, 500, counts, TURKISH).text == (
        "5/500 içe aktarıldı… şu ana kadar 3 mekan"
    )
    assert import_progress(0, 500, [], TURKISH).text == "0/500 içe aktarıldı…"
    assert import_progress(0, 500, [], ENGLISH).text == "Imported 0/500…"


@pytest.mark.parametrize(("done", "total"), [(-1, 10), (11, 10)])
def test_import_progress_refuses_impossible_numbers(done: int, total: int) -> None:
    with pytest.raises(ValueError, match="done"):
        import_progress(done, total, [], ENGLISH)


# --- a third language, through supplied wording ----------------------------------------------


def test_every_template_uses_supplied_wording_for_a_third_language() -> None:
    wording = reply_wording("ja", localized=JAPANESE)
    options = [
        ChoiceOption(label="一蘭 渋谷店", payload="a"),
        ChoiceOption(label="一蘭 新宿店", payload="b"),
    ]
    counts = [ImportCount(label="件のお店", count=12), ImportCount(label="本の映画", count=3)]

    assert collection_confirmation("映画", wording).text == "映画に保存しました"
    question = which_one_question(options, none_payload="none", wording=wording)
    assert question.text == "どれを保存しましたか\n1. 一蘭 渋谷店\n2. 一蘭 新宿店"
    assert [button.title for button in question.quick_replies] == [
        "1. 一蘭 渋谷店",
        "2. 一蘭 新宿店",
        "どれでもない",
    ]
    assert import_progress(40, 100, counts, wording).text == (
        "40/100件をインポートしました…これまでに12 件のお店、3 本の映画"
    )
