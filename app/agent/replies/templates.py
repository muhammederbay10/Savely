"""The bot's save-flow DMs: the save note's layout and the fixed wording.

**The save note** says what was saved, for example "Saved: White Pizza, a
pizza place in Maslak". The text model writes it in the user's language with
the extraction, from the post's own facts (`app.pipeline.steps.extract`,
decision record 0021), so it has no fixed wording here. This module only adds
the collection the user named, as values and the bot's layout, with no words
(`save_note`), and holds the short English note sent when the model wrote none
(`FALLBACK_SAVE_NOTE`).

**Fixed wording.** Three messages still have it: the collection confirmation,
the "which one?" question and import progress (`docs/ARCHITECTURE.md` §3.1
and §3.3, decision record 0018). They are sent around a save, not as the
answer to a question. Everything the bot says in a chat answer, the "delete my
data" question and its "done" message included, is written by the response
agent in the user's language (decision record 0020). The one fixed line
outside the save flow's wording is the English error message
(`EMERGENCY_ERROR_TEXT`), sent by the chat worker, and in place of a failed-save
notice, when the model itself failed (SAV-46).

**Caller contract.** Every fixed-wording template takes a `ReplyWording`: the
bot's own words in the user's language. Get it with
`reply_wording(language, localized)`:

- `localized`, when given, is used as it is. This is how any language is
  served: the caller supplies wording for a language with no built-in wording.
- Otherwise built-in wording is used when it exists (English and Turkish).
- Otherwise `ReplyWordingUnavailableError` is raised. A user is never silently
  answered in another language (decision record 0005); the caller decides.

Every value the caller passes, such as a collection, an option label or a
count label, is shown exactly as given, never translated or mapped to a fixed
list (decision record 0005).
"""

import string
from collections.abc import Sequence
from dataclasses import dataclass, fields
from typing import Final

from app.agent.replies.messenger import MAX_QUICK_REPLIES, OutgoingMessage, QuickReply

# Sent when the model that would write a message failed: a chat answer, or the
# notice of a failed save (SAV-46). The model may be what failed, so it can't
# write this line: it is fixed, and in English for every user (record 0020).
EMERGENCY_ERROR_TEXT: Final = (
    "Sorry, something went wrong on my side. Please try again in a few minutes."
)


# Joins the parts of one line ("Saved: Kronotrop, a café in Bebek · 📁 Food").
# The middle dot is the bot's own layout, used in every language.
SEPARATOR: Final = " · "
# Marks the collection the user named in a save note. A symbol, not a word, so the
# note needs no wording in any language and never reads like an Instagram collection
# label the bot can't know (decision records 0003 and 0021).
COLLECTION_MARK: Final = "📁"
# The language of save-flow messages while the user's own is unknown (owner, SAV-14).
FALLBACK_LANGUAGE: Final = "en"
# The save note when the model wrote none, or one that can't be sent (owner, SAV-45).
FALLBACK_SAVE_NOTE: Final = "Saved"
_LANGUAGE_SUBTAG_SEPARATORS: Final = ("-", "_")

# The placeholders each wording field must contain, exactly. Fields not listed
# take none.
_PLACEHOLDERS: Final[dict[str, frozenset[str]]] = {
    "saved_to": frozenset({"collection"}),
    "import_progress": frozenset({"done", "total"}),
    "import_progress_with_counts": frozenset({"done", "total", "counts"}),
}


class ReplyWordingUnavailableError(LookupError):
    """There is no wording for the user's language, built in or supplied.

    Attributes:
        language: The language tag that was asked for.
    """

    def __init__(self, language: str) -> None:
        """Create the error.

        Args:
            language: The language tag that was asked for.
        """
        super().__init__(
            f"no reply wording for language {language!r}: pass localized wording for it"
        )
        self.language = language


@dataclass(frozen=True)
class ReplyWording:
    """The bot's own words for the fixed save-flow messages, in one language.

    Placeholders in braces are filled in by the templates and must appear
    exactly as listed, as bare names such as `{collection}`: no format spec
    (`{collection:.0}`), conversion (`{collection!r}`), index or attribute, so a caller's
    value is always shown whole. No other braces are allowed. Wording that
    breaks this is refused when it is built, not when a message is rendered.

    Attributes:
        saved_to: The collection confirmation, sent on its own when the save
            note went out without it; `{collection}`, e.g. "Saved to {collection}".
        which_one: The "which one?" question, e.g. "Which one did you save?".
        none_of_these: The button for "none of the options".
        import_progress: Progress with nothing found yet; `{done}` and `{total}`.
        import_progress_with_counts: Progress with what was found; `{done}`,
            `{total}` and `{counts}`.
        list_separator: Joins values in a list, e.g. ", " or "、".
    """

    saved_to: str
    which_one: str
    none_of_these: str
    import_progress: str
    import_progress_with_counts: str
    list_separator: str

    def __post_init__(self) -> None:
        """Reject empty wording and wrong placeholders.

        Raises:
            ValueError: If a field is empty, has malformed braces, uses a
                placeholder with a format spec or conversion, or doesn't have
                exactly its placeholders. The message names the field.
        """
        for field in fields(self):
            text: str = getattr(self, field.name)
            # A separator may be only a space; every other field needs words.
            is_blank = not text if field.name == "list_separator" else not text.strip()
            if is_blank:
                raise ValueError(f"{field.name} must not be empty")
            expected = _PLACEHOLDERS.get(field.name, frozenset())
            if _placeholders(field.name, text) != expected:
                raise ValueError(
                    f"{field.name} must contain exactly the placeholders {sorted(expected)}"
                )


def _placeholders(field_name: str, text: str) -> frozenset[str]:
    try:
        parsed = list(string.Formatter().parse(text))
    except ValueError as error:
        raise ValueError(f"{field_name} has malformed braces") from error
    names: set[str] = set()
    for _, name, format_spec, conversion in parsed:
        if name is None:
            continue
        # A format spec or conversion can crash rendering ("{collection:{x}}", "{collection!z}")
        # or change the caller's value ("{collection:.0}" shows nothing of it).
        if format_spec or conversion is not None:
            raise ValueError(
                f"{field_name} may only use bare placeholders such as {{{name}}}, "
                "without a format spec or conversion"
            )
        names.add(name)
    return frozenset(names)


_BUILT_IN_WORDINGS: Final[dict[str, ReplyWording]] = {
    "en": ReplyWording(
        saved_to="Saved to {collection}",
        which_one="Which one did you save?",
        none_of_these="None of these",
        import_progress="Imported {done}/{total}…",
        import_progress_with_counts="Imported {done}/{total}… {counts} so far",
        list_separator=", ",
    ),
    "tr": ReplyWording(
        saved_to="{collection} koleksiyonuna kaydedildi",
        which_one="Hangisini kaydettin?",
        none_of_these="Hiçbiri",
        import_progress="{done}/{total} içe aktarıldı…",
        import_progress_with_counts="{done}/{total} içe aktarıldı… şu ana kadar {counts}",
        list_separator=", ",
    ),
}


def has_built_in_wording(language: str) -> bool:
    """Tell whether a language has built-in wording.

    Args:
        language: A BCP 47 language tag, e.g. "tr" or "en-GB".

    Returns:
        True when its primary subtag has built-in wording.

    Raises:
        ValueError: If the tag is empty.
    """
    return _primary_subtag(language) in _BUILT_IN_WORDINGS


def reply_wording(language: str, localized: ReplyWording | None = None) -> ReplyWording:
    """Return the wording to use for a user.

    Args:
        language: The user's language as a BCP 47 tag, e.g. "tr" or "ja-JP".
        localized: Wording the caller supplies for that language. It is used
            when given, also for a language with built-in wording.

    Returns:
        `localized`, or the built-in wording for the language.

    Raises:
        ValueError: If the tag is empty.
        ReplyWordingUnavailableError: If there is no built-in wording for the
            language and none was supplied.
    """
    primary = _primary_subtag(language)
    if localized is not None:
        return localized
    if primary not in _BUILT_IN_WORDINGS:
        raise ReplyWordingUnavailableError(language)
    return _BUILT_IN_WORDINGS[primary]


def _primary_subtag(language: str) -> str:
    primary = language.strip().lower()
    for separator in _LANGUAGE_SUBTAG_SEPARATORS:
        primary = primary.split(separator, 1)[0]
    if not primary:
        raise ValueError("language must not be empty")
    return primary


@dataclass(frozen=True)
class ChoiceOption:
    """One answer to a "which one?" question.

    Attributes:
        label: What the user sees, e.g. "Kronotrop Bebek".
        payload: What the webhook reports when the user taps it, e.g. the
            candidate's id for `resolve_choice`.
    """

    label: str
    payload: str


@dataclass(frozen=True)
class ImportCount:
    """How many items of one kind an import has found so far.

    Attributes:
        label: The kind in the user's language, already in plural, e.g. "places".
        count: How many.
    """

    label: str
    count: int


def save_note(note: str, collection: str | None) -> OutgoingMessage:
    """Build the save note's DM: the note, then the collection the user named, if any.

    Args:
        note: What was saved, in the user's language, e.g. "Saved: White Pizza,
            a pizza place in Maslak". Shown as given.
        collection: The collection the user named for the item, e.g. "Food",
            shown as given; `None` when they named none, and then the message
            says nothing about collections.

    Returns:
        E.g. "Saved: White Pizza, a pizza place in Maslak · 📁 Food".

    Raises:
        ValueError: If the text is longer than one DM.
    """
    if collection is None:
        return OutgoingMessage(text=note)
    return OutgoingMessage(text=f"{note}{SEPARATOR}{COLLECTION_MARK} {collection}")


def collection_confirmation(collection: str, wording: ReplyWording) -> OutgoingMessage:
    """Build the DM that confirms the collection of an item whose save was already confirmed.

    Args:
        collection: The collection, as the user wrote it, e.g. "Food".
        wording: The bot's words in the user's language, from `reply_wording`.

    Returns:
        E.g. "Saved to Food".
    """
    return OutgoingMessage(text=wording.saved_to.format(collection=collection))


def which_one_question(
    options: Sequence[ChoiceOption], none_payload: str, wording: ReplyWording
) -> OutgoingMessage:
    """Build the "which one?" question, with one button per option.

    The options are numbered in the text, and each button starts with its
    number, so two options stay apart even when Meta cuts a long label.

    Args:
        options: The candidates, best first.
        none_payload: What the webhook reports when the user taps "None of these".
        wording: The bot's words in the user's language, from `reply_wording`.

    Returns:
        The question, with a button per option and a last "None of these" button.

    Raises:
        ValueError: If there are no options, or too many for the buttons.
    """
    max_options = MAX_QUICK_REPLIES - 1
    if not options or len(options) > max_options:
        raise ValueError(f"a 'which one?' question needs 1 to {max_options} options")
    numbered = [f"{number}. {option.label}" for number, option in enumerate(options, start=1)]
    buttons = [
        QuickReply(title=label, payload=option.payload)
        for label, option in zip(numbered, options, strict=True)
    ]
    buttons.append(QuickReply(title=wording.none_of_these, payload=none_payload))
    return OutgoingMessage(
        text="\n".join([wording.which_one, *numbered]), quick_replies=tuple(buttons)
    )


def import_progress(
    done: int, total: int, counts: Sequence[ImportCount], wording: ReplyWording
) -> OutgoingMessage:
    """Build an import progress update.

    Args:
        done: How many posts have been imported.
        total: How many posts the import has.
        counts: What was found so far, by kind. Kinds with a count of 0 are left out.
        wording: The bot's words in the user's language, from `reply_wording`.

    Returns:
        E.g. "Imported 230/500… 61 places, 40 movies, 25 study posts so far".

    Raises:
        ValueError: If `done` is negative or above `total`.
    """
    if not 0 <= done <= total:
        raise ValueError("done must be between 0 and total")
    found = [f"{count.count} {count.label}" for count in counts if count.count > 0]
    if not found:
        return OutgoingMessage(text=wording.import_progress.format(done=done, total=total))
    text = wording.import_progress_with_counts.format(
        done=done, total=total, counts=wording.list_separator.join(found)
    )
    return OutgoingMessage(text=text)
