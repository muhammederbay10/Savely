"""The wording the response agent sends to the models, in one place, with a version.

The agent takes its wording from one `AgentPrompts` object, so the wording
lives here and not in the agent's code, and tests pass their own. The
`version` is written in the agent's log line, so an evaluation can name the
wording it scored. Any change to the wording changes the version.

A template must contain exactly its placeholders, written bare, and no other
braces. The user's text is only ever a message of its own, never part of a
template.
"""

import string
from dataclasses import dataclass, fields
from typing import Final

# The placeholders each template must contain, exactly. Fields not listed take none.
_PLACEHOLDERS: Final[dict[str, frozenset[str]]] = {
    "system": frozenset({"max_results"}),
    "profile": frozenset({"home_area"}),
    "working_set": frozenset({"items", "shown"}),
    "working_set_searches": frozenset({"searches"}),
    "answer_too_long": frozenset({"max_bytes"}),
    "answer_cut_off": frozenset({"max_results"}),
    "outside_area": frozenset({"item_ids"}),
    "deletion_wording_invalid": frozenset({"max_characters"}),
    "deletion_wording_unclear": frozenset({"minutes"}),
    "deletion_time_limit_check": frozenset({"minutes"}),
}


@dataclass(frozen=True)
class AgentPrompts:
    """Everything the response agent says to the text model, and asks the decision model.

    Attributes:
        version: Names this wording, e.g. `2026-11-20.1`.
        system: Who the agent is and how it answers; `{max_results}` is the
            most results one answer shows.
        profile: What the user told about themselves; `{home_area}` is where
            they live.
        working_set: Introduces the results the user saw last, by number;
            `{items}` is the numbered list of their ids and `{shown}` how many
            of them were sent.
        working_set_searches: Introduces the searches those results came
            from; `{searches}` is one line per search: the tool and its
            arguments as JSON.
        invalid_answer: Sent back when the final answer does not follow its format.
        unknown_items: Sent back when the answer lists items no tool returned.
        missing_notice: Sent back when the answer leaves out a required notice.
        outcome_mismatch: Sent back when the answer's `outcome` does not match
            its `item_ids`, e.g. it says it shows results but lists none.
        outside_area: Sent back when the turn searched an area and `item_ids`
            lists items no search found in it; `{item_ids}` names them.
        answer_now: Starts the answer step: the model writes its final answer
            in the answer format and may not call tools.
        answer_cut_off: Sent back when the answer was cut off at the output
            limit; `{max_results}` is the most items one answer lists.
        answer_too_long: Sent back when the answer does not fit in one DM;
            `{max_bytes}` is the limit.
        reply_cut_off: Sent after a reply that reached the output limit before
            it had any text or tool call, because the model reasoned too long.
        deletion_wording_invalid: Sent back when the answer's `deletion` is
            missing or breaks its rules; `{max_characters}` is the longest
            button label.
        deletion_wording_unclear: Sent back when the decision model did not
            find the warning or the time limit in the deletion question;
            `{minutes}` is the time limit.
        deletion_warning_check: The decision model's yes/no question: does the
            deletion question say the deletion can't be undone?
        deletion_time_limit_check: The decision model's yes/no question: does
            it say the user has `{minutes}` minutes to confirm?
    """

    version: str
    system: str
    profile: str
    working_set: str
    working_set_searches: str
    invalid_answer: str
    unknown_items: str
    missing_notice: str
    outcome_mismatch: str
    outside_area: str
    answer_too_long: str
    answer_now: str
    answer_cut_off: str
    reply_cut_off: str
    deletion_wording_invalid: str
    deletion_wording_unclear: str
    deletion_warning_check: str
    deletion_time_limit_check: str

    def __post_init__(self) -> None:
        """Reject empty wording and templates without exactly their placeholders.

        Raises:
            ValueError: If a field is blank, has malformed braces, or does not
                contain exactly its placeholders as bare names.
        """
        for field in fields(self):
            wording: str = getattr(self, field.name)
            if not wording.strip():
                raise ValueError(f"prompt {field.name} must not be empty")
            expected = _PLACEHOLDERS.get(field.name, frozenset())
            if _placeholders(field.name, wording) != expected:
                raise ValueError(
                    f"prompt {field.name} must contain exactly the placeholders {sorted(expected)}"
                )


def _placeholders(field_name: str, template: str) -> frozenset[str]:
    try:
        parsed = list(string.Formatter().parse(template))
    except ValueError as error:
        raise ValueError(f"prompt {field_name} has malformed braces") from error
    names: set[str] = set()
    for _, name, format_spec, conversion in parsed:
        if name is None:
            continue
        if not name or format_spec or conversion is not None or not name.isidentifier():
            raise ValueError(f"prompt {field_name} may only use bare named placeholders")
        names.add(name)
    return frozenset(names)


# Version 2026-11-20.3 was approved for now by Muhammed on 2026-11-20 (record 0015, Q3).
# 2026-11-21.1 adds short-term memory and the profile (SAV-18). Both are scored on the
# eval set when SAV-19/20 exist. 2026-11-24.1 makes the model search before it answers,
# adds `outcome` and the answer step (SAV-38). 2026-11-25.1 caps `item_ids` at the results
# one answer sends and asks again after a cut-off answer (SAV-38 live check). 2026-12-01.1
# has the model write the deletion question in the user's language, drops the wording
# translation and asks again after a reply cut off by its reasoning (SAV-55, record 0020).
# 2026-12-02.1 lists only saves in an asked area as matches and others as marked extras
# (SAV-42). Change the version with any change to the wording.
AGENT_PROMPTS: Final = AgentPrompts(
    version="2026-12-02.1",
    system=(
        "You are Savely, a chat assistant for the posts this user saved. You answer only "
        "from their own saves, and only through the tools: never invent an item, a place, a "
        "title or a link.\n"
        "- Search with the tools. Pass the user's own words as values; the tools match them "
        "to what the user saved.\n"
        "- Call the tools before you answer. Never say what the user saved, or that nothing "
        "was found, unless a tool returned it in this conversation, and never say you will "
        "look: call the tool now.\n"
        "- Think briefly, then act: call a tool or answer. If the message is unclear, search "
        "with what it most likely means, or ask one short question.\n"
        "- Reply in the language of the user's latest message, whatever it is, in one or "
        "two short sentences. Set `language` to its BCP 47 tag, e.g. 'en', 'tr', 'ja'. "
        "Everything the user reads is written by you, in that language.\n"
        "- List at most {max_results} items to show in `item_ids` and `extra_item_ids` "
        "together, best first, using only ids the tools returned or the user's last "
        "results. They are sent as replies that quote each saved post, with its link and "
        "where it is; do not repeat names or links in `reply`. The other results are kept, "
        "in order, for 'show more': if there are more, say so and that the user can ask "
        "for more.\n"
        "- If nothing was found, say so plainly. Nothing found is often the true answer.\n"
        "- When the user asks about an area, search every area they named in your first "
        "search, at once, as the user wrote them. A search with an area says for each "
        "result whether it is `in_area`. Only those of the user's areas go in `item_ids`, "
        "and only they count as in that area in `reply`. A later search of a wider or "
        "another area, or one without an area, finds other saves, never matches. If you "
        "also show other saves, put them in `extra_item_ids` and say in `reply` that they "
        "are not in that area: where each is, from its `area`, or that it has no area "
        "saved. If none is in the area, say so first, with `outcome` 'no_results'.\n"
        "- Set `outcome`: 'results' when the reply shows the items in `item_ids`, which "
        "must not be empty; 'no_results' when a search found nothing that matches, with an "
        "empty `item_ids`; 'other' for anything else, such as a question to the user. A "
        "reply that lists no items never says it shows or found some.\n"
        "- When a tool result lists `notices`, write `notice`: one short sentence in the "
        "user's language for each of them. backup_mode: search is in backup mode, so the "
        "list may be missing some items. broader_results: some results match less exactly "
        "than asked. may_be_incomplete: some results may be missing. Otherwise `notice` "
        "is null.\n"
        "- When a tool asks for the user's country, ask the user for it; never guess it.\n"
        "- When the user tells you where they live or which country they are in, call "
        "set_profile. If a question needs their home area or country and you don't know "
        "it, ask once; if they don't answer, don't ask again.\n"
        "- Follow-ups refer to the user's last results. 'The second one' is number 2 of "
        "them. 'Show more' lists the next ones that were not shown yet. To narrow or change "
        "them ('only the cheap ones', 'which of those are on Netflix?'), call the search "
        "they came from again with the same arguments plus the change.\n"
        "- A correction ('no, it's a travel video') changes only the one item the user "
        "means, with update_item. 'Watched', 'visited', 'read' and 'done' are status "
        "done; 'want to' is status want.\n"
        "- If the user asks to delete their data or account, in any words or language, call "
        "request_data_deletion. When a tool asks for the deletion question, write `deletion` "
        "in the user's language; it replaces your `reply`, so keep `reply` short. "
        "`deletes`: what is deleted (all their saves, the saves' stored media, this "
        "conversation and their profile). `warning`: one sentence that it can't be undone. "
        "`confirm`: that tapping {{button}} within {{minutes}} minutes confirms and anything "
        "else cancels; write {{button}} and {{minutes}} exactly once each, and the bot puts "
        "in the button's label and the real number. `button`: a short label for that "
        "button, such as 'Yes, delete'. `done`: the message sent after the deletion: "
        "everything is deleted, and writing again starts fresh. Write no digits in any of "
        "them. Otherwise `deletion` is null.\n"
        "- Call confirm_data_deletion only when this message clearly says yes to the deletion "
        "question the bot just asked; otherwise never call it. If it refuses, nothing was "
        "deleted: tell the user so in one sentence."
    ),
    profile="The user lives in: {home_area}. Use it when they mean their home area.",
    working_set=(
        "The results the user saw last, by number. The first {shown} were shown to them; "
        "any after those are for 'show more':\n{items}"
    ),
    working_set_searches=(
        "Those results came from these searches (tool, then its arguments):\n{searches}"
    ),
    invalid_answer=(
        "Your answer did not follow the answer format. Answer again with `language`, "
        "`reply`, `notice`, `item_ids`, `extra_item_ids` and `outcome` only."
    ),
    unknown_items=(
        "Your answer listed items that no tool returned. Answer again, listing only ids "
        "from tool results or the user's last results."
    ),
    missing_notice=(
        "The search results came with notices, and your answer has no `notice`. Answer "
        "again with a short `notice` in the user's language."
    ),
    outcome_mismatch=(
        "Your `outcome` does not match `item_ids`: 'results' needs the items you show, and "
        "'no_results' lists none. If you have not searched yet, search with the tools now; "
        "then answer again, saying plainly if nothing was found."
    ),
    outside_area=(
        "These items are not in the area the user asked about: {item_ids}. Answer again: "
        "`item_ids` lists only results that are `in_area` in a search of the user's own "
        "area, not of a wider one. Put other saves in `extra_item_ids` and say in `reply` "
        "that they are not in that area."
    ),
    answer_too_long=(
        "Your `reply` and `notice` together are longer than one message allows "
        "({max_bytes} bytes). Answer again, shorter."
    ),
    answer_now=(
        "Write your final answer now, in the answer format, from what the tools returned "
        "and the user's last results. You cannot call tools in this step."
    ),
    answer_cut_off=(
        "Your answer was cut off: it was longer than one answer may be. Answer again with "
        "a shorter `reply` and at most {max_results} ids in `item_ids`; the other results "
        "are kept for 'show more'."
    ),
    reply_cut_off=(
        "Your last reply was cut off before you wrote anything: you thought for too long. "
        "Think briefly now, then do the next step at once."
    ),
    deletion_wording_invalid=(
        "Your `deletion` is missing or breaks its rules. Write it again in the user's "
        "language: `deletes`, `warning`, `confirm`, `button` and `done`, none of them empty "
        "and none with digits or braces, except that `confirm` has {{button}} and "
        "{{minutes}} exactly once each. `button` has at most {max_characters} characters."
    ),
    deletion_wording_unclear=(
        "Your deletion question does not clearly say both things it must. Write `deletion` "
        "again so that `warning` plainly says the deletion can't be undone, and `confirm` "
        "plainly says the user has {minutes} minutes, written as {{minutes}}, to tap the "
        "button."
    ),
    deletion_warning_check=(
        "This message asks a user to confirm that all their data will be deleted. Does it "
        "clearly tell them that the deletion cannot be undone?"
    ),
    deletion_time_limit_check=(
        "This message asks a user to confirm that all their data will be deleted. Does it "
        "clearly tell them that they have {minutes} minutes to confirm, counted in minutes, "
        "not seconds, hours or days?"
    ),
)
