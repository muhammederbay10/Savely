"""Probe official Graph API routes for the caption of a reel saved into a collaborative collection.

SAV-43, a follow-up to decision record 0003. A reel saved into a collection shared with the bot
arrives as an `unsupported_type` attachment with only a signed MP4 link: no caption, no
`reel_video_id`. This probe reads the recorded webhooks, then tries the official read-only routes
that were not tested before: the message by its Graph id (from the conversation listing) and its
edges, and an IG Media lookup by the `asset_id` inside the MP4 link, on two Graph API versions.

Safe by default. Without `--live` it only reads the webhook files and prints the anonymized
webhook facts and the plan of requests; nothing is sent and no token is needed. With `--live` it
asks for an access token at a hidden prompt (never an argument, environment variable or file),
sends at most `MAX_REQUESTS` read-only `GET` requests, and prints one anonymized row per request:
status, error code, field names and string lengths, never values.

It uses only the standard library on purpose. It is copied and run outside the repository's
worktrees with any Python 3.12, so no virtualenv or dependency is needed. The few requests are
sent one after another, so blocking I/O is acceptable in this one-off script.

Usage (from a folder outside every worktree):

    uv run --no-project --python 3.12 python -I collection_caption_probe.py \
        --collection-webhook ~/probe/c1.json \
        --send-webhook ~/probe/s1.json [--own-collection-webhook ~/probe/c3.json] [--live]
"""

import argparse
import getpass
import json
import re
import sys
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import warnings
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from itertools import combinations
from pathlib import Path

GRAPH_HOSTS = {
    "facebook": "https://graph.facebook.com",
    "instagram": "https://graph.instagram.com",
}
# v27.0 is the latest version and v21.0 the oldest still available (Graph API changelog,
# read 28 Nov 2026). Testing both ends covers "other versions" with few requests.
DEFAULT_VERSIONS = ("v27.0", "v21.0")
VERSION_PATTERN = re.compile(r"^v\d+\.\d+$")
MAX_REQUESTS = 30
REQUEST_TIMEOUT_SECONDS = 20.0
HTTP_REDIRECT_MIN = 300
HTTP_REDIRECT_MAX = 399
# The Graph API keeps only the 20 most recent messages of a conversation readable.
CONVERSATION_MESSAGE_LIMIT = 20
# A webhook's `timestamp` and the Graph message's `created_time` were seconds apart in
# record 0002 (1.4-2.9 s between event and delivery).
MATCH_TOLERANCE_SECONDS = 10.0
# Two webhooks closer than twice the tolerance share candidate messages, so neither can be
# attributed. 30 s leaves room for delivery delays; three samples 30 s apart still stay far
# inside the 20-newest-messages limit.
MIN_SAMPLE_GAP_SECONDS = 30.0
MAX_STRING_PATHS = 12
GRAPH_TIME_FORMAT = "%Y-%m-%dT%H:%M:%S%z"
# Keys whose values are ids, times or paging links: their lengths say nothing about a caption.
UNINTERESTING_STRING_KEYS = frozenset({"id", "created_time", "updated_time", "timestamp"})
UNINTERESTING_SUBTREES = frozenset({"paging"})

ATTACHMENT_FIELDS = "attachments{id,name,file_url,image_data,video_data,generic_template}"
SHARE_FIELDS = "shares{id,name,description,type,url,template}"
MESSAGE_FIELDS = f"id,created_time,is_unsupported,message,{ATTACHMENT_FIELDS},{SHARE_FIELDS},story"
CONVERSATION_FIELDS = (
    f"messages.limit({CONVERSATION_MESSAGE_LIMIT})"
    f"{{id,created_time,from,is_unsupported,{ATTACHMENT_FIELDS},{SHARE_FIELDS}}}"
)
MEDIA_FIELDS = "id,caption,media_type,media_product_type,permalink,shortcode,username,timestamp"

TOKEN_PROMPT = "Access token (input hidden): "
DESCRIPTION = "Probe official Graph API routes for a collection-saved reel's caption (SAV-43)."
COLLECTION = "collection"
OWN_COLLECTION = "own_collection"
SEND = "send"

JsonValue = object


class ProbeError(Exception):
    """A problem with the probe's input or setup; nothing is sent after one."""


@dataclass(frozen=True)
class Sample:
    """What one recorded webhook holds. Private values stay in memory and are never printed.

    Attributes:
        label: `collection`, `own_collection` or `send`.
        bot_id: The bot's Instagram account id (`recipient.id`).
        sender_id: The tester's Instagram-scoped id (`sender.id`).
        timestamp_ms: `messaging.timestamp`.
        attachment_type: The attachment's `type`.
        payload_keys: The attachment payload's keys, sorted.
        asset_id: The `asset_id` query value of the payload's CDN link, if any.
        reel_video_id: The payload's `reel_video_id`, if any.
        caption: The payload's `title`, if any.
    """

    label: str
    bot_id: str
    sender_id: str
    timestamp_ms: int
    attachment_type: str
    payload_keys: tuple[str, ...]
    asset_id: str | None
    reel_video_id: str | None
    caption: str | None

    @property
    def media_id(self) -> str | None:
        """The id to try as an IG Media id: the CDN `asset_id`, else `reel_video_id`."""
        return self.asset_id or self.reel_video_id


@dataclass(frozen=True)
class PlannedRequest:
    """One `GET` request. `template` is printable; `path` may hold real ids and is not.

    Attributes:
        step: Step id from the runbook, e.g. `G2`.
        sample: The sample label, or `-` for conversation steps.
        version: Graph API version, e.g. `v27.0`.
        template: The path with placeholders, safe to print.
        path: The real path.
        params: Query parameters.
    """

    step: str
    sample: str
    version: str
    template: str
    path: str
    params: Mapping[str, str]


@dataclass(frozen=True)
class HttpResponse:
    """A response, or the reason none arrived.

    Attributes:
        status: HTTP status, or `None` when no response arrived.
        body: The parsed JSON body; `None` when there was none or it was not JSON.
        error: The exception class name when no response arrived.
    """

    status: int | None
    body: JsonValue
    error: str | None = None


@dataclass(frozen=True)
class ResultRow:
    """One anonymized line of the results table."""

    step: str
    sample: str
    version: str
    request: str
    status: str
    error: str
    fields: str
    strings: str
    caption: str
    reference: str


@dataclass(frozen=True)
class Attribution:
    """Which Graph message, if any, is unambiguously a collection sample's save.

    Attributes:
        message_id: The attributed Graph message id; `None` when inconclusive.
        message: The attributed message from step M2; `None` when inconclusive.
        note: Why, for the report. Holds no ids or text.
    """

    message_id: str | None
    message: Mapping[str, JsonValue] | None
    note: str


Fetcher = Callable[[str, Mapping[str, str], str], HttpResponse]


def read_sample(path: Path, label: str) -> Sample:
    """Read one raw webhook body recorded by the owner.

    Args:
        path: The JSON file, outside the repository.
        label: The sample label.

    Returns:
        The webhook's facts.

    Raises:
        ProbeError: If the file is missing, not JSON, or not a one-attachment message.
    """
    try:
        body = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ProbeError(f"cannot read the {label} webhook file: {type(error).__name__}") from error
    return parse_sample(body, label)


def parse_sample(body: JsonValue, label: str) -> Sample:
    """Turn a raw `messages` webhook body into a `Sample`.

    Args:
        body: The parsed webhook body.
        label: The sample label.

    Returns:
        The webhook's facts.

    Raises:
        ProbeError: If the body is not an `entry[].messaging[]` message with an attachment.
    """
    try:
        event = _as_dict(_as_list(_as_dict(_as_list(_as_dict(body)["entry"])[0])["messaging"])[0])
        attachment = _as_dict(_as_list(_as_dict(event["message"])["attachments"])[0])
        payload = _as_dict(attachment["payload"])
        return Sample(
            label=label,
            bot_id=str(_as_dict(event["recipient"])["id"]),
            sender_id=str(_as_dict(event["sender"])["id"]),
            timestamp_ms=int(str(event["timestamp"])),
            attachment_type=str(attachment["type"]),
            payload_keys=tuple(sorted(payload)),
            asset_id=_asset_id(payload.get("url")),
            reel_video_id=_optional_str(payload.get("reel_video_id")),
            caption=_optional_str(payload.get("title")),
        )
    except (KeyError, IndexError, TypeError, ValueError) as error:
        raise ProbeError(
            f"the {label} webhook is not a message with an attachment: {type(error).__name__}"
        ) from error


def _as_dict(value: JsonValue) -> dict[str, JsonValue]:
    if not isinstance(value, dict):
        raise TypeError("expected an object")
    return value


def _as_list(value: JsonValue) -> list[JsonValue]:
    if not isinstance(value, list):
        raise TypeError("expected a list")
    return value


def _optional_str(value: JsonValue) -> str | None:
    return None if value is None else str(value)


def _asset_id(url: JsonValue) -> str | None:
    if not isinstance(url, str):
        return None
    values = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query).get("asset_id")
    return values[0] if values else None


def describe_webhooks(samples: Sequence[Sample]) -> list[str]:
    """Anonymized facts about the recorded webhooks (step W1).

    Args:
        samples: Every sample read, the Send share included.

    Returns:
        Markdown lines: types, payload keys, caption lengths, and whether the collection
        save's `asset_id` equals the Send share's `reel_video_id`.
    """
    lines = [
        "| Sample | Attachment type | Payload keys | Caption in payload | asset_id |",
        "|---|---|---|---|---|",
    ]
    for sample in samples:
        caption = f"yes ({len(sample.caption)} chars)" if sample.caption else "no"
        lines.append(
            f"| {sample.label} | `{sample.attachment_type}` | {', '.join(sample.payload_keys)} "
            f"| {caption} | {'present' if sample.asset_id else 'absent'} |"
        )
    send = _find(samples, SEND)
    collection = _find(samples, COLLECTION)
    if send and collection:
        same = collection.asset_id is not None and collection.asset_id == send.reel_video_id
        lines.append("")
        lines.append(
            f"W1: the collection save's `asset_id` equals the Send share's `reel_video_id`: "
            f"{'yes' if same else 'no'}"
        )
    return lines + _gap_warnings(samples)


def _gap_warnings(samples: Sequence[Sample]) -> list[str]:
    warnings_found = []
    for first, second in combinations(samples, 2):
        gap = abs(first.timestamp_ms - second.timestamp_ms) / 1000
        if gap < MIN_SAMPLE_GAP_SECONDS:
            warnings_found.append(
                f"W1: the {first.label} and {second.label} webhooks are {gap:.0f} s apart, under "
                f"{MIN_SAMPLE_GAP_SECONDS:.0f} s: their messages can't be told apart, so M3-M5 "
                "will be inconclusive. Record again with the samples further apart."
            )
    return ["", *warnings_found] if warnings_found else []


def _find(samples: Sequence[Sample], label: str) -> Sample | None:
    return next((sample for sample in samples if sample.label == label), None)


def conversation_requests(bot_id: str, sender_id: str, version: str) -> list[PlannedRequest]:
    """Steps M1 (find the tester's conversation) and M2 (its 20 newest messages).

    Args:
        bot_id: The bot's Instagram account id.
        sender_id: The tester's Instagram-scoped id.
        version: The Graph API version.

    Returns:
        M1 with real ids. M2 needs M1's answer, so its path holds a placeholder.
    """
    return [
        PlannedRequest(
            step="M1",
            sample="-",
            version=version,
            template="/{bot_ig_id}/conversations?platform=instagram&user_id={sender_igsid}"
            "&fields=id,updated_time",
            path=f"/{bot_id}/conversations",
            params={"platform": "instagram", "user_id": sender_id, "fields": "id,updated_time"},
        ),
        conversation_messages_request("{conversation_id}", version),
    ]


def conversation_messages_request(conversation_id: str, version: str) -> PlannedRequest:
    """Step M2: the conversation's newest messages with every documented share field."""
    return PlannedRequest(
        step="M2",
        sample="-",
        version=version,
        template=f"/{{conversation_id}}?fields={CONVERSATION_FIELDS}",
        path=f"/{conversation_id}",
        params={"fields": CONVERSATION_FIELDS},
    )


def sample_requests(
    sample: Sample, graph_message_id: str | None, versions: Sequence[str]
) -> list[PlannedRequest]:
    """Steps M3-M5 (the message by its Graph id) and G1-G2 (IG Media by `asset_id`).

    Args:
        sample: A collection sample.
        graph_message_id: The matched Graph message id; `None` skips M3-M5.
        versions: Graph API versions, newest first. Edges (M4, M5) use only the first.

    Returns:
        The planned requests, in order.
    """
    requests: list[PlannedRequest] = []
    if graph_message_id is not None:
        requests += _message_requests(sample.label, graph_message_id, versions)
    if sample.media_id is not None:
        requests += _media_requests(sample.label, sample.media_id, versions)
    return requests


def _message_requests(label: str, message_id: str, versions: Sequence[str]) -> list[PlannedRequest]:
    by_id = [
        PlannedRequest(
            "M3",
            label,
            version,
            f"/{{graph_message_id}}?fields={MESSAGE_FIELDS}",
            f"/{message_id}",
            {"fields": MESSAGE_FIELDS},
        )
        for version in versions
    ]
    edges = [
        PlannedRequest(
            step, label, versions[0], f"/{{graph_message_id}}/{edge}", f"/{message_id}/{edge}", {}
        )
        for step, edge in (("M4", "attachments"), ("M5", "shares"))
    ]
    return by_id + edges


def _media_requests(label: str, media_id: str, versions: Sequence[str]) -> list[PlannedRequest]:
    requests: list[PlannedRequest] = []
    for step, fields in (("G1", "id"), ("G2", MEDIA_FIELDS)):
        requests += [
            PlannedRequest(
                step,
                label,
                version,
                f"/{{asset_id}}?fields={fields}",
                f"/{media_id}",
                {"fields": fields},
            )
            for version in versions
        ]
    return requests


def plan_requests(samples: Sequence[Sample], versions: Sequence[str]) -> list[PlannedRequest]:
    """The whole plan, with placeholders where an id is only known from an earlier answer.

    Args:
        samples: The collection samples (the Send share is only a reference).
        versions: Graph API versions, newest first.

    Returns:
        Every request a live run sends at most.
    """
    first = samples[0]
    plan = conversation_requests(first.bot_id, first.sender_id, versions[0])
    for sample in samples:
        plan += sample_requests(sample, "{graph_message_id}", versions)
    return plan


def attribute_messages(
    messages: Sequence[JsonValue], samples: Sequence[Sample], controls: Sequence[Sample]
) -> dict[str, Attribution]:
    """Attribute each collection sample to one Graph message from step M2, or to none.

    A sample is attributed only when exactly one message sent by the tester was created within
    `MATCH_TOLERANCE_SECONDS` of its webhook, and that message is not also within the window of
    another sample or of a control (the Send share). The bot's own messages and messages
    without a sender never count. Anything else is inconclusive: a wrong attribution would
    report the Send share's caption as the collection save's.

    Args:
        messages: `messages.data` from step M2.
        samples: The collection samples.
        controls: Samples whose messages must never be attributed (the Send share).

    Returns:
        One attribution per sample label.
    """
    anchors = [*samples, *controls]
    return {
        sample.label: _attribute(messages, sample, [a for a in anchors if a is not sample])
        for sample in samples
    }


def _attribute(
    messages: Sequence[JsonValue], sample: Sample, others: Sequence[Sample]
) -> Attribution:
    window = f"{MATCH_TOLERANCE_SECONDS:.0f} s"
    candidates = _candidates(messages, sample)
    if not candidates:
        return Attribution(None, None, f"inconclusive: no inbound message within {window}")
    if len(candidates) > 1:
        return Attribution(
            None, None, f"inconclusive: {len(candidates)} inbound messages within {window}"
        )
    message, gap = candidates[0]
    shared = [other.label for other in others if _candidates([message], other)]
    if shared:
        return Attribution(
            None,
            None,
            f"inconclusive: the only candidate is also within {window} of the "
            f"{', '.join(shared)} webhook",
        )
    return Attribution(str(message["id"]), message, f"attributed ({gap:.1f} s from the webhook)")


def _candidates(
    messages: Sequence[JsonValue], sample: Sample
) -> list[tuple[Mapping[str, JsonValue], float]]:
    found: list[tuple[Mapping[str, JsonValue], float]] = []
    for message in messages:
        if not isinstance(message, dict) or not isinstance(message.get("id"), str):
            continue
        sender = message.get("from")
        if not isinstance(sender, dict) or sender.get("id") != sample.sender_id:
            continue
        created = _parse_graph_time(message.get("created_time"))
        if created is None:
            continue
        gap = abs(created.timestamp() - sample.timestamp_ms / 1000)
        if gap <= MATCH_TOLERANCE_SECONDS:
            found.append((message, gap))
    return found


def _parse_graph_time(value: JsonValue) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        return datetime.strptime(value, GRAPH_TIME_FORMAT).astimezone(UTC)
    except ValueError:
        return None


def summarize(
    request: PlannedRequest, response: HttpResponse, reference_caption: str | None
) -> ResultRow:
    """Turn one response into an anonymized row: names, codes and lengths, never values.

    Args:
        request: The request that was sent.
        response: What came back.
        reference_caption: The Send share's caption, kept in memory, to look for in the body.

    Returns:
        The row.
    """
    body = response.body
    top = body if isinstance(body, dict) else {}
    caption = top.get("caption")
    return ResultRow(
        step=request.step,
        sample=request.sample,
        version=request.version,
        request=f"`{request.template}`",
        status=str(response.status) if response.status is not None else f"none ({response.error})",
        error=_error_code(top, response.status),
        fields=", ".join(sorted(key for key in top if key != "error")) or "-",
        strings=_string_lengths(body),
        caption=f"yes ({len(caption)} chars)" if isinstance(caption, str) else "no",
        reference=_reference_match(body, reference_caption),
    )


def _error_code(body: Mapping[str, JsonValue], status: int | None) -> str:
    if status is not None and HTTP_REDIRECT_MIN <= status <= HTTP_REDIRECT_MAX:
        return "redirect not followed"
    error = body.get("error")
    if not isinstance(error, dict):
        return "-"
    parts = [str(error.get("code", "?"))]
    if "error_subcode" in error:
        parts.append(str(error["error_subcode"]))
    return "/".join(parts) + f" ({error.get('type', '?')})"


def iter_strings(value: JsonValue, path: str = "") -> Iterator[tuple[str, str]]:
    """Yield `(path, text)` for every string in a JSON value, skipping paging links.

    Args:
        value: Parsed JSON.
        path: The path of `value` itself.

    Yields:
        Each string leaf and where it is, e.g. `data[0].shares.data[0].description`.
    """
    if isinstance(value, str):
        yield path, value
    elif isinstance(value, dict):
        for key, child in value.items():
            if key not in UNINTERESTING_SUBTREES:
                yield from iter_strings(child, f"{path}.{key}" if path else key)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from iter_strings(child, f"{path}[{index}]")


def _string_lengths(body: JsonValue) -> str:
    if isinstance(body, dict) and "error" in body:
        return "-"
    found = [
        f"{path} ({len(text)})"
        for path, text in iter_strings(body)
        if path.rsplit(".", 1)[-1] not in UNINTERESTING_STRING_KEYS
    ]
    if not found:
        return "-"
    shown = found[:MAX_STRING_PATHS]
    extra = len(found) - len(shown)
    return "; ".join(shown) + (f"; +{extra} more" if extra else "")


def normalize_text(text: str) -> str:
    """NFC, collapsed whitespace and no outer spaces, so a caption compares across sources."""
    return " ".join(unicodedata.normalize("NFC", text).split())


def _reference_match(body: JsonValue, reference_caption: str | None) -> str:
    if not reference_caption:
        return "n/a"
    reference = normalize_text(reference_caption)
    for path, text in iter_strings(body):
        candidate = normalize_text(text)
        if candidate == reference:
            return f"found (exact) at `{path}`"
        if reference in candidate:
            return f"found (inside) at `{path}`"
    return "not found"


def format_table(rows: Sequence[ResultRow]) -> list[str]:
    """Render result rows as a Markdown table."""
    lines = [
        "| Step | Sample | Version | Request | Status | Error | Top-level fields "
        "| String fields (length) | `caption` | Send caption found |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    lines += [
        f"| {r.step} | {r.sample} | {r.version} | {r.request} | {r.status} | {r.error} "
        f"| {r.fields} | {r.strings} | {r.caption} | {r.reference} |"
        for r in rows
    ]
    return lines


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Never follows a redirect.

    urllib would copy the `Authorization` header to the new URL, even on another host or over
    plain HTTP, and the extra request would escape the cap.
    """

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: object,
        code: int,
        msg: str,
        headers: object,
        newurl: str,
    ) -> None:
        """Refuse the redirect, so urllib raises it as an `HTTPError` with the 3xx status."""
        return None


def make_urllib_fetch(*handlers: urllib.request.BaseHandler) -> Fetcher:
    """Build the transport: one `GET`, the token only in the header, redirects not followed.

    Args:
        handlers: Extra urllib handlers; tests pass a fake network here.

    Returns:
        A fetcher that sends exactly one request per call.
    """
    opener = urllib.request.build_opener(_NoRedirectHandler(), *handlers)

    def fetch(url: str, params: Mapping[str, str], token: str) -> HttpResponse:
        query = urllib.parse.urlencode(params)
        request = urllib.request.Request(
            f"{url}?{query}" if query else url, headers={"Authorization": f"Bearer {token}"}
        )
        try:
            with opener.open(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
                return HttpResponse(response.status, _json_or_none(response.read()))
        except urllib.error.HTTPError as error:
            return HttpResponse(error.code, _json_or_none(error.read()))
        except (urllib.error.URLError, TimeoutError) as error:
            return HttpResponse(None, None, type(error).__name__)

    return fetch


urllib_fetch = make_urllib_fetch()


def _json_or_none(raw: bytes) -> JsonValue:
    try:
        parsed: JsonValue = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None
    return parsed


class LiveRun:
    """Sends the plan with one token and collects anonymized rows, within `MAX_REQUESTS`."""

    def __init__(
        self,
        base_url: str,
        token: str,
        fetch: Fetcher,
        reference_caption: str | None,
        raw_dir: Path | None,
    ) -> None:
        """Prepare a run.

        Args:
            base_url: `https://graph.facebook.com` or `https://graph.instagram.com`.
            token: The access token, from the hidden prompt.
            fetch: Sends one request.
            reference_caption: The Send share's caption, if a Send webhook was given.
            raw_dir: Where raw bodies are kept for the owner's private check, if wanted.
        """
        self._base_url = base_url
        self._token = token
        self._fetch = fetch
        self._reference = reference_caption
        self._raw_dir = raw_dir
        self.sent = 0
        self.rows: list[ResultRow] = []

    def send(self, request: PlannedRequest, scan: bool = True) -> HttpResponse:
        """Send one request and record its row.

        Args:
            request: The request.
            scan: Look for string fields and the Send caption in the answer. M2 passes `False`:
                it holds the whole conversation, the Send share included, so its evidence is
                taken only from the attributed messages (see `add_attributed_row`).

        Returns:
            The response.

        Raises:
            ProbeError: If the request would go over `MAX_REQUESTS`.
        """
        if self.sent >= MAX_REQUESTS:
            raise ProbeError(f"request cap of {MAX_REQUESTS} reached")
        self.sent += 1
        url = f"{self._base_url}/{request.version}{request.path}"
        response = self._fetch(url, request.params, self._token)
        row = summarize(request, response, self._reference if scan else None)
        if not scan:
            row = replace(row, strings="not scanned (whole conversation)", reference="see M2m")
        self.rows.append(row)
        self._keep_raw(request, response)
        return response

    def add_attributed_row(
        self, label: str, version: str, status: int | None, message: Mapping[str, JsonValue]
    ) -> None:
        """Record step M2m: M2's evidence for one attributed message. Sends nothing."""
        request = PlannedRequest("M2m", label, version, "M2, attributed message only", "", {})
        self.rows.append(summarize(request, HttpResponse(status, dict(message)), self._reference))

    def _keep_raw(self, request: PlannedRequest, response: HttpResponse) -> None:
        if self._raw_dir is None:
            return
        name = f"{self.sent:02d}-{request.step}-{request.sample}-{request.version}.json"
        text = json.dumps(response.body, ensure_ascii=False, indent=2)
        # Paging links can echo the token back; it must never be written anywhere.
        (self._raw_dir / name).write_text(text.replace(self._token, "<redacted>"), "utf-8")


def run_live(
    samples: Sequence[Sample], controls: Sequence[Sample], versions: Sequence[str], run: LiveRun
) -> list[str]:
    """Run M1-M2 once, then M3-M5 (attributed samples only) and G1-G2 for each sample.

    Args:
        samples: The collection samples.
        controls: The Send share, whose message must never be attributed.
        versions: Graph API versions, newest first.
        run: The live run that sends the requests.

    Returns:
        Notes about message attribution, for the report.
    """
    first = samples[0]
    notes: list[str] = []
    m1 = conversation_requests(first.bot_id, first.sender_id, versions[0])[0]
    conversation_id = _first_id(run.send(m1).body)
    attributions: dict[str, Attribution] = {}
    if conversation_id is None:
        notes.append("M1 returned no conversation, so M2-M5 were skipped.")
    else:
        m2 = run.send(conversation_messages_request(conversation_id, versions[0]), scan=False)
        attributions = attribute_messages(_conversation_messages(m2.body), samples, controls)
        for label, attribution in attributions.items():
            if attribution.message is not None:
                run.add_attributed_row(label, versions[0], m2.status, attribution.message)
    for sample in samples:
        found = attributions.get(sample.label)
        if found is not None:
            skipped = "" if found.message_id else "; M3-M5 skipped"
            notes.append(f"{sample.label}: {found.note}{skipped}.")
        message_id = found.message_id if found else None
        for request in sample_requests(sample, message_id, versions):
            run.send(request)
    return notes


def _first_id(body: JsonValue) -> str | None:
    data = body.get("data") if isinstance(body, dict) else None
    if isinstance(data, list) and data and isinstance(data[0], dict):
        found = data[0].get("id")
        return found if isinstance(found, str) else None
    return None


def _conversation_messages(body: JsonValue) -> list[JsonValue]:
    messages = body.get("messages") if isinstance(body, dict) else None
    data = messages.get("data") if isinstance(messages, dict) else None
    return data if isinstance(data, list) else []


def check_outside_git_trees(path: Path, what: str) -> None:
    """Refuse private files inside any Git working tree: the main repo and every worktree.

    Args:
        path: A webhook file or the raw folder (which may not exist yet).
        what: What `path` is, for the error message.

    Raises:
        ProbeError: If `path` or one of its parents holds a `.git` entry.
    """
    resolved = path.expanduser().resolve()
    if any((folder / ".git").exists() for folder in (resolved, *resolved.parents)):
        raise ProbeError(f"the {what} must be outside every Git repository and worktree")


def _check_one_chat(samples: Sequence[Sample]) -> None:
    if len({(sample.bot_id, sample.sender_id) for sample in samples}) > 1:
        raise ProbeError("all webhooks must come from the same tester's chat with the bot")


def parse_versions(text: str) -> tuple[str, ...]:
    """Parse `v27.0,v21.0`.

    Raises:
        ProbeError: If a version is not like `v27.0`.
    """
    versions = tuple(part.strip() for part in text.split(",") if part.strip())
    if not versions or any(not VERSION_PATTERN.match(version) for version in versions):
        raise ProbeError("versions must look like v27.0,v21.0")
    return versions


def build_parser() -> argparse.ArgumentParser:
    """The command line."""
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    parser.add_argument(
        "--collection-webhook",
        type=Path,
        required=True,
        help="raw webhook of a third-party reel saved into the shared collection",
    )
    parser.add_argument(
        "--send-webhook", type=Path, help="raw webhook of the same reel shared with the Send button"
    )
    parser.add_argument(
        "--own-collection-webhook",
        type=Path,
        help="raw webhook of a reel the bot owns, with a caption, saved likewise",
    )
    parser.add_argument("--host", choices=sorted(GRAPH_HOSTS), default="facebook")
    parser.add_argument("--versions", default=",".join(DEFAULT_VERSIONS))
    parser.add_argument("--live", action="store_true", help="send the read-only requests")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        help="folder outside the repository for raw bodies (owner's eyes only)",
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    fetch: Fetcher = urllib_fetch,
    ask_token: Callable[[str], str] = getpass.getpass,
) -> int:
    """Run the probe and write the report to standard output.

    Args:
        argv: Command-line arguments; `None` reads `sys.argv`.
        fetch: Sends one request (replaced in tests).
        ask_token: Hidden prompt for the token (replaced in tests).

    Returns:
        The exit status: 0 on success, 2 on a probe error.
    """
    args = build_parser().parse_args(argv)
    try:
        report = _run(args, fetch, ask_token)
    except ProbeError as error:
        sys.stderr.write(f"probe error: {error}\n")
        return 2
    sys.stdout.write("\n".join(report) + "\n")
    return 0


def _run(
    args: argparse.Namespace,
    fetch: Fetcher,
    ask_token: Callable[[str], str],
) -> list[str]:
    versions = parse_versions(args.versions)
    inputs = [
        (COLLECTION, args.collection_webhook),
        (OWN_COLLECTION, args.own_collection_webhook),
        (SEND, args.send_webhook),
    ]
    for label, path in inputs:
        if path is not None:
            check_outside_git_trees(path, f"{label} webhook file")
    if args.raw_dir is not None:
        check_outside_git_trees(args.raw_dir, "raw folder")
    samples = [read_sample(path, label) for label, path in inputs if path is not None]
    _check_one_chat(samples)
    collection_samples = [sample for sample in samples if sample.label != SEND]
    send = _find(samples, SEND)
    plan = plan_requests(collection_samples, versions)
    if len(plan) > MAX_REQUESTS:
        raise ProbeError(f"the plan has {len(plan)} requests, over the cap of {MAX_REQUESTS}")
    report = ["## W1: webhooks", "", *describe_webhooks(samples), ""]
    if not args.live:
        return [
            *report,
            f"## Plan ({len(plan)} requests at most; dry run, nothing sent)",
            "",
            *format_table([_planned_row(request) for request in plan]),
        ]
    token = read_token(ask_token)
    if args.raw_dir is not None:
        args.raw_dir.mkdir(parents=True, exist_ok=True)
    run = LiveRun(
        GRAPH_HOSTS[args.host], token, fetch, send.caption if send else None, args.raw_dir
    )
    notes = run_live(collection_samples, [send] if send else [], versions, run)
    return [
        *report,
        f"## Results ({run.sent} requests to {args.host})",
        "",
        *format_table(run.rows),
        "",
        *[f"- {note}" for note in notes],
    ]


def read_token(ask_token: Callable[[str], str]) -> str:
    """Ask for the token at a hidden prompt, and refuse to read it where input would echo.

    `getpass` falls back to echoed standard input with only a `GetPassWarning` when it can't
    switch the terminal's echo off. The warning is raised as an error here, and it comes before
    the fallback reads anything.

    Args:
        ask_token: The prompt function, `getpass.getpass` outside tests.

    Returns:
        The token, stripped.

    Raises:
        ProbeError: If input can't be hidden, or nothing was entered.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("error", getpass.GetPassWarning)
        try:
            token = ask_token(TOKEN_PROMPT).strip()
        except getpass.GetPassWarning:
            raise ProbeError(
                "hidden input is not available in this terminal, so no token was read and "
                "nothing was sent. Run the probe in an interactive terminal."
            ) from None
        except EOFError:
            raise ProbeError("no token entered") from None
    if not token:
        raise ProbeError("no token entered")
    return token


def _planned_row(request: PlannedRequest) -> ResultRow:
    return ResultRow(
        request.step,
        request.sample,
        request.version,
        f"`{request.template}`",
        "not sent",
        "-",
        "-",
        "-",
        "-",
        "-",
    )


if __name__ == "__main__":
    sys.exit(main())
