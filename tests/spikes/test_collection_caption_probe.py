import email.message
import getpass
import io
import json
import os
import sys
import types
import urllib.request
import urllib.response
from collections.abc import Mapping
from pathlib import Path

import pytest

from scripts.spikes import collection_caption_probe as probe
from scripts.spikes.collection_caption_probe import HttpResponse

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "webhooks"
FAKE_TOKEN = "EAA-test-not-a-real-token"
CAPTION = "Beyaz pizza, Maslak'ta yeni açılan yerde 🍕\n#maslak"
CONVERSATION_ID = "aWdfZAGFAKECONVERSATION"
GRAPH_MESSAGE_ID = "aWdfZAGFAKEGRAPHMESSAGE"
SEND_GRAPH_MESSAGE_ID = "aWdfZAGFAKESENDMESSAGE"
SENDER_ID = "1000000000000001"
BOT_ID = "17840000000000001"
COLLECTION_TIMESTAMP_MS = 1768481618664
# The collection fixture's webhook is at 1768481618664 ms (2026-01-15 12:53:38.664 UTC).
MATCHING_CREATED_TIME = "2026-01-15T12:53:37+0000"
FAR_CREATED_TIME = "2026-01-15T12:40:00+0000"


def load(name: str) -> object:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def write_webhook(folder: Path, name: str, body: object) -> Path:
    path = folder / name
    path.write_text(json.dumps(body), encoding="utf-8")
    return path


def send_share_with_caption(reel_video_id: str) -> object:
    body = load("instagram_reel_share.json")
    assert isinstance(body, dict)
    payload = body["entry"][0]["messaging"][0]["message"]["attachments"][0]["payload"]
    payload["title"] = CAPTION
    payload["reel_video_id"] = reel_video_id
    return body


def inbound(message_id: str, created_time: str, **extra: object) -> dict[str, object]:
    return {"id": message_id, "created_time": created_time, "from": {"id": SENDER_ID}, **extra}


def outbound(message_id: str, created_time: str) -> dict[str, object]:
    return {"id": message_id, "created_time": created_time, "from": {"id": BOT_ID}}


def with_timestamp(body: object, timestamp_ms: int) -> object:
    assert isinstance(body, dict)
    body["entry"][0]["messaging"][0]["timestamp"] = timestamp_ms
    return body


def caption_share(created_time: str, message_id: str = SEND_GRAPH_MESSAGE_ID) -> dict[str, object]:
    share = {"data": [{"type": "ig_reel", "description": CAPTION}]}
    return inbound(message_id, created_time, is_unsupported=True, shares=share)


class FakeGraph:
    """Answers like the Graph API for M1/M2 and a configurable answer for everything else."""

    def __init__(
        self, other: HttpResponse, messages: list[dict[str, object]] | None = None
    ) -> None:
        self.other = other
        self.messages = (
            messages
            if messages is not None
            else [
                inbound("other", FAR_CREATED_TIME),
                inbound(GRAPH_MESSAGE_ID, MATCHING_CREATED_TIME, is_unsupported=True),
            ]
        )
        self.calls: list[tuple[str, Mapping[str, str], str]] = []

    def __call__(self, url: str, params: Mapping[str, str], token: str) -> HttpResponse:
        self.calls.append((url, params, token))
        if url.endswith("/conversations"):
            return HttpResponse(200, {"data": [{"id": CONVERSATION_ID, "updated_time": "x"}]})
        if url.endswith(f"/{CONVERSATION_ID}"):
            body = {"messages": {"data": self.messages}, "id": CONVERSATION_ID}
            return HttpResponse(200, body)
        return self.other


def never_asked(prompt: str) -> str:
    raise AssertionError("a dry run must not ask for a token")


def test_collection_save_fixture_yields_asset_id_and_no_caption() -> None:
    sample = probe.parse_sample(load("instagram_collection_save_reel_with_caption.json"), "c")

    assert sample.attachment_type == "unsupported_type"
    assert sample.payload_keys == ("url",)
    assert sample.asset_id == "18000000000001101"
    assert sample.caption is None
    assert sample.media_id == "18000000000001101"


def test_send_share_fixture_yields_reel_video_id_and_caption() -> None:
    sample = probe.parse_sample(load("instagram_reel_share.json"), probe.SEND)

    assert sample.attachment_type == "ig_reel"
    assert sample.asset_id is None
    assert sample.reel_video_id == "18000000000000201"
    assert sample.caption


def test_text_message_is_rejected_with_a_clear_error() -> None:
    with pytest.raises(probe.ProbeError, match="not a message with an attachment"):
        probe.parse_sample(load("instagram_text_short.json"), "c")


def test_webhook_facts_report_asset_id_match_without_values() -> None:
    collection = probe.parse_sample(
        load("instagram_collection_save_reel_with_caption.json"), probe.COLLECTION
    )
    send = probe.parse_sample(send_share_with_caption("18000000000001101"), probe.SEND)

    lines = "\n".join(probe.describe_webhooks([collection, send]))

    assert "equals the Send share's `reel_video_id`: yes" in lines
    assert f"yes ({len(CAPTION)} chars)" in lines
    assert CAPTION not in lines
    assert "18000000000001101" not in lines


def test_plan_for_three_samples_fits_the_cap() -> None:
    collection = probe.parse_sample(
        load("instagram_collection_save_reel_with_caption.json"), probe.COLLECTION
    )
    own = probe.parse_sample(load("instagram_collection_save_reel_1.json"), probe.OWN_COLLECTION)

    plan = probe.plan_requests([collection, own], probe.DEFAULT_VERSIONS)

    assert [request.step for request in plan[:2]] == ["M1", "M2"]
    per_sample = ["M3", "M3", "M4", "M5", "G1", "G1", "G2", "G2"]
    assert [request.step for request in plan[2:]] == per_sample * 2
    assert len(plan) <= probe.MAX_REQUESTS


def collection_sample(timestamp_ms: int = COLLECTION_TIMESTAMP_MS) -> probe.Sample:
    body = with_timestamp(load("instagram_collection_save_reel_with_caption.json"), timestamp_ms)
    return probe.parse_sample(body, probe.COLLECTION)


def send_sample(timestamp_ms: int) -> probe.Sample:
    body = with_timestamp(send_share_with_caption("18000000000001101"), timestamp_ms)
    return probe.parse_sample(body, probe.SEND)


def test_single_inbound_message_in_window_is_attributed() -> None:
    messages = [inbound("far", FAR_CREATED_TIME), inbound("near", MATCHING_CREATED_TIME)]

    found = probe.attribute_messages(messages, [collection_sample()], [])

    attribution = found[probe.COLLECTION]
    assert attribution.message_id == "near"
    assert attribution.message == messages[1]
    assert "1.7 s" in attribution.note


def test_message_outside_tolerance_is_inconclusive() -> None:
    found = probe.attribute_messages([inbound("far", FAR_CREATED_TIME)], [collection_sample()], [])

    assert found[probe.COLLECTION].message_id is None
    assert "inconclusive" in found[probe.COLLECTION].note


def test_send_control_seconds_after_the_save_makes_attribution_inconclusive() -> None:
    # The reviewer's reproduction: C1's Graph message at 12:53:36, the Send share's at 12:53:38.
    messages = [
        inbound(GRAPH_MESSAGE_ID, "2026-01-15T12:53:36+0000"),
        caption_share("2026-01-15T12:53:38+0000"),
    ]

    found = probe.attribute_messages(
        messages, [collection_sample()], [send_sample(COLLECTION_TIMESTAMP_MS + 1336)]
    )

    assert found[probe.COLLECTION].message_id is None
    assert "inconclusive" in found[probe.COLLECTION].note


def test_two_inbound_messages_inside_the_window_are_ambiguous() -> None:
    messages = [
        inbound("first", "2026-01-15T12:53:34+0000"),
        inbound("second", "2026-01-15T12:53:42+0000"),
    ]

    found = probe.attribute_messages(messages, [collection_sample()], [])

    assert found[probe.COLLECTION].message_id is None
    assert "2 inbound messages" in found[probe.COLLECTION].note


def test_outbound_messages_are_never_attributed() -> None:
    messages = [
        outbound("bot-reply", "2026-01-15T12:53:38+0000"),
        inbound(GRAPH_MESSAGE_ID, "2026-01-15T12:53:33+0000"),
    ]

    found = probe.attribute_messages(messages, [collection_sample()], [])

    assert found[probe.COLLECTION].message_id == GRAPH_MESSAGE_ID


def test_message_without_sender_is_not_attributed() -> None:
    messages = [{"id": GRAPH_MESSAGE_ID, "created_time": MATCHING_CREATED_TIME}]

    found = probe.attribute_messages(messages, [collection_sample()], [])

    assert found[probe.COLLECTION].message_id is None


def test_one_message_cannot_be_attributed_to_two_samples() -> None:
    own_body = with_timestamp(
        load("instagram_collection_save_reel_1.json"), COLLECTION_TIMESTAMP_MS + 5000
    )
    own = probe.parse_sample(own_body, probe.OWN_COLLECTION)
    messages = [inbound(GRAPH_MESSAGE_ID, "2026-01-15T12:53:40+0000")]

    found = probe.attribute_messages(messages, [collection_sample(), own], [])

    assert found[probe.COLLECTION].message_id is None
    assert found[probe.OWN_COLLECTION].message_id is None
    assert "also within" in found[probe.COLLECTION].note


def test_webhooks_closer_than_the_minimum_gap_are_flagged() -> None:
    lines = "\n".join(
        probe.describe_webhooks([collection_sample(), send_sample(COLLECTION_TIMESTAMP_MS + 1336)])
    )

    assert "1 s apart, under 30 s" in lines
    assert "Record again" in lines


def test_summary_reports_lengths_and_reference_location_not_text() -> None:
    request = probe.PlannedRequest("G2", "collection", "v27.0", "/{asset_id}", "/1", {})
    body = {"id": "1", "caption": f"  {CAPTION}  ", "media_type": "VIDEO"}

    row = probe.summarize(request, HttpResponse(200, body), CAPTION)

    assert row.caption == f"yes ({len(CAPTION) + 4} chars)"
    assert row.reference == "found (exact) at `caption`"
    assert row.fields == "caption, id, media_type"
    assert CAPTION not in "|".join(probe.format_table([row]))


def test_summary_finds_caption_inside_a_longer_share_description() -> None:
    request = probe.PlannedRequest("M3", "collection", "v27.0", "/{m}", "/m", {})
    body = {"shares": {"data": [{"description": f"@creator {CAPTION}"}]}}

    row = probe.summarize(request, HttpResponse(200, body), CAPTION)

    assert row.reference == "found (inside) at `shares.data[0].description`"
    assert row.caption == "no"


def test_summary_of_graph_error_shows_code_subcode_and_type_only() -> None:
    request = probe.PlannedRequest("G1", "collection", "v27.0", "/{asset_id}", "/1", {})
    error = {
        "message": "Object with ID '1' does not exist",
        "type": "GraphMethodException",
        "code": 100,
        "error_subcode": 33,
    }

    row = probe.summarize(request, HttpResponse(400, {"error": error}), None)

    assert row.status == "400"
    assert row.error == "100/33 (GraphMethodException)"
    assert row.strings == "-"
    assert row.reference == "n/a"
    assert "does not exist" not in "|".join(probe.format_table([row]))


def test_dry_run_sends_nothing_and_prints_plan(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    webhook = write_webhook(
        tmp_path, "c1.json", load("instagram_collection_save_reel_with_caption.json")
    )

    def no_network(url: str, params: Mapping[str, str], token: str) -> HttpResponse:
        raise AssertionError("a dry run must not send requests")

    status = probe.main(["--collection-webhook", str(webhook)], no_network, never_asked)

    output = capsys.readouterr().out
    assert status == 0
    assert "dry run, nothing sent" in output
    assert "`/{asset_id}?fields=id`" in output
    assert "18000000000001101" not in output


def test_live_run_sends_token_in_header_and_reports_recovered_caption(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    collection = write_webhook(
        tmp_path, "c1.json", load("instagram_collection_save_reel_with_caption.json")
    )
    send = write_webhook(tmp_path, "s1.json", send_share_with_caption("18000000000001101"))
    graph = FakeGraph(HttpResponse(200, {"id": "18000000000001101", "caption": CAPTION}))

    status = probe.main(
        ["--collection-webhook", str(collection), "--send-webhook", str(send), "--live"],
        graph,
        lambda prompt: f" {FAKE_TOKEN}\n",
    )

    output = capsys.readouterr().out
    assert status == 0
    assert len(graph.calls) == 10
    assert all(token == FAKE_TOKEN for _, _, token in graph.calls)
    assert all(
        FAKE_TOKEN not in url and FAKE_TOKEN not in str(params) for url, params, _ in graph.calls
    )
    assert graph.calls[2][0] == f"https://graph.facebook.com/v27.0/{GRAPH_MESSAGE_ID}"
    assert graph.calls[-1][0] == "https://graph.facebook.com/v21.0/18000000000001101"
    assert "collection: attributed (1.7 s from the webhook)." in output
    assert "found (exact) at `caption`" in output
    assert FAKE_TOKEN not in output
    assert CAPTION not in output
    assert GRAPH_MESSAGE_ID not in output


def test_live_run_skips_message_steps_when_no_message_matches(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    body = load("instagram_collection_save_reel_with_caption.json")
    assert isinstance(body, dict)
    body["entry"][0]["messaging"][0]["timestamp"] = 1768400000000
    collection = write_webhook(tmp_path, "c1.json", body)
    graph = FakeGraph(HttpResponse(400, {"error": {"code": 100, "error_subcode": 33}}))

    status = probe.main(
        ["--collection-webhook", str(collection), "--live"], graph, lambda prompt: FAKE_TOKEN
    )

    output = capsys.readouterr().out
    assert status == 0
    assert [call[0].rsplit("/", 1)[-1] for call in graph.calls[2:]] == ["18000000000001101"] * 4
    assert "inconclusive: no inbound message within 10 s; M3-M5 skipped" in output


def test_raw_bodies_are_kept_with_the_token_redacted(tmp_path: Path) -> None:
    collection = write_webhook(
        tmp_path, "c1.json", load("instagram_collection_save_reel_with_caption.json")
    )
    raw_dir = tmp_path / "raw"
    echo = HttpResponse(200, {"paging": {"next": f"https://x/?access_token={FAKE_TOKEN}"}})

    status = probe.main(
        ["--collection-webhook", str(collection), "--live", "--raw-dir", str(raw_dir)],
        FakeGraph(echo),
        lambda prompt: FAKE_TOKEN,
    )

    files = sorted(raw_dir.iterdir())
    assert status == 0
    assert files
    assert all(FAKE_TOKEN not in path.read_text(encoding="utf-8") for path in files)


def test_files_inside_a_git_tree_are_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / ".git").write_text("gitdir: elsewhere", encoding="utf-8")
    webhook = write_webhook(
        tmp_path, "c1.json", load("instagram_collection_save_reel_with_caption.json")
    )

    status = probe.main(
        ["--collection-webhook", str(webhook)], FakeGraph(HttpResponse(200, {})), never_asked
    )

    assert status == 2
    assert "outside every Git repository" in capsys.readouterr().err


def test_empty_token_stops_before_any_request(tmp_path: Path) -> None:
    webhook = write_webhook(
        tmp_path, "c1.json", load("instagram_collection_save_reel_with_caption.json")
    )
    graph = FakeGraph(HttpResponse(200, {}))

    status = probe.main(["--collection-webhook", str(webhook), "--live"], graph, lambda p: "  ")

    assert status == 2
    assert graph.calls == []


def test_request_cap_is_enforced() -> None:
    run = probe.LiveRun(
        "https://graph.facebook.com", FAKE_TOKEN, FakeGraph(HttpResponse(200, {})), None, None
    )
    request = probe.PlannedRequest("G1", "c", "v27.0", "/{asset_id}", "/1", {})
    for _ in range(probe.MAX_REQUESTS):
        run.send(request)

    with pytest.raises(probe.ProbeError, match="request cap"):
        run.send(request)


@pytest.mark.parametrize("text", ["27.0", "v27", "v27.0,latest", ""])
def test_malformed_versions_are_refused(text: str) -> None:
    with pytest.raises(probe.ProbeError):
        probe.parse_versions(text)


def run_with_send(tmp_path: Path, send_timestamp_ms: int, graph: FakeGraph) -> int:
    collection = write_webhook(
        tmp_path, "c1.json", load("instagram_collection_save_reel_with_caption.json")
    )
    send_body = with_timestamp(send_share_with_caption("18000000000001101"), send_timestamp_ms)
    send = write_webhook(tmp_path, "s1.json", send_body)
    status = probe.main(
        ["--collection-webhook", str(collection), "--send-webhook", str(send), "--live"],
        graph,
        lambda prompt: FAKE_TOKEN,
    )
    return status


def test_reviewer_reproduction_reports_no_send_caption_as_collection_evidence(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    messages = [
        inbound(GRAPH_MESSAGE_ID, "2026-01-15T12:53:36+0000"),
        caption_share("2026-01-15T12:53:38+0000"),
    ]
    graph = FakeGraph(HttpResponse(400, {"error": {"code": 100, "error_subcode": 33}}), messages)

    status = run_with_send(tmp_path, COLLECTION_TIMESTAMP_MS + 1336, graph)

    output = capsys.readouterr().out
    assert status == 0
    assert not any(
        SEND_GRAPH_MESSAGE_ID in url or GRAPH_MESSAGE_ID in url for url, _, _ in graph.calls
    )
    assert "found (" not in output
    assert "collection: inconclusive" in output


def test_caption_only_in_the_send_share_is_not_found_for_the_collection_save(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    messages = [
        inbound(GRAPH_MESSAGE_ID, MATCHING_CREATED_TIME, is_unsupported=True),
        caption_share("2026-01-15T12:54:40+0000"),
    ]
    graph = FakeGraph(HttpResponse(200, {"id": GRAPH_MESSAGE_ID, "is_unsupported": True}), messages)

    status = run_with_send(tmp_path, COLLECTION_TIMESTAMP_MS + 62_000, graph)

    output = capsys.readouterr().out
    assert status == 0
    assert graph.calls[2][0].endswith(f"/{GRAPH_MESSAGE_ID}")
    assert "| M2m | collection |" in output
    assert "found (" not in output
    assert "collection: attributed" in output


class FakeNetwork(urllib.request.BaseHandler):
    """Stands in for the socket layer: records each request and answers with a redirect."""

    handler_order = 100  # before the real HTTP(S) handlers, so nothing leaves the machine

    def __init__(self, location: str) -> None:
        self.location = location
        self.requests: list[tuple[str, str | None]] = []

    def https_open(self, request: urllib.request.Request) -> urllib.response.addinfourl:
        return self._answer(request)

    def http_open(self, request: urllib.request.Request) -> urllib.response.addinfourl:
        return self._answer(request)

    def _answer(self, request: urllib.request.Request) -> urllib.response.addinfourl:
        self.requests.append((request.full_url, request.get_header("Authorization")))
        headers = email.message.Message()
        if len(self.requests) == 1:
            headers["Location"] = self.location
            response = urllib.response.addinfourl(io.BytesIO(b"{}"), headers, request.full_url, 302)
            response.msg = "Found"
            return response
        response = urllib.response.addinfourl(
            io.BytesIO(b'{"ok": true}'), headers, request.full_url, 200
        )
        response.msg = "OK"
        return response


REDIRECT_TARGETS = [
    "https://collector.example.net/steal",  # another host
    "http://graph.facebook.com/v27.0/me",  # HTTPS to HTTP
]


@pytest.mark.parametrize("location", REDIRECT_TARGETS)
def test_fake_network_redirect_is_followed_by_a_default_opener(location: str) -> None:
    # Control: proves the fake network really triggers urllib's redirect handling, so the
    # probe's own regression below is not vacuous.
    network = FakeNetwork(location)
    request = urllib.request.Request(
        "https://graph.facebook.com/v27.0/1", headers={"Authorization": f"Bearer {FAKE_TOKEN}"}
    )

    urllib.request.build_opener(network).open(request)

    assert [url for url, _ in network.requests][1] == location
    assert network.requests[1][1] == f"Bearer {FAKE_TOKEN}"


@pytest.mark.parametrize("location", REDIRECT_TARGETS)
def test_transport_reports_redirect_without_following_or_forwarding_the_token(
    location: str,
) -> None:
    network = FakeNetwork(location)
    run = probe.LiveRun(
        "https://graph.facebook.com", FAKE_TOKEN, probe.make_urllib_fetch(network), None, None
    )
    request = probe.PlannedRequest(
        "G1", "collection", "v27.0", "/{asset_id}", "/1", {"fields": "id"}
    )

    response = run.send(request)

    assert response.status == 302
    assert network.requests == [
        ("https://graph.facebook.com/v27.0/1?fields=id", f"Bearer {FAKE_TOKEN}")
    ]
    assert run.sent == len(network.requests) == 1
    assert run.rows[0].error == "redirect not followed"
    assert location not in "|".join(probe.format_table(run.rows))


def test_unavailable_echo_control_stops_before_reading_input_or_sending(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    webhook = write_webhook(
        tmp_path, "c1.json", load("instagram_collection_save_reel_with_caption.json")
    )
    graph = FakeGraph(HttpResponse(200, {}))
    stdin = io.StringIO(f"{FAKE_TOKEN}\n")
    no_tty = types.SimpleNamespace(
        open=lambda *args: (_ for _ in ()).throw(OSError("no tty")),
        O_RDWR=os.O_RDWR,
        O_NOCTTY=os.O_NOCTTY,
    )
    monkeypatch.setattr(getpass, "os", no_tty)
    monkeypatch.setattr(sys, "stdin", stdin)

    status = probe.main(["--collection-webhook", str(webhook), "--live"], graph, getpass.getpass)

    captured = capsys.readouterr()
    assert status == 2
    assert graph.calls == []
    assert stdin.tell() == 0
    assert "hidden input is not available" in captured.err
    assert FAKE_TOKEN not in captured.err + captured.out
