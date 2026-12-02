"""The timing summary: medians, the slowest and failures per timed part, from log lines."""

import io
import json
from pathlib import Path

from scripts.timing_summary import main, read_records, summarize


def line(message: str, **fields: object) -> str:
    return json.dumps({"message": message, "level": "INFO", **fields})


def test_steps_are_summarized_with_median_slowest_and_failures() -> None:
    lines = [
        line("indexing_step_timed", step="classify", outcome="done", duration_ms=100.0),
        line("indexing_step_timed", step="classify", outcome="done", duration_ms=300.0),
        line(
            "indexing_step_timed",
            step="classify",
            outcome="error",
            error="ModelUnavailableError",
            duration_ms=900.0,
        ),
        line("indexing_step_timed", step="fetch", outcome="reused", duration_ms=1.0),
        "not json at all",
        line("saved_item_indexed", cost_usd=0.01),
    ]

    summary = summarize(list(read_records(lines)))

    assert "| classify | 3 | 300 | 900 | error (ModelUnavailableError): 1 |" in summary
    assert "| fetch | 1 | 1 | 1 | - |" in summary
    assert "### Chat: phases\n\n(no records)" in summary


def test_rows_are_named_by_every_field_that_is_set() -> None:
    lines = [
        line("chat_phase_timed", phase="send", kind="answer", duration_ms=1900.0),
        line("chat_phase_timed", phase="agent", duration_ms=4000.0),
        line("model_call_timed", step="normalize", role="classifier", duration_ms=380.0),
    ]

    summary = summarize(list(read_records(lines)))

    assert "| send / answer | 1 | 1900 | 1900 | - |" in summary
    assert "| agent | 1 | 4000 | 4000 | - |" in summary
    assert "| normalize / classifier | 1 | 380 | 380 | - |" in summary


def test_the_share_to_note_time_comes_from_the_confirm_step(tmp_path: Path) -> None:
    log = tmp_path / "worker.jsonl"
    log.write_text(
        "\n".join(
            [
                line(
                    "indexing_step_timed",
                    step="confirm",
                    duration_ms=1900.0,
                    since_received_ms=54000.0,
                ),
                line("indexing_job_started", queue_wait_ms=3000.0),
            ]
        ),
        encoding="utf-8",
    )
    output = io.StringIO()

    main([str(log)], output)

    summary = output.getvalue()
    share_to_note = summary.split("### Indexing: share to saved note")[1].split("###")[0]
    assert "| confirm | 1 | 54000 | 54000 | - |" in share_to_note
    assert "| all | 1 | 3000 | 3000 | - |" in summary
