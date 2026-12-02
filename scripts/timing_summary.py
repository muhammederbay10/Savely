"""Summarize the workers' timing records into markdown tables (SAV-40).

Reads JSON log lines from the indexing and chat workers (`docs/development.md`,
"Timing") and prints, for each timed part, how many records there are, the
median, the slowest and the outcomes other than success. Lines that are not
timing records are skipped. It reads files only: no network, no database.

    python -m scripts.timing_summary worker.jsonl chat_worker.jsonl

The records hold ids, names, counts and durations only, so the summary holds
no content either.
"""

import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, TextIO

# Each table: its title, the record's message, the fields that name a row, and
# the field that holds the milliseconds.
_TABLES: Final = (
    ("Indexing: queue wait", "indexing_job_started", (), "queue_wait_ms"),
    ("Indexing: whole run", "indexing_run_timed", (), "duration_ms"),
    ("Indexing: steps", "indexing_step_timed", ("step",), "duration_ms"),
    ("Indexing: fetch phases", "indexing_phase_timed", ("phase",), "duration_ms"),
    ("Indexing: share to saved note", "indexing_step_timed", ("step",), "since_received_ms"),
    ("Chat: queue wait", "chat_job_started", (), "queue_wait_ms"),
    ("Chat: whole try", "chat_run_timed", (), "duration_ms"),
    ("Chat: phases", "chat_phase_timed", ("phase", "kind"), "duration_ms"),
    ("Chat: text to answer", "chat_phase_timed", ("phase", "kind"), "since_received_ms"),
    ("Chat: agent model steps", "agent_step_timed", ("kind",), "duration_ms"),
    ("Chat: tool calls", "agent_tool_timed", ("tool",), "duration_ms"),
    ("Model calls", "model_call_timed", ("step", "phase", "role"), "duration_ms"),
)
# Outcomes that count as success, so they are not listed with the failures.
_SUCCESS: Final = frozenset({"ok", "done", "reused", "indexed", "answered"})
_NO_ROWS: Final = "(no records)"


@dataclass
class _Row:
    """The durations and outcomes of one row of a table."""

    milliseconds: list[float] = field(default_factory=list)
    outcomes: Counter[str] = field(default_factory=Counter)


def read_records(lines: Iterable[str]) -> Iterator[Mapping[str, object]]:
    """Yield the JSON objects among log lines, skipping anything else.

    Args:
        lines: Log lines, e.g. from `docker compose logs --no-log-prefix`.

    Yields:
        Each line that is a JSON object.
    """
    for line in lines:
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict):
            yield record


def summarize(records: Sequence[Mapping[str, object]]) -> str:
    """Build the markdown summary of the timing records.

    Args:
        records: Parsed log records; records of other messages are ignored.

    Returns:
        One table per timed part, with count, median and slowest in
        milliseconds, and the outcomes other than success.
    """
    sections = [
        _table(title, _rows(records, message, keys, value))
        for title, message, keys, value in _TABLES
    ]
    return "\n\n".join(sections) + "\n"


def _rows(
    records: Sequence[Mapping[str, object]],
    message: str,
    keys: Sequence[str],
    value: str,
) -> dict[str, _Row]:
    rows: defaultdict[str, _Row] = defaultdict(_Row)
    for record in records:
        milliseconds = record.get(value)
        if record.get("message") != message or not isinstance(milliseconds, int | float):
            continue
        name = " / ".join(str(record[key]) for key in keys if record.get(key) is not None)
        row = rows[name or "all"]
        row.milliseconds.append(float(milliseconds))
        outcome = record.get("outcome")
        if isinstance(outcome, str) and outcome not in _SUCCESS:
            error = record.get("error")
            row.outcomes[f"{outcome} ({error})" if error else outcome] += 1
    return dict(rows)


def _table(title: str, rows: Mapping[str, _Row]) -> str:
    lines = [f"### {title}", ""]
    if not rows:
        return "\n".join([*lines, _NO_ROWS])
    lines += ["| Part | Count | Median ms | Slowest ms | Other outcomes |", "|---|---|---|---|---|"]
    for name, row in rows.items():
        other = ", ".join(f"{outcome}: {count}" for outcome, count in row.outcomes.items())
        lines.append(
            f"| {name} | {len(row.milliseconds)} | {statistics.median(row.milliseconds):.0f} "
            f"| {max(row.milliseconds):.0f} | {other or '-'} |"
        )
    return "\n".join(lines)


def main(arguments: Sequence[str] | None = None, output: TextIO = sys.stdout) -> None:
    """Print the summary of the log files named on the command line.

    Args:
        arguments: The command line; `sys.argv[1:]` when `None`.
        output: Where the summary goes.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("logs", nargs="+", type=Path, help="JSON log files of the workers")
    paths: list[Path] = parser.parse_args(arguments).logs
    records: list[Mapping[str, object]] = []
    for path in paths:
        with path.open(encoding="utf-8") as lines:
            records.extend(read_records(lines))
    output.write(summarize(records))


if __name__ == "__main__":
    main()
