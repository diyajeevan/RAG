"""
Unit tests for the parser + chunker pipeline. These run fully offline --
no vector DB, no LLM, no network -- so they're fast and safe for CI.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from log_parser import parse_line, parse_log_file
from chunker import chunk_by_session

SAMPLE_LOG = Path(__file__).resolve().parent.parent / "data" / "sample_system.log"


def test_parse_line_valid():
    line = ('2026-07-28 09:01:24.355 [INFO] session=00050 device=DEV-0011 '
            'node=NODE-B1 event=SESSION_START status=0')
    ev = parse_line(line)
    assert ev is not None
    assert ev.level == "INFO"
    assert ev.session == "00050"
    assert ev.device == "DEV-0011"
    assert ev.event == "SESSION_START"
    assert ev.status == 0
    assert ev.detail is None


def test_parse_line_with_detail():
    line = ('2026-07-28 09:01:24.355 [ERROR] session=00040 device=DEV-0004 '
            'node=NODE-A2 event=AUTH_FAILURE status=1 detail="resource unavailable"')
    ev = parse_line(line)
    assert ev is not None
    assert ev.detail == "resource unavailable"


def test_parse_line_malformed_returns_none():
    assert parse_line("this is not a valid log line") is None


def test_parse_log_file_skips_bad_lines(tmp_path):
    p = tmp_path / "mixed.log"
    p.write_text(
        "garbage line\n"
        "2026-07-28 09:01:24.355 [INFO] session=00001 device=DEV-0001 "
        "node=NODE-A1 event=SESSION_START status=0\n"
    )
    events = parse_log_file(p)
    assert len(events) == 1


def test_chunk_by_session_groups_correctly():
    events = parse_log_file(SAMPLE_LOG)
    chunks = chunk_by_session(events)
    session_ids = [c.session_id for c in chunks]
    assert len(session_ids) == len(set(session_ids)), "session IDs must be unique per chunk"

    total_events_in_chunks = sum(c.event_count for c in chunks)
    assert total_events_in_chunks == len(events)


def test_chunk_outcome_failure_when_error_present():
    events = parse_log_file(SAMPLE_LOG)
    chunks = chunk_by_session(events)
    failures = [c for c in chunks if c.outcome == "failure"]
    assert len(failures) > 0
    for c in failures:
        session_events = [e for e in events if e.session == c.session_id]
        assert any(e.level == "ERROR" for e in session_events)


if __name__ == "__main__":
    import subprocess
    subprocess.run(["python3", "-m", "pytest", str(Path(__file__)), "-v"])
