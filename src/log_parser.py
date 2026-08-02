"""
Parses raw log lines into structured LogEvent records.

This mirrors the parsing approach used in the author's earlier log
pre-screening tool: regex-based extraction with named groups, tolerant of
missing optional fields, and never raises on a malformed line -- it just
skips it and keeps going.
"""
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

LOG_LINE_RE = re.compile(
    r"^(?P<timestamp>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d{3})\s+"
    r"\[(?P<level>INFO|WARN|ERROR)\]\s+"
    r"session=(?P<session>\d+)\s+"
    r"device=(?P<device>\S+)\s+"
    r"node=(?P<node>\S+)\s+"
    r"event=(?P<event>\S+)\s+"
    r"status=(?P<status>\d+)"
    r"(?:\s+detail=\"(?P<detail>[^\"]*)\")?"
)


@dataclass
class LogEvent:
    timestamp: str
    level: str
    session: str
    device: str
    node: str
    event: str
    status: int
    detail: Optional[str] = None
    raw: str = field(default="", repr=False)


def parse_line(line: str) -> Optional[LogEvent]:
    m = LOG_LINE_RE.match(line.strip())
    if not m:
        return None
    d = m.groupdict()
    return LogEvent(
        timestamp=d["timestamp"],
        level=d["level"],
        session=d["session"],
        device=d["device"],
        node=d["node"],
        event=d["event"],
        status=int(d["status"]),
        detail=d.get("detail"),
        raw=line.strip(),
    )


def parse_log_file(path: Path) -> list[LogEvent]:
    events = []
    skipped = 0
    with open(path, "r") as f:
        for line in f:
            if not line.strip():
                continue
            ev = parse_line(line)
            if ev is None:
                skipped += 1
                continue
            events.append(ev)
    if skipped:
        print(f"[log_parser] skipped {skipped} unparseable line(s)")
    return events


if __name__ == "__main__":
    p = Path(__file__).resolve().parent.parent / "data" / "sample_system.log"
    events = parse_log_file(p)
    print(f"Parsed {len(events)} events")
    print(events[0])
    errors = [e for e in events if e.level == "ERROR"]
    print(f"{len(errors)} ERROR events, e.g.: {errors[0] if errors else 'none'}")
