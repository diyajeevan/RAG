"""
Groups structured LogEvents into retrieval-friendly chunks.

Design choice: chunk PER SESSION rather than by fixed line-count or
character-count windows. A session is the natural semantic unit in this
domain -- a device's full lifecycle (register -> connect -> [handover] ->
end/crash) -- so retrieval returns whole, coherent stories instead of
arbitrary fragments that cut a session in half. This is the same kind of
domain-aware chunking decision that matters in real RAG systems: naive
fixed-size chunking works for prose, but structured/event data needs
chunk boundaries that respect the data's actual structure.
"""
from dataclasses import dataclass
from typing import Optional
from collections import defaultdict

from log_parser import LogEvent


@dataclass
class SessionChunk:
    session_id: str
    device: str
    node: str
    start_time: str
    end_time: str
    outcome: str  # "success" | "failure" | "incomplete"
    text: str     # the natural-language chunk that gets embedded
    event_count: int


def _summarize_outcome(events: list[LogEvent]) -> str:
    if any(e.level == "ERROR" for e in events):
        return "failure"
    if events[-1].event == "SESSION_END":
        return "success"
    return "incomplete"


def _events_to_text(events: list[LogEvent]) -> str:
    """Render a session's events as a compact natural-language narrative --
    this is what actually gets embedded, so it needs to read naturally
    enough for semantic similarity search to work well, not just be a
    dump of raw log lines."""
    device = events[0].device
    node = events[0].node
    session = events[0].session
    lines = [f"Session {session} on device {device} at node {node}:"]
    for e in events:
        desc = f"  - [{e.timestamp}] {e.event} ({e.level}, status={e.status})"
        if e.detail:
            desc += f" -- {e.detail}"
        lines.append(desc)
    outcome = _summarize_outcome(events)
    lines.append(f"Outcome: {outcome}.")
    return "\n".join(lines)


def chunk_by_session(events: list[LogEvent]) -> list[SessionChunk]:
    by_session: dict[str, list[LogEvent]] = defaultdict(list)
    for e in events:
        by_session[e.session].append(e)

    chunks = []
    for session_id, evs in by_session.items():
        evs.sort(key=lambda e: e.timestamp)
        chunks.append(
            SessionChunk(
                session_id=session_id,
                device=evs[0].device,
                node=evs[0].node,
                start_time=evs[0].timestamp,
                end_time=evs[-1].timestamp,
                outcome=_summarize_outcome(evs),
                text=_events_to_text(evs),
                event_count=len(evs),
            )
        )
    chunks.sort(key=lambda c: c.start_time)
    return chunks


if __name__ == "__main__":
    from pathlib import Path
    from log_parser import parse_log_file

    p = Path(__file__).resolve().parent.parent / "data" / "sample_system.log"
    events = parse_log_file(p)
    chunks = chunk_by_session(events)
    print(f"Built {len(chunks)} session chunks")
    failures = [c for c in chunks if c.outcome == "failure"]
    print(f"{len(failures)} failed sessions")
    print("\n--- Example chunk ---")
    print(chunks[0].text)
