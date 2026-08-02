"""
Generates synthetic distributed-system test logs for the RAG Log Intelligence
Assistant demo.

These logs are entirely synthetic and generic (device registration, session
setup, connection errors, timeouts) -- modeled on the *shape* of real
telecom/system test logs without using any proprietary log formats,
identifiers, or data.
"""
import random
from datetime import datetime, timedelta
from pathlib import Path

random.seed(42)

EVENT_TYPES = [
    ("SESSION_START", "INFO"),
    ("DEVICE_REGISTER_REQ", "INFO"),
    ("DEVICE_REGISTER_RESP", "INFO"),
    ("CONN_SETUP_REQ", "INFO"),
    ("CONN_SETUP_RESP", "INFO"),
    ("HANDOVER_REQ", "INFO"),
    ("HANDOVER_RESP", "INFO"),
    ("HEARTBEAT_TIMEOUT", "WARN"),
    ("CONN_ERROR", "ERROR"),
    ("AUTH_FAILURE", "ERROR"),
    ("SESSION_CRASH", "ERROR"),
    ("SESSION_END", "INFO"),
]

DEVICES = [f"DEV-{i:04d}" for i in range(1, 26)]
NODES = ["NODE-A1", "NODE-A2", "NODE-B1", "NODE-B2"]

STATUS_CODES = {
    "INFO": [0],
    "WARN": [0, 1],
    "ERROR": [1, 2, 3],
}

FAILURE_REASONS = [
    "timeout waiting for ack",
    "malformed header",
    "sequence number mismatch",
    "resource unavailable",
    "authentication token expired",
    "unexpected peer disconnect",
]


def gen_session_events(session_id: int, device: str, node: str, start_time: datetime, force_failure: bool = False):
    events = []
    t = start_time

    def emit(event_type, level, extra=""):
        nonlocal t
        t += timedelta(milliseconds=random.randint(50, 900))
        status = random.choice(STATUS_CODES[level])
        line = (
            f"{t.strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]} [{level}] "
            f"session={session_id:05d} device={device} node={node} "
            f"event={event_type} status={status}"
        )
        if extra:
            line += f" detail=\"{extra}\""
        events.append(line)

    emit("SESSION_START", "INFO")
    emit("DEVICE_REGISTER_REQ", "INFO")
    emit("DEVICE_REGISTER_RESP", "INFO")
    emit("CONN_SETUP_REQ", "INFO")

    if force_failure and random.random() < 0.6:
        reason = random.choice(FAILURE_REASONS)
        emit("CONN_ERROR", "ERROR", reason)
        emit("SESSION_CRASH", "ERROR", reason)
        return events

    emit("CONN_SETUP_RESP", "INFO")

    if random.random() < 0.25:
        emit("HANDOVER_REQ", "INFO")
        if random.random() < 0.15 or force_failure:
            reason = random.choice(FAILURE_REASONS)
            emit("HANDOVER_RESP", "ERROR", reason)
        else:
            emit("HANDOVER_RESP", "INFO")

    if random.random() < 0.1:
        emit("HEARTBEAT_TIMEOUT", "WARN", "no heartbeat within window")

    if force_failure and random.random() < 0.3:
        reason = random.choice(FAILURE_REASONS)
        emit("AUTH_FAILURE", "ERROR", reason)
        emit("SESSION_CRASH", "ERROR", reason)
        return events

    emit("SESSION_END", "INFO")
    return events


def generate_log_file(path: Path, num_sessions: int = 60, failure_rate: float = 0.25):
    start = datetime(2026, 7, 28, 9, 0, 0)
    all_lines = []
    for sid in range(1, num_sessions + 1):
        device = random.choice(DEVICES)
        node = random.choice(NODES)
        session_start = start + timedelta(seconds=random.randint(0, 3600 * 6))
        force_failure = random.random() < failure_rate
        all_lines.extend(gen_session_events(sid, device, node, session_start, force_failure))

    # Logs aren't perfectly time-sorted across sessions in real systems either --
    # interleave them the way concurrent sessions actually would be.
    all_lines.sort(key=lambda l: l.split(" ", 2)[0] + " " + l.split(" ", 2)[1])

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(all_lines) + "\n")
    print(f"Wrote {len(all_lines)} log lines across {num_sessions} sessions -> {path}")


if __name__ == "__main__":
    out_path = Path(__file__).resolve().parent.parent / "data" / "sample_system.log"
    generate_log_file(out_path, num_sessions=60, failure_rate=0.25)
