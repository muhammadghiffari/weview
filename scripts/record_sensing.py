#!/usr/bin/env python3
"""Record the sensing server's room-level person count to a JSONL file.

Polls ``GET /api/v1/sensing/latest`` at a fixed interval and writes one line
per poll. Each line keeps only what ``eval_person_count.py`` needs (time,
status, source, tick, presence, count), not the raw CSI, so a recording stays
small and holds no amplitude data.

    python3 scripts/record_sensing.py --out runs/room-a.jsonl --duration 600

Related upstream tools: ``csi_presence_recorder.py`` records per-node
presence for ``presence_benchmark.py``; this script records the room count.

If the server enforces ``RUVIEW_API_TOKEN``, export the same variable in the
shell that runs this script; the token is read from the environment only, so
it never appears in the command line or in the recording.

Standard library only (Python 3.9+).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from typing import Callable, Optional, TextIO

LATEST_PATH = "/api/v1/sensing/latest"


def row_from_payload(payload: object, t: float) -> dict:
    """Reduce one ``/api/v1/sensing/latest`` response to a recording row.

    The server omits ``estimated_persons`` when the count is 0, so a frame
    without it counts as 0 people. ``"stale"`` and ``"no data yet"`` responses
    become rows without a count, which the evaluator reports as missing data.
    """
    row: dict = {"t": round(t, 3)}
    if not isinstance(payload, dict):
        row["status"] = "error"
        row["error"] = "response is not a JSON object"
        return row
    if payload.get("status") == "stale":
        row["status"] = "stale"
        row["source"] = payload.get("source")
        return row
    if "classification" not in payload:
        row["status"] = "no_data"
        return row
    classification = payload.get("classification") or {}
    estimated = payload.get("estimated_persons")
    count = estimated if isinstance(estimated, int) and estimated >= 0 else 0
    row.update(
        status="ok",
        source=payload.get("source"),
        tick=payload.get("tick"),
        presence=bool(classification.get("presence", False)),
        count=count,
    )
    return row


def fetch_latest(base_url: str, token: Optional[str], timeout: float = 2.0) -> object:
    """GET the latest sensing frame and return the decoded JSON."""
    request = urllib.request.Request(base_url.rstrip("/") + LATEST_PATH)
    if token:
        request.add_header("Authorization", "Bearer " + token)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def poll_once(fetch: Callable[[], object], clock: Callable[[], float]) -> dict:
    """Fetch one frame and turn it into a row; failures become error rows."""
    t = clock()
    try:
        payload = fetch()
    except urllib.error.HTTPError as exc:
        return {"t": round(t, 3), "status": "error", "error": f"HTTP {exc.code}"}
    except (urllib.error.URLError, OSError, ValueError) as exc:
        return {"t": round(t, 3), "status": "error", "error": type(exc).__name__}
    return row_from_payload(payload, t)


def record(
    out: TextIO,
    fetch: Callable[[], object],
    interval: float,
    duration: Optional[float],
    clock: Callable[[], float] = time.time,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    """Poll until ``duration`` seconds have passed (or forever); return rows written."""
    start = clock()
    written = 0
    next_at = start
    while duration is None or clock() - start < duration:
        row = poll_once(fetch, clock)
        out.write(json.dumps(row, sort_keys=True) + "\n")
        out.flush()
        written += 1
        next_at += interval
        delay = next_at - clock()
        if delay > 0:
            sleep(delay)
        else:
            next_at = clock()  # fell behind: do not burst to catch up
    return written


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description="Record the sensing server's person count to JSONL.")
    parser.add_argument("--url", default="http://localhost:8080", help="sensing server base URL")
    parser.add_argument("--out", required=True, help="JSONL file to write (appends)")
    parser.add_argument("--interval", type=float, default=0.5, help="seconds between polls")
    parser.add_argument("--duration", type=float, default=None, help="stop after N seconds")
    args = parser.parse_args(argv)
    if args.interval <= 0:
        parser.error("--interval must be positive")
    if args.duration is not None and args.duration <= 0:
        parser.error("--duration must be positive")

    token = os.environ.get("RUVIEW_API_TOKEN") or None
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    print(f"recording {args.url}{LATEST_PATH} every {args.interval}s -> {args.out}"
          " (Ctrl+C to stop)", file=sys.stderr)
    with open(args.out, "a", encoding="utf-8") as out:
        try:
            n = record(out, lambda: fetch_latest(args.url, token), args.interval, args.duration)
        except KeyboardInterrupt:
            print("stopped", file=sys.stderr)
            return 0
    print(f"wrote {n} rows", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
