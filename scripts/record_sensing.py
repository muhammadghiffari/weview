#!/usr/bin/env python3
"""Record the sensing server's room-level person count to a JSONL file.

Polls ``GET /api/v1/sensing/latest`` at a fixed interval and writes one line
per poll. Each line keeps only what ``eval_person_count.py`` needs (time,
status, source, tick, frame age, presence, count), not the raw CSI, so a
recording stays small and holds no amplitude data.

    python3 scripts/record_sensing.py --out runs/room-a.jsonl --duration 600

Row ``status`` values: ``ok`` (a count is available), ``no_count`` (the frame
says someone is present but carries no count, e.g. a detector that does not
estimate counts), ``stale`` (no frame newer than ``--max-age``), ``no_data``
and ``error``. Only ``ok`` rows are scored; the rest count as missing data.

The output file must not exist yet, so two sessions never end up in one file.

Related upstream tools: ``csi_presence_recorder.py`` records per-node
presence for ``presence_benchmark.py``; this script records the room count.

If the server enforces ``RUVIEW_API_TOKEN``, export the same variable in the
shell that runs this script; the token is read from the environment only, so
it never appears in the command line or in the recording. Redirects are
refused so the token is never forwarded to another host.

Standard library only (Python 3.9+).
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import sys
import time
import urllib.error
import urllib.request
from typing import Callable, Optional, TextIO

LATEST_PATH = "/api/v1/sensing/latest"
DEFAULT_MAX_AGE_S = 2.0


def clean_source(source: object) -> Optional[str]:
    """Return the source label without anything that names the network.

    Sources such as ``wifi:<ssid>`` carry the network name; keep only the kind.
    """
    if not isinstance(source, str) or not source:
        return None
    if source.lower().startswith("wifi:"):
        return "wifi"
    return source


def calibrated_fields(evidence: object) -> dict:
    """The calibrated field model's verdict, when the frame carries one.

    ``calibrated_presence_evidence`` is the server's second detector, bound to
    an empty-room calibration; it is absent until a calibration completes.
    Returns ``calibrated_presence``/``calibrated_count``, or nothing.
    """
    if not isinstance(evidence, dict):
        return {}
    count = evidence.get("person_count")
    presence = evidence.get("presence")
    if isinstance(count, bool) or not isinstance(count, int) or count < 0 \
            or not isinstance(presence, bool):
        return {}
    return {"calibrated_presence": presence, "calibrated_count": count}


def row_from_payload(payload: object, t: float, max_age_s: float = DEFAULT_MAX_AGE_S) -> dict:
    """Reduce one ``/api/v1/sensing/latest`` response to a recording row.

    The server omits ``estimated_persons`` when its count is 0, so a frame
    without it and without presence is 0 people. A frame that reports presence
    but no count is ``no_count``: the detector did not estimate a count, and
    reading it as 0 would invent a wrong answer.
    """
    row: dict = {"t": round(t, 3)}
    if not isinstance(payload, dict):
        return dict(row, status="error", error="response is not a JSON object")
    source = clean_source(payload.get("source"))
    if source:
        row["source"] = source
    age = payload.get("age_ms")
    if isinstance(age, (int, float)) and not isinstance(age, bool):
        row["age_ms"] = round(float(age), 1)
    if payload.get("status") == "stale":
        return dict(row, status="stale")
    classification = payload.get("classification")
    if classification is None:
        return dict(row, status="no_data")
    if not isinstance(classification, dict):
        return dict(row, status="error", error="classification is not an object")
    if "age_ms" in row and row["age_ms"] > max_age_s * 1000:
        return dict(row, status="stale")

    presence = bool(classification.get("presence", False))
    row.update(tick=payload.get("tick"), presence=presence)
    row.update(calibrated_fields(payload.get("calibrated_presence_evidence")))
    if "estimated_persons" not in payload or payload["estimated_persons"] is None:
        if presence:
            return dict(row, status="no_count")
        return dict(row, status="ok", count=0)
    estimated = payload["estimated_persons"]
    if isinstance(estimated, bool) or not isinstance(estimated, int) or estimated < 0:
        return dict(row, status="error", error="estimated_persons is not a non-negative integer")
    return dict(row, status="ok", count=estimated)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Turn every redirect into an HTTPError instead of following it."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D102
        return None


_OPENER = urllib.request.build_opener(_NoRedirect)


def fetch_latest(base_url: str, token: Optional[str], timeout: float = 2.0) -> object:
    """GET the latest sensing frame and return the decoded JSON."""
    request = urllib.request.Request(base_url.rstrip("/") + LATEST_PATH)
    if token:
        request.add_header("Authorization", "Bearer " + token)
    with _OPENER.open(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def poll_once(fetch: Callable[[], object], clock: Callable[[], float],
              max_age_s: float = DEFAULT_MAX_AGE_S) -> dict:
    """Fetch one frame and turn it into a row; failures become error rows."""
    t = clock()
    try:
        payload = fetch()
    except urllib.error.HTTPError as exc:
        return {"t": round(t, 3), "status": "error", "error": f"HTTP {exc.code}"}
    except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError) as exc:
        return {"t": round(t, 3), "status": "error", "error": type(exc).__name__}
    return row_from_payload(payload, t, max_age_s)


def record(
    out: TextIO,
    fetch: Callable[[], object],
    interval: float,
    duration: Optional[float],
    clock: Callable[[], float] = time.time,
    sleep: Callable[[float], None] = time.sleep,
    max_age_s: float = DEFAULT_MAX_AGE_S,
) -> int:
    """Poll until ``duration`` seconds have passed (or forever); return rows written.

    A slow request does not produce extra rows; the evaluator measures
    coverage by time, so the gap still counts as missing data.
    """
    start = clock()
    written = 0
    next_at = start
    while duration is None or clock() - start < duration:
        row = poll_once(fetch, clock, max_age_s)
        row["interval"] = interval  # lets the evaluator count expected rows exactly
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
    parser.add_argument("--out", required=True, help="JSONL file to create (must not exist)")
    parser.add_argument("--interval", type=float, default=0.5, help="seconds between polls")
    parser.add_argument("--duration", type=float, default=None, help="stop after N seconds")
    parser.add_argument("--max-age", type=float, default=DEFAULT_MAX_AGE_S,
                        help="frames older than this many seconds are recorded as stale (default 2)")
    args = parser.parse_args(argv)
    if args.interval <= 0:
        parser.error("--interval must be positive")
    if args.duration is not None and args.duration <= 0:
        parser.error("--duration must be positive")
    if args.max_age <= 0:
        parser.error("--max-age must be positive")

    token = os.environ.get("RUVIEW_API_TOKEN") or None
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    try:
        out = open(args.out, "x", encoding="utf-8")
    except FileExistsError:
        print(f"error: {args.out} already exists; use a new file per session", file=sys.stderr)
        return 2
    print(f"recording {args.url}{LATEST_PATH} every {args.interval}s -> {args.out}"
          " (Ctrl+C to stop)", file=sys.stderr)
    with out:
        try:
            n = record(out, lambda: fetch_latest(args.url, token), args.interval, args.duration,
                       max_age_s=args.max_age)
        except KeyboardInterrupt:
            print("stopped", file=sys.stderr)
            return 0
    print(f"wrote {n} rows", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
