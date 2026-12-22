#!/usr/bin/env python3
"""Score a recorded room-level person count against hand-written labels.

Inputs:

* a recording from ``record_sensing.py`` (JSONL, one poll per line), and
* a labels CSV with a header row ``start_s,end_s,count`` (an optional fourth
  ``note`` column is ignored). Times are seconds from the first row of the
  recording; ``#`` lines are comments. Example::

      start_s,end_s,count,note
      0,120,0,empty room
      130,250,1,one person sitting at the desk
      260,380,1,one person walking

Rows outside every label interval are not scored (use the gaps for walking in
and out). ``--margin`` also skips the first seconds of each interval.

Missing data is measured by time: each interval expects one row per poll
interval, and every expected row without a usable count (a stale frame, an
error, a timeout, a frame without a count, or no row at all) is missing.
Intervals below ``--min-coverage`` are listed as a warning.

    python3 scripts/eval_person_count.py runs/room-a.jsonl runs/room-a.labels.csv

This is meant for setups without the radar reference that upstream's
``presence_benchmark.py`` and ``track_benchmark.py`` need. Hand labels are
only as good as the person writing them, consecutive rows are not independent
samples, and a run with a simulated source is not a hardware measurement; the
report says so instead of hiding it.

Standard library only (Python 3.9+).
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from dataclasses import dataclass
from typing import Iterable, List, Optional


class InputError(ValueError):
    """A recording or labels file that cannot be scored."""


@dataclass(frozen=True)
class Label:
    start: float
    end: float
    count: int


def parse_labels(lines: Iterable[str]) -> List[Label]:
    """Parse the labels CSV; reject bad rows and overlapping intervals."""
    content = [ln for ln in lines if ln.strip() and not ln.lstrip().startswith("#")]
    reader = csv.reader(content)
    header = next(reader, None)
    if header is None:
        raise InputError("labels file is empty")
    names = [h.strip().lower() for h in header]
    if names[:3] != ["start_s", "end_s", "count"]:
        raise InputError("labels header must start with start_s,end_s,count")
    labels: List[Label] = []
    for number, fields in enumerate(reader, start=2):
        if len(fields) < 3:
            raise InputError(f"labels row {number}: expected start_s,end_s,count")
        try:
            start, end = float(fields[0]), float(fields[1])
            count = int(fields[2])
        except ValueError:
            raise InputError(
                f"labels row {number}: start_s/end_s must be numbers and count an integer") from None
        if not 0 <= start < end:
            raise InputError(f"labels row {number}: need 0 <= start_s < end_s")
        if count < 0:
            raise InputError(f"labels row {number}: count must be >= 0")
        labels.append(Label(start, end, count))
    if not labels:
        raise InputError("labels file has no intervals")
    labels.sort(key=lambda lb: lb.start)
    for previous, current in zip(labels, labels[1:]):
        if current.start < previous.end:
            raise InputError(
                f"labels overlap: {previous.start}-{previous.end} and {current.start}-{current.end}")
    return labels


def parse_recording(lines: Iterable[str]) -> List[dict]:
    """Parse the JSONL recording; every row needs a numeric ``t`` and a ``status``."""
    rows = []
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            raise InputError(f"recording line {number}: not JSON") from None
        if not isinstance(row, dict) or not isinstance(row.get("t"), (int, float)) \
                or isinstance(row.get("t"), bool) or "status" not in row:
            raise InputError(f"recording line {number}: needs a numeric 't' and a 'status'")
        if row["status"] == "ok":
            count = row.get("count")
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                raise InputError(
                    f"recording line {number}: an 'ok' row needs a non-negative integer 'count'")
        rows.append(row)
    if not rows:
        raise InputError("recording is empty")
    rows.sort(key=lambda r: r["t"])
    return rows


DETECTORS = ("heuristic", "calibrated")


def select_detector(rows: List[dict], detector: str) -> List[dict]:
    """Rows as seen by one detector.

    ``heuristic`` keeps ``count``/``presence`` as recorded. ``calibrated`` uses
    ``calibrated_count``/``calibrated_presence`` from the empty-room field
    model; a row without them counts as missing (``no_calibrated``).
    """
    if detector == "heuristic":
        return rows
    if detector != "calibrated":
        raise InputError(f"unknown detector {detector!r}")
    selected = []
    for row in rows:
        count = row.get("calibrated_count")
        if isinstance(count, int) and not isinstance(count, bool) and count >= 0:
            selected.append(dict(row, status="ok", count=count,
                                 presence=bool(row.get("calibrated_presence", count > 0))))
        elif row["status"] in ("ok", "no_count"):
            selected.append({k: v for k, v in row.items() if k not in ("count", "presence")}
                            | {"status": "no_calibrated"})
        else:
            selected.append(row)
    return selected


def poll_interval(rows: List[dict]) -> Optional[float]:
    """The poll interval the recorder wrote, else the median spacing between rows.

    The recorded value is preferred: when slow requests dominate, the median
    spacing grows and would make missing data look smaller than it is.
    """
    recorded = [r["interval"] for r in rows
                if isinstance(r.get("interval"), (int, float)) and not isinstance(r["interval"], bool)
                and r["interval"] > 0]
    if recorded:
        return min(recorded)
    gaps = [b["t"] - a["t"] for a, b in zip(rows, rows[1:]) if b["t"] > a["t"]]
    return statistics.median(gaps) if gaps else None


def _bucket(count: int) -> str:
    return str(count) if count < 3 else "3+"


def _rate(part: float, whole: float) -> Optional[float]:
    return round(part / whole, 4) if whole else None


def evaluate(rows: List[dict], labels: List[Label], margin: float = 0.0,
             interval: Optional[float] = None, min_coverage: float = 0.8) -> dict:
    """Compute the report as a JSON-serialisable dict.

    ``interval`` is the poll interval used to count expected rows; by default
    it is the interval the recorder wrote, else the median spacing of the rows.
    """
    if margin < 0:
        raise InputError("margin must be >= 0")
    if interval is None:
        interval = poll_interval(rows)
    if interval is None or interval <= 0:
        raise InputError("cannot tell the poll interval: pass --interval or record more rows")
    t0 = rows[0]["t"]

    pairs = []          # (truth, predicted count, predicted presence) for scored rows
    intervals = []
    sources = set()
    unknown_source_rows = 0
    for row in rows:
        if row.get("source"):
            sources.add(str(row["source"]))
        elif row["status"] == "ok":
            unknown_source_rows += 1

    expected_total = 0.0
    covered_total = 0.0  # scored rows, capped per interval so surplus cannot hide gaps
    labelled_total = 0
    for label in labels:
        lo, hi = label.start + margin, label.end
        inside = [r for r in rows if lo <= r["t"] - t0 < hi]
        scored = [r for r in inside if r["status"] == "ok"]
        expected = max(hi - lo, 0.0) / interval
        expected_total += expected
        covered_total += min(len(scored), expected)
        labelled_total += len(inside)
        for r in scored:
            pairs.append((label.count, r["count"], bool(r.get("presence", r["count"] > 0))))
        intervals.append({
            "start_s": label.start, "end_s": label.end, "count": label.count,
            "expected_rows": round(expected, 1), "rows": len(inside), "scored": len(scored),
            "coverage": round(min(len(scored) / expected, 1.0), 4) if expected else None,
        })

    low = [iv for iv in intervals if iv["coverage"] is not None and iv["coverage"] < min_coverage]
    short = [iv for iv in intervals if iv["coverage"] is None]
    simulated = sorted(s for s in sources if "sim" in s.lower())
    report: dict = {
        "rows_total": len(rows),
        "rows_labelled": labelled_total,
        "rows_not_ok": labelled_total - len(pairs),
        "rows_scored": len(pairs),
        "rows_expected": round(expected_total, 1),
        "missing_rate": round(1 - covered_total / expected_total, 4) if expected_total else None,
        "poll_interval_s": round(interval, 3),
        "label_intervals": len(labels),
        "low_coverage_intervals": len(low),
        "short_intervals": len(short),
        "min_coverage": min_coverage,
        "duration_s": round(rows[-1]["t"] - t0, 3),
        "margin_s": margin,
        "sources": sorted(sources),
        "simulated_source": bool(simulated),
        "ok_rows_without_source": unknown_source_rows,
        "intervals": intervals,
    }
    if not pairs:
        report.update(exact_accuracy=None, baseline_count=None, baseline_accuracy=None,
                      presence_accuracy=None, mae=None, mean_error=None, confusion={},
                      per_count={})
        return report

    n = len(pairs)
    errors = [p - t for t, p, _ in pairs]
    report["exact_accuracy"] = _rate(sum(e == 0 for e in errors), n)
    # Baseline: always answer the most common labelled count (ties: the smaller).
    truths = [t for t, _, _ in pairs]
    baseline = max(sorted(set(truths)), key=truths.count)
    report["baseline_count"] = baseline
    report["baseline_accuracy"] = _rate(truths.count(baseline), n)
    report["presence_accuracy"] = _rate(sum((t > 0) == present for t, _, present in pairs), n)
    report["mae"] = round(sum(abs(e) for e in errors) / n, 4)
    report["mean_error"] = round(sum(errors) / n, 4)

    confusion: dict = {}
    for truth, predicted, _ in pairs:
        row = confusion.setdefault(str(truth), {})
        key = _bucket(predicted)
        row[key] = row.get(key, 0) + 1
    report["confusion"] = {k: confusion[k] for k in sorted(confusion, key=int)}

    per_count = {}
    for truth in sorted({t for t, _, _ in pairs}):
        subset = [p for t, p, _ in pairs if t == truth]
        per_count[str(truth)] = {
            "rows": len(subset),
            "exact_accuracy": _rate(sum(p == truth for p in subset), len(subset)),
            "mae": round(sum(abs(p - truth) for p in subset) / len(subset), 4),
        }
    report["per_count"] = per_count
    return report


def _pct(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def format_report(report: dict) -> str:
    """Human-readable version of ``evaluate``'s output."""
    lines = [
        f"rows: {report['rows_total']} total, {report['rows_labelled']} labelled, "
        f"{report['rows_scored']} scored of about {report['rows_expected']} expected "
        f"(missing {_pct(report['missing_rate'])})",
        f"recording: {report['duration_s']} s, poll interval {report['poll_interval_s']} s, "
        f"{report['label_intervals']} label intervals, margin {report['margin_s']} s",
        f"sources: {', '.join(report['sources']) or 'none reported'}",
    ]
    if report.get("detector"):
        lines.insert(0, f"detector: {report['detector']}")
    if report["simulated_source"]:
        lines.append("WARNING: a simulated source is in this recording; "
                     "these numbers are not a hardware measurement.")
    if report["ok_rows_without_source"]:
        lines.append(f"WARNING: {report['ok_rows_without_source']} scored rows have no source; "
                     "their provenance is unknown.")
    for iv in report["intervals"]:
        if iv["coverage"] is None:
            lines.append(f"WARNING: interval {iv['start_s']}-{iv['end_s']} s is not longer than "
                         f"the {report['margin_s']} s margin; it is not scored")
        elif iv["coverage"] < report["min_coverage"]:
            lines.append(f"WARNING: interval {iv['start_s']}-{iv['end_s']} s has "
                         f"{_pct(iv['coverage'])} coverage ({iv['scored']} of about "
                         f"{iv['expected_rows']} rows)")
    if report["rows_scored"] == 0:
        lines.append("nothing to score: no labelled row has a count")
        return "\n".join(lines)
    lines += [
        f"exact count accuracy: {_pct(report['exact_accuracy'])} "
        f"(always answering {report['baseline_count']}: {_pct(report['baseline_accuracy'])})",
        f"presence accuracy (0 vs >0): {_pct(report['presence_accuracy'])}",
        f"mean absolute error: {report['mae']} people (mean signed error {report['mean_error']:+})",
        "",
        "confusion (rows = labelled count, columns = reported count):",
    ]
    columns = ["0", "1", "2", "3+"]
    lines.append("label  " + "  ".join(f"{c:>5}" for c in columns))
    for truth, counts in report["confusion"].items():
        lines.append(f"{truth:>5}  " + "  ".join(f"{counts.get(c, 0):>5}" for c in columns))
    lines += ["", "per labelled count:"]
    for truth, stats in report["per_count"].items():
        lines.append(f"  {truth}: {stats['rows']} rows, exact {_pct(stats['exact_accuracy'])}, "
                     f"MAE {stats['mae']}")
    lines += ["", "note: consecutive rows are correlated; the number of label intervals, "
              "not the number of rows, limits how far this generalises."]
    return "\n".join(lines)


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description="Score a recorded person count against hand labels.")
    parser.add_argument("recording", help="JSONL file from record_sensing.py")
    parser.add_argument("labels", help="CSV with start_s,end_s,count")
    parser.add_argument("--margin", type=float, default=2.0,
                        help="seconds skipped at the start of each label interval (default 2)")
    parser.add_argument("--interval", type=float, default=None,
                        help="poll interval in seconds (default: median spacing of the recording)")
    parser.add_argument("--min-coverage", type=float, default=0.8,
                        help="warn about intervals with less coverage than this (default 0.8)")
    parser.add_argument("--detector", choices=DETECTORS, default="heuristic",
                        help="heuristic: the recorded count (default); calibrated: the "
                        "empty-room field model's count, when the recording has it")
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    args = parser.parse_args(argv)
    try:
        with open(args.recording, encoding="utf-8") as fh:
            rows = parse_recording(fh)
        with open(args.labels, encoding="utf-8", newline="") as fh:
            labels = parse_labels(fh)
        report = evaluate(select_detector(rows, args.detector), labels, args.margin,
                          args.interval, args.min_coverage)
        report["detector"] = args.detector
    except (InputError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2) if args.json else format_report(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
