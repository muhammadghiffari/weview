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
            raise InputError(f"labels row {number}: start_s/end_s must be numbers and count an integer") from None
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
        if not isinstance(row, dict) or not isinstance(row.get("t"), (int, float)) or "status" not in row:
            raise InputError(f"recording line {number}: needs a numeric 't' and a 'status'")
        if row["status"] == "ok" and not (isinstance(row.get("count"), int) and row["count"] >= 0):
            raise InputError(f"recording line {number}: an 'ok' row needs a non-negative integer 'count'")
        rows.append(row)
    if not rows:
        raise InputError("recording is empty")
    rows.sort(key=lambda r: r["t"])
    return rows


def label_for(offset: float, labels: List[Label], margin: float) -> Optional[Label]:
    """Return the label covering ``offset`` (after the margin), else None."""
    for label in labels:
        if label.start + margin <= offset < label.end:
            return label
    return None


def _bucket(count: int) -> str:
    return str(count) if count < 3 else "3+"


def evaluate(rows: List[dict], labels: List[Label], margin: float = 0.0) -> dict:
    """Compute the report as a JSON-serialisable dict."""
    if margin < 0:
        raise InputError("margin must be >= 0")
    t0 = rows[0]["t"]
    pairs = []          # (truth, predicted) for scored rows
    missing = 0         # labelled rows without a usable count
    labelled = 0
    sources = set()
    for row in rows:
        if row.get("source"):
            sources.add(str(row["source"]))
        label = label_for(row["t"] - t0, labels, margin)
        if label is None:
            continue
        labelled += 1
        if row["status"] != "ok":
            missing += 1
            continue
        pairs.append((label.count, row["count"]))

    simulated = sorted(s for s in sources if "sim" in s.lower())
    report: dict = {
        "rows_total": len(rows),
        "rows_labelled": labelled,
        "rows_missing": missing,
        "rows_scored": len(pairs),
        "missing_rate": round(missing / labelled, 4) if labelled else None,
        "label_intervals": len(labels),
        "duration_s": round(rows[-1]["t"] - t0, 3),
        "margin_s": margin,
        "sources": sorted(sources),
        "simulated_source": bool(simulated),
    }
    if not pairs:
        report.update(exact_accuracy=None, presence_accuracy=None, mae=None,
                      mean_error=None, confusion={}, per_count={})
        return report

    n = len(pairs)
    errors = [p - t for t, p in pairs]
    report["exact_accuracy"] = round(sum(e == 0 for e in errors) / n, 4)
    report["presence_accuracy"] = round(sum((t > 0) == (p > 0) for t, p in pairs) / n, 4)
    report["mae"] = round(sum(abs(e) for e in errors) / n, 4)
    report["mean_error"] = round(sum(errors) / n, 4)

    confusion: dict = {}
    for truth, predicted in pairs:
        row = confusion.setdefault(str(truth), {})
        key = _bucket(predicted)
        row[key] = row.get(key, 0) + 1
    report["confusion"] = {k: confusion[k] for k in sorted(confusion, key=int)}

    per_count = {}
    for truth in sorted({t for t, _ in pairs}):
        subset = [p for t, p in pairs if t == truth]
        per_count[str(truth)] = {
            "rows": len(subset),
            "exact_accuracy": round(sum(p == truth for p in subset) / len(subset), 4),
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
        f"{report['rows_scored']} scored, {report['rows_missing']} without data "
        f"({_pct(report['missing_rate'])})",
        f"recording: {report['duration_s']} s, {report['label_intervals']} label intervals, "
        f"margin {report['margin_s']} s",
        f"sources: {', '.join(report['sources']) or 'none reported'}",
    ]
    if report["simulated_source"]:
        lines.append("WARNING: a simulated source is in this recording; "
                     "these numbers are not a hardware measurement.")
    if report["rows_scored"] == 0:
        lines.append("nothing to score: no labelled row has a count")
        return "\n".join(lines)
    lines += [
        f"exact count accuracy: {_pct(report['exact_accuracy'])}",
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
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    args = parser.parse_args(argv)
    try:
        with open(args.recording, encoding="utf-8") as fh:
            rows = parse_recording(fh)
        with open(args.labels, encoding="utf-8", newline="") as fh:
            labels = parse_labels(fh)
        report = evaluate(rows, labels, args.margin)
    except (InputError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2) if args.json else format_report(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
