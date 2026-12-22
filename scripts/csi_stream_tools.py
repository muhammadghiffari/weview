#!/usr/bin/env python3
"""Inspect raw CSI recordings and score field-model replays.

Works on recordings made with ``scripts/wsl_udp_bridge.py --record`` (one
JSON object per line: ``{"t": unix_seconds, "hex": "<udp payload>"}``).

  inspect  RECORDING
      Frame count and rate, sequence gaps, frame widths (I/Q pairs per
      frame) and a 5 dB histogram of the header RSSI. Two widths or two
      RSSI clusters mean the stream mixes frame types or transmitters.

  score    REPLAY.csv RECORDING LABELS.csv [--rule energy|fluct|either]
      Presence accuracy of a ``weview_replay_field_model`` CSV against a
      labels file (times relative to the recording's first packet, as in
      ``scripts/eval_person_count.py``), next to always answering the most
      common label. ``--margin`` seconds are skipped after each label start
      and before each label end.

Standard library only. Prints no addresses or network names.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import sys
from typing import Iterable, List, Optional

from eval_person_count import InputError, Label, parse_labels

CSI_MAGIC = 0xC5110001
RULES = ("energy", "fluct", "either")


def parse_packet(payload: bytes) -> Optional[dict]:
    """Header fields of one ADR-018 CSI packet, or None for anything else."""
    if len(payload) < 20 or int.from_bytes(payload[0:4], "little") != CSI_MAGIC:
        return None
    pairs = payload[5] * int.from_bytes(payload[6:8], "little")
    if pairs == 0 or len(payload) < 20 + 2 * pairs:
        return None
    raw = payload[16] - 256 if payload[16] > 127 else payload[16]
    return {
        "node": payload[4],
        "width": pairs,
        "sequence": int.from_bytes(payload[12:16], "little"),
        # The sensing server treats a positive RSSI byte as a missing sign.
        "rssi": -raw if raw > 0 else raw,
    }


def read_recording(lines: Iterable[str]) -> List[dict]:
    """Parsed CSI packets with their time; other packets are skipped."""
    packets = []
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            t = float(row["t"])
            payload = bytes.fromhex(row["hex"])
        except (ValueError, KeyError, TypeError):
            raise InputError(f"recording line {number}: expected {{\"t\": ..., \"hex\": ...}}") from None
        packet = parse_packet(payload)
        if packet is not None:
            packet["t"] = t
            packets.append(packet)
    return packets


def inspect(packets: List[dict]) -> dict:
    if not packets:
        raise InputError("recording has no CSI packets")
    duration = packets[-1]["t"] - packets[0]["t"]
    gaps = 0
    last = {}
    for packet in packets:
        previous = last.get(packet["node"])
        if previous is not None and packet["sequence"] != (previous + 1) & 0xFFFFFFFF:
            gaps += 1
        last[packet["node"]] = packet["sequence"]
    return {
        "packets": len(packets),
        "duration_s": round(duration, 1),
        "rate_hz": round(len(packets) / duration, 1) if duration > 0 else None,
        "nodes": sorted({p["node"] for p in packets}),
        "sequence_gaps": gaps,
        "widths": dict(sorted(collections.Counter(p["width"] for p in packets).items())),
        "rssi_5db": dict(sorted(collections.Counter(p["rssi"] // 5 * 5 for p in packets).items())),
    }


def label_at(labels: List[Label], t: float, margin: float) -> Optional[int]:
    for label in labels:
        if label.start + margin <= t < label.end - margin:
            return label.count
    return None


def score(replay: Iterable[dict], t0: float, labels: List[Label], rule: str,
          margin: float = 5.0) -> dict:
    if rule not in RULES:
        raise InputError(f"rule must be one of {', '.join(RULES)}")
    confusion = collections.Counter()
    for row in replay:
        try:
            t = float(row["t"]) - t0
            energy, energy_bound = float(row["energy"]), float(row["energy_bound"])
            fluct, fluct_bound = float(row["fluct"]), float(row["fluct_bound"])
        except (KeyError, TypeError, ValueError):
            raise InputError("replay CSV needs t,energy,energy_bound,fluct,fluct_bound") from None
        count = label_at(labels, t, margin)
        if count is None:
            continue
        by_rule = {"energy": energy > energy_bound, "fluct": fluct > fluct_bound}
        by_rule["either"] = by_rule["energy"] or by_rule["fluct"]
        confusion[(count > 0, by_rule[rule])] += 1
    scored = sum(confusion.values())
    if scored == 0:
        raise InputError("no replay row falls inside a label interval")
    occupied = confusion[(True, True)] + confusion[(True, False)]
    return {
        "rule": rule,
        "scored": scored,
        "accuracy": round((confusion[(True, True)] + confusion[(False, False)]) / scored, 4),
        "baseline": round(max(occupied, scored - occupied) / scored, 4),
        "occupied_detected": confusion[(True, True)],
        "occupied_missed": confusion[(True, False)],
        "empty_correct": confusion[(False, False)],
        "empty_false_alarm": confusion[(False, True)],
    }


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p_inspect = sub.add_parser("inspect", help="describe a bridge recording")
    p_inspect.add_argument("recording")
    p_score = sub.add_parser("score", help="score a replay CSV against labels")
    p_score.add_argument("replay")
    p_score.add_argument("recording", help="the session recording, for its first packet time")
    p_score.add_argument("labels")
    p_score.add_argument("--rule", choices=RULES, default="either")
    p_score.add_argument("--margin", type=float, default=5.0)
    args = parser.parse_args(argv)
    try:
        with open(args.recording, encoding="utf-8") as handle:
            packets = read_recording(handle)
        if args.command == "inspect":
            report = inspect(packets)
        else:
            if not packets:
                raise InputError("recording has no CSI packets")
            with open(args.labels, encoding="utf-8") as handle:
                labels = parse_labels(handle)
            with open(args.replay, encoding="utf-8", newline="") as handle:
                report = score(csv.DictReader(handle), packets[0]["t"], labels, args.rule, args.margin)
    except (OSError, InputError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
