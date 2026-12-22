# Recorded sessions

Raw recordings from `scripts/record_sensing.py` and the labels written for
them, so the numbers in the main README can be reproduced. Each JSONL row is
one poll of `GET /api/v1/sensing/latest` (time, status, source, frame age,
heuristic presence/count and, in session 2, the calibrated field model's
presence/count). No CSI amplitudes, network names or addresses are stored.

Setup for both sessions, 22 December 2026: one ESP32-S3 (N16R8) node behind a
Windows Mobile Hotspot (2.4 GHz, channel 11), the sensing server from this
repository (upstream base `ac57340`, debug build) on WSL2, an 11-minute
empty-room calibration just before session 1, and the board not moved after
it. I was the only person in the room. The planned segments were not
followed exactly; the labels follow what actually happened, as I reported it
during the session, and each labels file says how it differs from the plan.

```bash
python3 scripts/eval_person_count.py docs/fork/eval/runs/2026-12-22-session1.jsonl \
  docs/fork/eval/runs/2026-12-22-session1.labels.csv
python3 scripts/eval_person_count.py docs/fork/eval/runs/2026-12-22-session2.jsonl \
  docs/fork/eval/runs/2026-12-22-session2.labels.csv --detector calibrated
```

Session 1 was recorded before the recorder stored the calibrated model's
output, so it can only be scored with `--detector heuristic`.

The two `raw-session*.labels.csv` files belong to raw packet recordings that
are not in the repository; see [the CSI stream findings](../../csi-stream-findings.md).
