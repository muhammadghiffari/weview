# What the raw CSI stream looked like (22 December 2026)

After the [first two sessions](eval/runs/README.md), in which neither detector
reacted to me, I recorded raw packets to find out why. Short version: **no rule
I tried detects presence reliably in this setup**, and the packet stream itself
has problems that a better rule cannot fix.

Setup: one ESP32-S3 node, one room, one person, Windows hotspot on channel 11.
Three recordings with `wsl_udp_bridge.py --record`: 13 minutes empty for
calibration, session A for trying things out, session B as test data. The raw
files are not in the repository (about 20 MB, and they are CSI from my home),
so the numbers below can be repeated on new recordings but not from a clone.
The labels are in `eval/runs/2026-12-22-raw-session*.labels.csv`. They follow the
planned schedule; I confirmed afterwards that I had kept to it, but did not log
the exact times.

## Why the two detectors were stuck

- **Heuristic, always "present".** The motion score in `main.rs`
  (`extract_features_from_frame`) includes two terms that describe the shape
  of a single spectrum, not motion, and `smooth_and_classify_node` subtracts
  only 70% of the adaptive baseline. The remainder can stay above the fixed
  0.04 and 0.12 thresholds in an empty room. The empty-room calibration does
  not feed this path. This comes from reading the code and fits the recorded
  confidence values; I did not instrument the server to confirm it.
- **Calibrated model, always "empty".** `field_bridge.rs` averages the last 50
  frames before comparing them with the empty-room bound, which removes
  frame-to-frame variation, and the bound is the 95th percentile of the empty
  windows times 1.5.

## The change I tried

Score the RMS frame-to-frame fluctuation of the residual instead of the
residual of the window mean ("fluct" below; "energy" is the existing rule).
Presence accuracy per 0.5 s step, 5 s skipped around each change:

| Session | Steps | energy | fluct | either | Always the most common label |
| --- | --- | --- | --- | --- | --- |
| A (sit, out, walk, out, sit) | 1100 | 40.6% | 48.7% | 47.7% | 60.0% |
| B (out, walk) | 540 | 67.0% | 67.4% | 69.6% | 59.3% |

In session A every rule is worse than a constant answer. In session B "either"
is ten points better, but it raises a false alarm in 142 of 320 empty steps,
and B is less than five minutes with one change of state: the board stopped
sending at 11:22:04, before the sitting segment.

**These are not the numbers of the test I fixed in advance.** That version took
its fluctuation bound from only the last 500 calibration frames and scored
66.1% on session B against 67.4% for the existing rule. I computed the bound
from the whole calibration afterwards, when B had already been opened, so B no
longer counts as unseen data for the table above. The change is not in the
server; it only exists in the offline replay tool.

## Problems in the stream

`csi_stream_tools.py inspect` on the calibration recording (13,757 packets):

- **Two groups of signal strength.** 9,288 packets (68%) are at -72 dBm or
  weaker and 4,469 (32%) at -37 dBm or stronger, with nothing in between.
  Within one 50-frame window the RSSI varies by more than 20 dB. The likely
  reason is that the node captures frames from at least two transmitters and
  the server treats them as one link. The packet header carries no sender
  address, so the recording cannot prove it.
- **Two frame widths.** 517 packets (4%) have 64 subcarriers, the rest 128.
  The server resamples both to the same 56 tones.

Keeping only the strong 128-wide packets did not help: 41 to 58% on A and 41 to
45% on B, still below the constant answer. So the mixture is a real problem but
not the only one. Where the board and the laptop stand is another candidate: if
the strong group is the laptop next to the board, that path hardly crosses the
room. I have not tested that.

## What to try next

1. Set the firmware's source filter (`provision.py --filter-mac`, ADR-060) to
   the hotspot, so the node reports one link.
2. Put the board and the laptop on opposite sides of the room, with the person
   moving between them.
3. Record calibration, development and test sessions again, fix the rule before
   opening the test session, and check that the board is still sending.

## Commands

```bash
# Windows: python scripts\wsl_udp_bridge.py --record session.jsonl
python3 scripts/csi_stream_tools.py inspect session.jsonl
cargo run --release --manifest-path v2/Cargo.toml -p wifi-densepose-signal \
  --example weview_replay_field_model -- calibration.jsonl session.jsonl > replay.csv
python3 scripts/csi_stream_tools.py score replay.csv session.jsonl labels.csv --rule either
```

Add `--width 128 --rssi -45:-10` to the replay to keep one group of packets.
