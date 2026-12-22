# Measuring the person count with one ESP32-S3 node

> **Status.** Written in December 2026 for the current base (upstream
> `ac57340`) and used on 22 December 2026 for two short sessions with one
> board; see the README's "Measured results" and [`eval/runs`](eval/runs/).
> What that run needed beyond the steps below: the hotspot set to 2.4 GHz,
> provisioning without a fixed channel (`provision.py ... --reset` without
> `--channel`, so the node follows the hotspot), and a Windows Firewall rule
> allowing inbound UDP 5005 from `192.168.137.0/24` for the Python that runs
> the bridge.

This guide sets up the one board I still have and records a short, labelled
session so the room-level person count can be scored. It is the same
Windows + WSL2 path as the [3-node guide](esp32-3-node-windows.md), cut down
to one node.

```
ESP32-S3 --UDP:5005--> Windows Mobile Hotspot --wsl_udp_bridge.py--> WSL2 :5006 (sensing server)
                                                                       |
                         record_sensing.py <-- GET /api/v1/sensing/latest
```

## What one node can tell you

Set expectations before recording. The server's own comment on
`estimated_persons` describes it as a CSI feature heuristic, "1-3 for single
ESP32" (`main.rs`, `SensingUpdate`). With one link there is no spatial
diversity, so the realistic question for a first session is **presence**
(0 vs at least 1) and whether a second person changes the count at all. Score
both; do not read a good presence accuracy as a good count accuracy.

## 1. Hotspot and provisioning

Turn on Windows Mobile Hotspot (usually `192.168.137.1`, check with
`ipconfig`). Then, in PowerShell from `firmware/esp32-csi-node`, provision the
single board; the script asks for the password and stores it nowhere:

```powershell
.\reprovision-all.ps1 -Ssid MyHotspot -Ports COM5
```

Use the COM port the board shows up on. With one port the script sets node id
1 and a one-slot TDM schedule.

## 2. Sensing server (WSL)

```bash
cd v2
cargo run -p wifi-densepose-sensing-server --no-default-features -- \
  --source esp32 --udp-port 5006 --udp-bind 0.0.0.0 \
  --udp-allow "$(ip route show default | awk '{print $3}')"
```

If the log says `Dropped UDP frame from disallowed source X`, pass
`--udp-allow X` instead.

## 3. Bridge (PowerShell)

```powershell
python scripts\wsl_udp_bridge.py
```

Power the board. The bridge prints a line every 50 forwarded packets.

## 4. Check the data is real

```bash
curl -s http://localhost:8080/api/v1/sensing/latest | python3 -m json.tool | head -20
```

`source` must be `esp32` (not `simulated`) and `age_ms` should stay well under
2000. If it says `"status": "stale"`, packets are not arriving; fix that
before going on.

## 5. Calibrate with the room empty

Same as step 5 of the 3-node guide, with `source_node_ids = @(1)`. Calibration
needs the room empty for at least 10 minutes.

## 6. Record a labelled session

Plan the session on paper first, then start the recorder and a stopwatch at
the same moment. Leave about 10 s between segments for walking in and out;
those gaps are not scored.

| Segment | Duration | People | Notes |
| --- | --- | --- | --- |
| 1 | 2 min | 0 | room empty, door closed |
| 2 | 2 min | 1 | sitting still at the desk |
| 3 | 2 min | 1 | walking slowly around the room |
| 4 | 2 min | 0 | room empty again |
| 5 | 2 min | 2 | only if a second person is available |

```bash
python3 scripts/record_sensing.py --out runs/2026-12-23-room-a.jsonl --duration 720
```

The output file must be new. If the server uses `RUVIEW_API_TOKEN`, export it
in this shell first; it is read from the environment and never written to the
file. `runs/` is not ignored by git, so keep raw recordings out of commits
unless you mean to publish them.

Write the labels while the session is fresh, starting from
[`eval/labels-template.csv`](eval/labels-template.csv). Times are seconds from
the recorder's first row:

```csv
start_s,end_s,count,note
0,120,0,empty
130,250,1,sitting at the desk
260,380,1,walking
390,510,0,empty
```

## 7. Score it

```bash
python3 scripts/eval_person_count.py runs/2026-12-23-room-a.jsonl runs/2026-12-23-room-a.labels.csv
```

Add `--detector calibrated` to score the calibrated field model instead of the
heuristic count; record both and score both. The first sessions with this
guide are in [`eval/runs`](eval/runs/).

The report gives exact count accuracy, presence accuracy, mean absolute error,
a confusion matrix and the share of labelled time without data, and warns
about low-coverage intervals and simulated sources. Before quoting any number,
check:

- `sources` is `esp32` only and there is no simulated-source warning;
- missing data is low and no interval has a coverage warning;
- the per-count rows: a high overall accuracy can hide a count that is never
  right.

When writing it up, give the date, base commit, room size, board position,
number of label intervals (not just rows), and that it is one node, one room
and one session. Keep the recording and labels so the numbers can be
reproduced.
