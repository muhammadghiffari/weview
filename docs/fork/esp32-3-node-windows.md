# Running a 3-node ESP32-S3 mesh from Windows + WSL2

> **Status.** I built and ran this 3-node setup in May 2026 on an older RuView
> base. It has **not** been re-tested on the current base (upstream
> `ac57340`, December 2026), because the boards have since been split up and
> only one node is available now. The steps below were updated for the current
> base (loopback-only UDP, new calibration API) but are unverified on hardware.
> For the one board available now, see the
> [single-node guide](single-node-measurement.md), which also covers recording
> and scoring a labelled session.

Campus and venue WiFi often isolates clients, and WSL2 does not receive UDP sent
to the Windows hotspot address. This setup works around both.

```
ESP32 x3 --UDP:5005--> Windows Mobile Hotspot --wsl_udp_bridge.py--> WSL2 :5006 (sensing server)
```

Hardware used: 3 x ESP32-S3 (N16R8), placed in a triangle about 1 m high, 2-5 m apart.

## 1. Start the hotspot

Connect the laptop to the internet, then turn on Windows Mobile Hotspot. Its
address is usually `192.168.137.1` (check with `ipconfig`).

## 2. Provision the nodes (once)

In PowerShell, from `firmware/esp32-csi-node`:

```powershell
.\reprovision-all.ps1 -Ssid MyHotspot
```

Keep the default `-EdgeTier 0` so the nodes stream raw CSI for calibration.

## 3. Start the sensing server (WSL)

RuView now listens for UDP on loopback only, so the bridge's packets must be
allowed explicitly. In WSL's default NAT mode they arrive from the default
gateway:

```bash
git submodule update --init          # once, after cloning
cd v2
cargo run -p wifi-densepose-sensing-server --no-default-features -- \
  --source esp32 --udp-port 5006 --udp-bind 0.0.0.0 \
  --udp-allow "$(ip route show default | awk '{print $3}')"
```

If the log says `Dropped UDP frame from disallowed source X`, pass `--udp-allow X`.

## 4. Start the bridge (PowerShell)

```powershell
python scripts\wsl_udp_bridge.py
```

Power the nodes. The bridge prints a line every 50 forwarded packets.

## 5. Calibrate with the room empty

Wait until the nodes have streamed for at least 10 seconds. Calibration needs the
room empty for at least 10 minutes. In PowerShell:

```powershell
$api = "http://localhost:8080/api/v1/calibration"
$sha = [System.Security.Cryptography.SHA256]::Create()
$digest = -join ($sha.ComputeHash([Text.Encoding]::UTF8.GetBytes("my-room")) | ForEach-Object { $_.ToString("x2") })
$cal = Invoke-RestMethod -Method Post "$api/start" -ContentType application/json `
  -Body (@{ binding_digest = $digest; source_node_ids = @(1,2,3) } | ConvertTo-Json)
$cal            # success should be True

# ...at least 10 minutes later, check progress with: Invoke-RestMethod "$api/status"
$stop = @{ boot_epoch = $cal.boot_epoch; session_id = $cal.session_id
           binding_digest = $cal.binding_digest; source_node_ids = @($cal.source_node_ids) } | ConvertTo-Json
Invoke-RestMethod -Method Post "$api/stop" -ContentType application/json -Body $stop
```

Keep the PowerShell window open: `stop` needs the values returned by `start`.

## 6. Open the UI

`http://localhost:8080/ui/index.html`

If port 5005 is reported as in use (error 10048), another bridge process is
still running; end it and start again.
