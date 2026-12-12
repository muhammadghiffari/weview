# Security

This repository is a personal fork of [ruvnet/RuView](https://github.com/ruvnet/ruview). Problems in
upstream code should be reported to upstream as well.

## Reporting

Open a private advisory under **Security → Report a vulnerability** on this repository, or open an
issue without sensitive details and ask for a private channel.

## Things to know before running it

- The sensing server listens for ESP32 packets on loopback only. To accept packets from boards on
  your LAN, pass `--udp-bind 0.0.0.0` together with `--udp-allow <ip or cidr>`.
- `/api/v1/camera-hint` (added in this fork) is open unless `RUVIEW_API_TOKEN` is set. Set it before
  exposing the server beyond your own machine.
- Never commit WiFi names or passwords. `firmware/esp32-csi-node/reprovision-all.ps1` asks for the
  password at run time for this reason. Turn on GitHub secret scanning with push protection in the
  repository settings.
