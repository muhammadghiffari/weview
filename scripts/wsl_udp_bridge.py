"""Forward ESP32 CSI packets from a Windows Mobile Hotspot into WSL2.

ESP32 nodes send UDP to the hotspot address (default 192.168.137.1:5005).
The sensing server runs inside WSL2 and listens on port 5006. Run this script
with Windows Python (PowerShell), not inside WSL.
"""
import argparse
import json
import socket
import subprocess
import sys
import time


def wsl_ip() -> str:
    """Return the first IPv4 address of the default WSL distro."""
    try:
        out = subprocess.run(["wsl", "-e", "hostname", "-I"], capture_output=True, text=True)
        return out.stdout.strip().split()[0]
    except (OSError, IndexError):
        return "127.0.0.1"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--listen-ip", default="192.168.137.1")
    parser.add_argument("--listen-port", type=int, default=5005)
    parser.add_argument("--target-ip", default=None, help="defaults to the WSL address")
    parser.add_argument("--target-port", type=int, default=5006)
    parser.add_argument("--record", metavar="PATH", default=None,
                        help="also write every packet as JSONL {t, hex} to a new file")
    args = parser.parse_args()
    target = (args.target_ip or wsl_ip(), args.target_port)

    # Two sockets: one bound to the hotspot interface, one unbound for forwarding.
    recv_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    recv_sock.bind((args.listen_ip, args.listen_port))
    # Wake up regularly: on Windows a blocked recvfrom ignores Ctrl-C.
    recv_sock.settimeout(1.0)
    send_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    # "x": never append to or overwrite an earlier recording.
    record = open(args.record, "x", encoding="utf-8") if args.record else None

    print(f"Bridge ready: {args.listen_ip}:{args.listen_port} -> {target[0]}:{target[1]}"
          + (f", recording to {args.record}" if record else ""))
    count = 0
    try:
        while True:
            try:
                data, addr = recv_sock.recvfrom(4096)
            except socket.timeout:
                continue
            send_sock.sendto(data, target)
            if record:
                record.write(json.dumps({"t": round(time.time(), 4), "hex": data.hex()}) + "\n")
            count += 1
            if count % 50 == 0:
                if record:
                    record.flush()
                print(f"{count} packets forwarded (last from {addr[0]})")
    finally:
        if record:
            record.close()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(0)
    except OSError as err:
        sys.exit(f"Bridge error: {err}")
