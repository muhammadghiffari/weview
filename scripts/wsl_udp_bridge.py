"""Forward ESP32 CSI packets from a Windows Mobile Hotspot into WSL2.

ESP32 nodes send UDP to the hotspot address (default 192.168.137.1:5005).
The sensing server runs inside WSL2 and listens on port 5006. Run this script
with Windows Python (PowerShell), not inside WSL.
"""
import argparse
import socket
import subprocess
import sys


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
    args = parser.parse_args()
    target = (args.target_ip or wsl_ip(), args.target_port)

    # Two sockets: one bound to the hotspot interface, one unbound for forwarding.
    recv_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    recv_sock.bind((args.listen_ip, args.listen_port))
    send_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    print(f"Bridge ready: {args.listen_ip}:{args.listen_port} -> {target[0]}:{target[1]}")
    count = 0
    while True:
        data, addr = recv_sock.recvfrom(4096)
        send_sock.sendto(data, target)
        count += 1
        if count % 50 == 0:
            print(f"{count} packets forwarded (last from {addr[0]})")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(0)
    except OSError as err:
        sys.exit(f"Bridge error: {err}")
