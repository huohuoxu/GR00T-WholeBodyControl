#!/usr/bin/env python3
"""XRoboToolkit PC Service Wi-Fi UDP Auto-Discovery Beacon for 'wlo*' interfaces.

Root cause fixed:
  /opt/apps/roboticsservice/libDeviceConnectionManager.so (DevConnSDK::Utils::getLocalIPv4AddressList)
  filters out loopback interfaces via `iface.humanReadableName().indexOf("lo") != -1`, which accidentally
  skips Linux wireless interfaces named `wlo1` (because "wlo1" contains "lo"). As a result,
  RoboticsServiceProcess never broadcasts its UDP :29888 discovery packet on Wi-Fi `wlo1`, preventing
  PICO XRoboToolkit from automatically popping up the IP connection confirmation dialog.

This lightweight daemon broadcasts the exact official XRoboToolkit discovery frame:
  [0xCF, 0x7E] + uint32_le(len(ip)) + ascii(ip) + int64_le(epoch_sec) + [0xA5]
to `<wifi_broadcast>:29888` whenever RoboticsServiceProcess (:63901) is listening locally.
"""

from __future__ import annotations

import argparse
import configparser
import fcntl
import os
import signal
import socket
import struct
import time
from pathlib import Path
from typing import Optional, Tuple

SIOCGIFADDR = 0x8915
SIOCGIFBRDADDR = 0x8919
DEFAULT_UDP_PORT = 29888
DEFAULT_TCP_PORT = 63901


def _read_xrt_ports(ini_path: str = "/opt/apps/roboticsservice/setting.ini") -> Tuple[int, int]:
    udp_port = DEFAULT_UDP_PORT
    tcp_port = DEFAULT_TCP_PORT
    p = Path(ini_path)
    if p.is_file():
        cfg = configparser.ConfigParser()
        try:
            cfg.read(p, encoding="utf-8")
            if cfg.has_option("TCP", "BroadCastSendPort"):
                udp_port = int(cfg.get("TCP", "BroadCastSendPort"))
            if cfg.has_option("TCP", "TcpBindPort"):
                tcp_port = int(cfg.get("TCP", "TcpBindPort"))
        except Exception:
            pass
    return udp_port, tcp_port


def _is_tcp_port_listening(port: int) -> bool:
    hex_port = f"{port:04X}"
    for proc_file in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            with open(proc_file, "r", encoding="utf-8") as f:
                next(f, None)
                for line in f:
                    parts = line.split()
                    if len(parts) >= 4 and parts[3] == "0A":  # TCP_LISTEN
                        local_addr = parts[1]
                        if local_addr.endswith(f":{hex_port}"):
                            return True
        except OSError:
            continue
    return False


def _get_iface_ipv4_and_brd(iface: str) -> Optional[Tuple[str, str]]:
    ifreq_name = iface.encode("utf-8")[:15]
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        ip_res = fcntl.ioctl(sock.fileno(), SIOCGIFADDR, struct.pack("256s", ifreq_name))
        ip_str = socket.inet_ntoa(ip_res[20:24])
        try:
            brd_res = fcntl.ioctl(sock.fileno(), SIOCGIFBRDADDR, struct.pack("256s", ifreq_name))
            brd_str = socket.inet_ntoa(brd_res[20:24])
        except OSError:
            brd_str = ".".join(ip_str.split(".")[:3] + ["255"])
        if brd_str in ("0.0.0.0", ip_str):
            brd_str = ".".join(ip_str.split(".")[:3] + ["255"])
        return ip_str, brd_str
    except OSError:
        return None
    finally:
        sock.close()


def build_discovery_packet(ip_str: str, now_epoch: Optional[int] = None) -> bytes:
    ip_bytes = ip_str.encode("ascii")
    ts = int(time.time()) if now_epoch is None else int(now_epoch)
    return struct.pack("<BBi", 0xCF, 0x7E, len(ip_bytes)) + ip_bytes + struct.pack("<qB", ts, 0xA5)


def main() -> None:
    ap = argparse.ArgumentParser(description="XRoboToolkit Wi-Fi UDP Auto-Discovery Beacon")
    ap.add_argument(
        "--iface",
        default=os.environ.get("G1_WIFI_IFACE", "wlo1"),
        help="Wi-Fi network interface name (default: $G1_WIFI_IFACE or wlo1)",
    )
    ap.add_argument("--interval", type=float, default=2.5, help="Broadcast interval in seconds (default: 2.5)")
    ap.add_argument("--once", action="store_true", help="Send a single broadcast packet and exit")
    args = ap.parse_args()

    udp_port, tcp_port = _read_xrt_ports()
    running = True

    def _stop(_sig: int, _frm: object) -> None:
        nonlocal running
        running = False

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)

    last_logged: Optional[Tuple[str, str]] = None
    interval = max(0.5, float(args.interval))

    while running:
        if _is_tcp_port_listening(tcp_port):
            info = _get_iface_ipv4_and_brd(args.iface)
            if info is not None:
                wifi_ip, brd_ip = info
                pkt = build_discovery_packet(wifi_ip)
                s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                try:
                    s.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
                    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                    s.bind((wifi_ip, 0))
                    s.sendto(pkt, (brd_ip, udp_port))
                    if last_logged != (wifi_ip, brd_ip):
                        last_logged = (wifi_ip, brd_ip)
                        print(
                            f"[XRT-Beacon] Broadcasting PC Service {wifi_ip}:{tcp_port} -> "
                            f"{brd_ip}:{udp_port} on {args.iface}",
                            flush=True,
                        )
                except OSError:
                    pass
                finally:
                    s.close()
        if args.once:
            break
        time.sleep(interval)


if __name__ == "__main__":
    main()
