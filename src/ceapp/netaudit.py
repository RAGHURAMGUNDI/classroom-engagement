"""Operating-system view of this program's network connections (review issue 3).

The Python guard in privacy.py only sees Python sockets. Video decoding (FFmpeg
inside OpenCV), ONNX Runtime and other native code open sockets without going
through Python. This module asks the OPERATING SYSTEM (via psutil) for every
socket this process holds, whoever opened it, and classifies each one:

- "loopback":        127.0.0.0/8 or ::1 (the dashboard on 127.0.0.1, local IPC)
- "approved_camera": remote address is one of privacy.approved_camera_hosts AND is a
                     private LAN address (10/8, 172.16/12, 192.168/16, fc00::/7, link-local)
- "violation":       anything else (e.g. an internet address)

It is a DETECTOR, not a blocker. Blocking is done by the operating system
(see docs/offline_deployment.md: network namespace, firewall rules for a
dedicated user, or a machine with no internet route). The pipeline calls
audit() every minute and stops the session on a violation.
"""

from __future__ import annotations

import ipaddress
import os
import socket
from typing import Dict, Iterable, List, Optional, Set
from urllib.parse import urlparse


class UnapprovedCameraError(ValueError):
    pass


def is_private_lan(ip: str) -> bool:
    try:
        a = ipaddress.ip_address(ip.split("%")[0])
    except ValueError:
        return False
    if a.is_loopback:
        return False
    return a.is_private or a.is_link_local


def resolve_hosts(hosts: Iterable[str]) -> Set[str]:
    """IP addresses for the approved camera hosts (IP literals are used as they are)."""
    out: Set[str] = set()
    for h in hosts or []:
        try:
            ipaddress.ip_address(h)
            out.add(h)
            continue
        except ValueError:
            pass
        try:  # a LAN hostname; resolution itself may use the local resolver only
            for info in socket.getaddrinfo(h, None):
                out.add(info[4][0])
        except OSError:
            pass
    return out


def check_camera_inputs(inputs: Iterable, approved: Iterable[str]) -> List[str]:
    """Every network camera URL must point at an approved host on the local network.

    Returns the camera hosts. Raises UnapprovedCameraError otherwise, so a typo
    or an internet stream URL can never be opened by mistake.
    """
    approved = set(approved or [])
    hosts = []
    for src in inputs:
        if not isinstance(src, str) or "://" not in src:
            continue  # a file path or a device number: no network
        host = urlparse(src).hostname
        if host not in approved:
            raise UnapprovedCameraError(
                f"Camera host '{host}' is not in privacy.approved_camera_hosts. Add it there only if it is "
                "a camera on the classroom's local network.")
        ips = resolve_hosts([host])
        if not ips or not all(is_private_lan(ip) for ip in ips):
            raise UnapprovedCameraError(f"Camera host '{host}' is not a private local-network address ({ips}).")
        hosts.append(host)
    return hosts


def connections(pid: int = None) -> List[Dict]:
    """All inet sockets of the process as seen by the OS (needs psutil)."""
    import psutil
    proc = psutil.Process(pid or os.getpid())
    try:
        conns = proc.net_connections(kind="inet")
    except AttributeError:  # psutil < 6
        conns = proc.connections(kind="inet")
    out = []
    for c in conns:
        out.append({"laddr": c.laddr.ip if c.laddr else None, "raddr": c.raddr.ip if c.raddr else None,
                    "rport": c.raddr.port if c.raddr else None, "status": c.status})
    return out


def classify(conns: List[Dict], approved_ips: Set[str]) -> Dict[str, List[Dict]]:
    res = {"loopback": [], "approved_camera": [], "listening": [], "violation": []}
    for c in conns:
        r = c["raddr"]
        if not r:
            # a listening/unconnected socket: fine only if bound to loopback
            local = c["laddr"] or ""
            try:
                ok = ipaddress.ip_address(local.split("%")[0]).is_loopback
            except ValueError:
                ok = False
            res["listening" if ok else "violation"].append(c)
            continue
        ip = r.split("%")[0]
        try:
            if ipaddress.ip_address(ip).is_loopback:
                res["loopback"].append(c)
                continue
        except ValueError:
            pass
        if ip in approved_ips and is_private_lan(ip):
            res["approved_camera"].append(c)
        else:
            res["violation"].append(c)
    return res


def audit(approved_ips: Set[str], pid: int = None) -> Dict[str, List[Dict]]:
    return classify(connections(pid), approved_ips)


class OfflineCheckFailed(RuntimeError):
    pass


def preflight(require_offline: bool, audit_enabled: bool, probes=(("1.1.1.1", 443), ("8.8.8.8", 53)),
              timeout: float = 2.0) -> Dict[str, object]:
    """Checks before a session starts (review R1-05).

    - audit_enabled but psutil missing -> fail closed (OfflineCheckFailed), never skip silently;
    - require_offline -> try to reach public addresses with the ORIGINAL socket functions (the
      Python guard is bypassed on purpose); if any connects, the machine is online: refuse.
    """
    out: Dict[str, object] = {"psutil": True, "internet_reachable": None}
    if audit_enabled:
        try:
            import psutil  # noqa: F401
        except ImportError:
            raise OfflineCheckFailed("privacy.audit_connections is on but psutil is not installed; "
                                     "install it (pip install -r requirements.txt) or the session will not start.")
    if require_offline:
        from . import privacy
        reach = False
        for host, port in probes:
            try:
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                s.settimeout(timeout)
                privacy._ORIGINAL_CONNECT(s, (host, port))
                reach = True
            except OSError:
                pass
            finally:
                s.close()
        out["internet_reachable"] = reach
        if reach:
            raise OfflineCheckFailed("privacy.require_offline is on, but this machine can reach the internet. "
                                     "Start the session inside the offline setup (docs/offline_deployment.md).")
    return out


class Monitor:
    """Background thread asking the OS for this process's sockets every `interval` seconds.

    Finer than the old once-a-minute check, but still a DETECTOR: a connection that opens and
    closes between two looks is not seen. Blocking is the operating system's job."""

    def __init__(self, approved_ips: Set[str], interval: float = 1.0):
        import threading
        self.approved_ips, self.interval = approved_ips, interval
        self.violation: Optional[List[Dict]] = None
        self.checks = 0
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._loop, daemon=True)

    def _loop(self):
        while not self._stop.is_set():
            try:
                found = audit(self.approved_ips)
                self.checks += 1
                if found["violation"] and self.violation is None:
                    self.violation = found["violation"]
            except Exception:
                pass
            self._stop.wait(self.interval)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join(timeout=2 * self.interval + 1)


if __name__ == "__main__":   # python -m ceapp.netaudit --pid 1234 [--camera 192.168.1.50]
    import argparse
    import json
    ap = argparse.ArgumentParser(description="List and classify the network sockets of a process.")
    ap.add_argument("--pid", type=int, required=True)
    ap.add_argument("--camera", action="append", default=[])
    a = ap.parse_args()
    res = audit(resolve_hosts(a.camera), a.pid)
    print(json.dumps(res, indent=2))
    raise SystemExit(1 if res["violation"] else 0)
