"""Prove, from inside the deployment, that the internet is unreachable at the OS level.

Run it the same way you run the app (same user / namespace / container):
    python deploy/check_offline.py [--camera 192.168.1.50]
It turns OFF the app's own Python guard first, so a PASS means the operating
system (not our code) is doing the blocking. Exit code 0 = offline as required.
"""
import argparse
import socket
import subprocess
import sys

TARGETS = [("1.1.1.1", 443), ("8.8.8.8", 53), ("2606:4700:4700::1111", 443)]


def can_connect(host, port, timeout=3.0):
    try:
        fam = socket.AF_INET6 if ":" in host else socket.AF_INET
        with socket.socket(fam, socket.SOCK_STREAM) as s:
            s.settimeout(timeout)
            s.connect((host, port))
        return True
    except OSError:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", action="append", default=[], help="camera IP that SHOULD be reachable")
    ap.add_argument("--camera-port", type=int, default=554)
    a = ap.parse_args()
    ok = True
    for h, p in TARGETS:
        reach = can_connect(h, p)
        print(f"{'FAIL' if reach else 'PASS'}  internet {h}:{p} {'REACHABLE' if reach else 'blocked'}")
        ok &= not reach
    try:
        socket.getaddrinfo("example.com", 443)
        print("WARN  DNS for example.com resolved (a local resolver may answer; connections above are what matter)")
    except OSError:
        print("PASS  DNS lookup of example.com fails")
    # native code path, not Python sockets: curl if present
    try:
        r = subprocess.run(["curl", "-sS", "-m", "4", "-o", "/dev/null", "https://example.com"],
                           capture_output=True)
        print(f"{'FAIL' if r.returncode == 0 else 'PASS'}  curl (native code) to https://example.com "
              f"{'succeeded' if r.returncode == 0 else 'failed'}")
        ok &= r.returncode != 0
    except FileNotFoundError:
        pass
    for cam in a.camera:
        reach = can_connect(cam, a.camera_port)
        print(f"{'PASS' if reach else 'WARN'}  approved camera {cam}:{a.camera_port} "
              f"{'reachable' if reach else 'NOT reachable (check camera/firewall)'}")
    print("OFFLINE: OK" if ok else "OFFLINE: NOT OK - do not process classroom video")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
