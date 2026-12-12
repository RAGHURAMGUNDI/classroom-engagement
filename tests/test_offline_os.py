"""Issue 3: offline operation enforced and checked at the operating-system level."""

import shutil
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from ceapp import netaudit, privacy

ROOT = Path(__file__).resolve().parents[1]


def _unshare_works():
    if not shutil.which("unshare"):
        return False
    return subprocess.run(["unshare", "-rn", "true"], capture_output=True).returncode == 0


needs_netns = pytest.mark.skipif(not _unshare_works(), reason="user network namespaces not available")


# ---------------------------------------------------------- camera allowlist

def test_camera_url_must_be_listed():
    with pytest.raises(netaudit.UnapprovedCameraError):
        netaudit.check_camera_inputs(["rtsp://192.168.1.50/stream"], approved=[])


def test_internet_stream_refused_even_if_listed():
    with pytest.raises(netaudit.UnapprovedCameraError):
        netaudit.check_camera_inputs(["rtsp://8.8.8.8/stream"], approved=["8.8.8.8"])


def test_listed_lan_camera_and_files_accepted():
    assert netaudit.check_camera_inputs(["rtsp://192.168.1.50/s", "data/x.mp4", 0], ["192.168.1.50"]) == \
        ["192.168.1.50"]


# ------------------------------------------------------------- OS socket audit

def test_classification_rules():
    approved = {"192.168.1.50"}
    conns = [
        {"laddr": "127.0.0.1", "raddr": "127.0.0.1", "rport": 8501, "status": "ESTABLISHED"},
        {"laddr": "192.168.1.10", "raddr": "192.168.1.50", "rport": 554, "status": "ESTABLISHED"},
        {"laddr": "192.168.1.10", "raddr": "192.168.1.77", "rport": 554, "status": "ESTABLISHED"},  # unlisted LAN
        {"laddr": "10.0.0.2", "raddr": "142.250.1.1", "rport": 443, "status": "SYN_SENT"},          # internet
        {"laddr": "127.0.0.1", "raddr": None, "rport": None, "status": "LISTEN"},
        {"laddr": "0.0.0.0", "raddr": None, "rport": None, "status": "LISTEN"},                    # open to LAN
    ]
    r = netaudit.classify(conns, approved)
    assert len(r["loopback"]) == 1 and len(r["approved_camera"]) == 1 and len(r["listening"]) == 1
    assert {c["raddr"] for c in r["violation"]} == {"192.168.1.77", "142.250.1.1", None}


def test_audit_sees_real_sockets_of_this_process():
    """The OS (psutil) sees sockets regardless of who opened them."""
    pytest.importorskip("psutil")
    privacy.disable()
    srv = socket.socket(); srv.bind(("127.0.0.1", 0)); srv.listen(1)
    cli = socket.create_connection(srv.getsockname())
    udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        udp.connect(("8.8.8.8", 53))   # sets a remote address without sending a packet
        res = netaudit.audit(set())
        assert any(c["raddr"] == "127.0.0.1" for c in res["loopback"])
        assert any(c["raddr"] == "8.8.8.8" for c in res["violation"])
    except OSError:
        pytest.skip("no IPv4 route in this sandbox")
    finally:
        udp.close(); cli.close(); srv.close()


# ------------------------------------------------------- network namespace

@needs_netns
def test_check_offline_passes_inside_namespace_with_python_guard_off():
    r = subprocess.run(["unshare", "-rn", sys.executable, str(ROOT / "deploy" / "check_offline.py")],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "OFFLINE: OK" in r.stdout


@needs_netns
def test_full_pipeline_runs_with_no_network_at_all(tmp_path):
    """The app needs nothing from the network: the simulator run completes in an empty namespace,
    with the Python guard switched OFF so the OS is the only thing in the way."""
    code = f"""
import sys; sys.path.insert(0, {str(ROOT / 'src')!r})
from ceapp.config import load_config, merge
from ceapp.pipeline import run, synthetic_source
from ceapp.simulate import demo_setup
over, sim = demo_setup(2, 1, 1)
over['storage'] = {{'database': {str(tmp_path / 'n.db')!r}}}
over['privacy'] = dict(over['privacy'], block_network=False, retention_days=None)
cfg = load_config(overrides=over)
sid = run(cfg, frames=synthetic_source(2, fps=cfg['sampling']['max_fps']), source_kind='simulated', quiet=True, sim=sim)
import socket
try:
    socket.create_connection(('1.1.1.1', 443), timeout=3); print('NET-REACHABLE')
except OSError:
    print('NET-BLOCKED')
print('SESSION', sid)
"""
    r = subprocess.run(["unshare", "-rn", sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "NET-BLOCKED" in r.stdout and "SESSION 1" in r.stdout


# ----------------------------------------------- review R1-05 / R1-08

def test_preflight_fails_closed_without_psutil(monkeypatch):
    import builtins
    real_import = builtins.__import__

    def fake(name, *a, **k):
        if name == "psutil":
            raise ImportError("no psutil")
        return real_import(name, *a, **k)
    monkeypatch.setattr(builtins, "__import__", fake)
    with pytest.raises(netaudit.OfflineCheckFailed, match="psutil"):
        netaudit.preflight(require_offline=False, audit_enabled=True)


def test_preflight_refuses_when_internet_reachable(monkeypatch):
    monkeypatch.setattr(privacy, "_ORIGINAL_CONNECT", lambda s, addr: None)   # pretend it connects
    with pytest.raises(netaudit.OfflineCheckFailed, match="internet"):
        netaudit.preflight(require_offline=True, audit_enabled=False, timeout=0.1)


def test_preflight_passes_when_offline(monkeypatch):
    def refuse(s, addr):
        raise OSError("unreachable")
    monkeypatch.setattr(privacy, "_ORIGINAL_CONNECT", refuse)
    assert netaudit.preflight(require_offline=True, audit_enabled=True, timeout=0.1)["internet_reachable"] is False


def test_monitor_detects_lasting_connection_within_seconds():
    pytest.importorskip("psutil")
    import time
    privacy.disable()
    udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        with netaudit.Monitor(set(), interval=0.2) as mon:
            udp.connect(("8.8.8.8", 53))
            for _ in range(30):
                if mon.violation:
                    break
                time.sleep(0.1)
            assert mon.violation and mon.checks >= 1
    except OSError:
        pytest.skip("no IPv4 route in this sandbox")
    finally:
        udp.close()


def test_monitor_cannot_see_very_short_connections():
    """Honest limit: a socket opened and closed between two looks is not seen (the OS must block)."""
    pytest.importorskip("psutil")
    import time
    privacy.disable()
    with netaudit.Monitor(set(), interval=1.0) as mon:
        time.sleep(0.05)
        try:
            u = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            u.connect(("8.8.8.8", 53))
            u.close()
        except OSError:
            pytest.skip("no IPv4 route")
        time.sleep(0.05)
        missed = mon.violation is None
    assert missed


def test_guard_is_removed_after_early_failure(tmp_path):
    from ceapp.config import load_config
    from ceapp.pipeline import run
    orig = socket.socket.connect
    cfg = load_config(overrides={"storage": {"database": str(tmp_path / "x.db")},
                                 "cameras": [{"input": str(tmp_path / "missing.mp4")}]})
    with pytest.raises(Exception):
        run(cfg, quiet=True)
    assert socket.socket.connect is orig            # Python guard switched off again
