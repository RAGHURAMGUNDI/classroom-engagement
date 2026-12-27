# Offline deployment (operating-system level)

The professor's requirement is that classroom data never leaves the machine.
The app's own Python guard (`src/ceapp/privacy.py`) is **not enough on its own**:
it only sees sockets opened from Python. Video decoding (FFmpeg inside OpenCV),
ONNX Runtime and any other native library open sockets directly. So the
protection must come from the operating system. The app's checks are a second
line of defence.

## Three kinds of traffic

| Traffic | Example | Allowed? |
|---|---|---|
| Loopback | dashboard at `http://127.0.0.1:8501`, the browser talking to it | Yes |
| Approved camera traffic | RTSP from an IP camera at `192.168.1.50:554` on the classroom LAN | Yes, only for addresses listed in `privacy.approved_camera_hosts`, and only private LAN addresses (10/8, 172.16/12, 192.168/16, fc00::/7, link-local) |
| Internet | anything else: model hosts, telemetry, DNS to public resolvers, cloud APIs | **No**, blocked by the OS |

The one step that needs the internet is `python download_models.py`. Run it
once, **before** any classroom video exists on the machine, then record the
checksums (`python verify_pose_backend.py` writes `models/CHECKSUMS.json`).

## Pick one method

### A. Recorded video files on Linux: no network at all (simplest, no admin rights)

```bash
deploy/run_offline_linux.sh --input data/lesson.mp4 --label "Course X, week 3"
```

This runs the processor inside a new network namespace (`unshare --net`) that
has only its own loopback. Before starting, it checks that `1.1.1.1:443` is
unreachable and refuses to run otherwise. Tested in CI:
`tests/test_offline_os.py::test_full_pipeline_runs_with_no_network_at_all`.

Docker gives the same thing: `docker run --network none ...`.

### B. Live IP cameras on Linux: dedicated user and nftables

1. Create a user that runs only this app: `sudo useradd -m ceapp`.
2. Edit the camera addresses in `deploy/nftables_ceapp.nft`, then load it with `sudo nft -f deploy/nftables_ceapp.nft`.
3. In `config.yaml`, set `privacy.approved_camera_hosts: ["192.168.1.50"]` (the same addresses).
4. Run everything as that user: `sudo -u ceapp -H bash -c 'cd /path/to/classroom-engagement && ./run_dashboard.sh'`.

Packets from user `ceapp` to anything other than loopback and the listed
cameras are dropped and counted (`sudo nft list table inet ceapp`).

### C. Mac (Apple Silicon): dedicated user and pf

1. Create a standard user `ceapp` in System Settings › Users & Groups, and log in as that user to run the app.
2. Edit the camera addresses in `deploy/pf_ceapp.conf`, then install it following the comments in that file.
3. Set `privacy.approved_camera_hosts` in `config.yaml` to the same addresses.

For recorded files only, the simplest option on a Mac is to switch Wi-Fi off and
unplug Ethernet while processing. Then run `deploy/check_offline.py`.

## Verify, every time, from inside the deployment

Run the check the same way you run the app (same user, namespace or container):

```bash
python deploy/check_offline.py --camera 192.168.1.50
```

It switches the app's Python guard off, then tries to reach internet addresses
with Python sockets and with `curl` (native code). It must print
`OFFLINE: OK`. The camera line should say `reachable`.

## What the app checks while running

- **At start:** every network camera URL must be in `approved_camera_hosts` *and* resolve to a private LAN address. Otherwise the run stops (`netaudit.check_camera_inputs`). Nothing is allowed automatically just because it appears in a URL.
- **Every minute:** the app asks the OS (psutil) for all sockets of its own process, including native ones. If any is neither loopback, an approved camera, nor a loopback-only listener, the session stops with an error (`privacy.audit_connections`).
- **Python guard:** blocks Python-level connections to anything except loopback and the approved cameras.

## Limits

- **macOS DNS:** on a Mac, name lookups are made by the system service `mDNSResponder`, not by the app's user, so a
  per-user pf rule does not stop a DNS query from leaving the machine (queries carry names, not classroom data,
  but they are still traffic). Use **IP addresses** for cameras, and for live cameras prefer a **camera network
  with no route to the internet** (a separate switch or VLAN without a gateway). That is the strongest guarantee
  on any operating system.
- The dashboard (Streamlit) runs as a separate process. The per-minute socket audit covers the processing
  process only; to check the dashboard process, run `python -m ceapp.netaudit --pid <PID>` (or `lsof -i -P -n -p <PID>`).
- The per-minute audit is a detector, not a blocker. A short connection that opens and closes between two checks would not be seen. The OS rules in A, B or C are what actually block traffic.
- The Mac pf method and nftables rules were written to the documented syntax but **could not be exercised in this development environment** (no root and no macOS). Test them on the deployment machine with `deploy/check_offline.py` before the first real session.
- The Streamlit dashboard binds to `127.0.0.1` only (`.streamlit/config.toml`). Do not change that to `0.0.0.0`.

## Monitoring is not blocking (round 3)

The app checks its own sockets with the operating system every second (`privacy.audit_interval_s`) and stops if one goes anywhere other than localhost or an approved camera. This is a detector: a connection that opens and closes between two checks is not seen (there is a test that shows this). Blocking is the job of the OS firewall or network namespace described above. Set `privacy.require_offline: true` on the pilot machine so a session refuses to start if the internet is reachable. The macOS `pf` setup and live-camera `nftables` rules are still **unverified** on real hardware.
