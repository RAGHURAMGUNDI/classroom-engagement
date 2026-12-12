"""Privacy guard: block outgoing network connections from this Python process.

Why: the app must never send data anywhere. This guard makes any attempt by
Python code (ours or a library's) to connect to a non-local address fail loudly.

Limits (be honest about them):
- It covers Python-level sockets only. Video decoding inside OpenCV/FFmpeg and
  ONNX Runtime use native code that bypasses it.
- It is therefore a SECOND line of defence. The real protection is the
  operating system (docs/offline_deployment.md), and netaudit.py checks all
  sockets of the process through the OS once a minute.
"""

from __future__ import annotations

import ipaddress
import socket
from typing import Iterable, Optional, Set

_ORIGINAL_CONNECT = socket.socket.connect
_ORIGINAL_CONNECT_EX = socket.socket.connect_ex
_ORIGINAL_CREATE_CONNECTION = socket.create_connection
_ALLOWED_HOSTS: Set[str] = set()
_ENABLED = False


class NetworkBlockedError(RuntimeError):
    pass


def _host_of(address) -> Optional[str]:
    if isinstance(address, tuple) and address:
        return str(address[0])
    if isinstance(address, (str, bytes)):
        return None  # Unix socket path: local by definition
    return None


def _is_local(host: Optional[str]) -> bool:
    if host is None:
        return True
    if host in ("localhost",) or host in _ALLOWED_HOSTS:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False  # a hostname that is not localhost


def _guarded_connect(self, address):
    host = _host_of(address)
    if not _is_local(host):
        raise NetworkBlockedError(
            f"Blocked outgoing connection to {host}. This app must run offline. "
            "Set privacy.block_network: false only for one-time model downloads."
        )
    return _ORIGINAL_CONNECT(self, address)


def _guarded_connect_ex(self, address):
    host = _host_of(address)
    if not _is_local(host):
        raise NetworkBlockedError(f"Blocked outgoing connection to {host}.")
    return _ORIGINAL_CONNECT_EX(self, address)


def _guarded_create_connection(address, *args, **kwargs):
    host = _host_of(address)
    if not _is_local(host):
        raise NetworkBlockedError(f"Blocked outgoing connection to {host}.")
    return _ORIGINAL_CREATE_CONNECTION(address, *args, **kwargs)


def enable(allowed_hosts: Iterable[str] = ()) -> None:
    """Turn the guard on. allowed_hosts: e.g. the IP of an approved IP camera."""
    global _ENABLED
    _ALLOWED_HOSTS.update(allowed_hosts)
    socket.socket.connect = _guarded_connect
    socket.socket.connect_ex = _guarded_connect_ex
    socket.create_connection = _guarded_create_connection
    _ENABLED = True


def disable() -> None:
    global _ENABLED
    socket.socket.connect = _ORIGINAL_CONNECT
    socket.socket.connect_ex = _ORIGINAL_CONNECT_EX
    socket.create_connection = _ORIGINAL_CREATE_CONNECTION
    _ALLOWED_HOSTS.clear()
    _ENABLED = False


def is_enabled() -> bool:
    return _ENABLED


from contextlib import contextmanager  # noqa: E402


@contextmanager
def guard(allowed_hosts: Iterable[str] = (), active: bool = True):
    """Context-managed network guard (review R1-08): always switched off again, also when the
    session fails early (bad camera, missing model, keyboard interrupt)."""
    if active:
        enable(allowed_hosts)
    try:
        yield
    finally:
        if active:
            disable()
