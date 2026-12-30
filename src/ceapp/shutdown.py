"""Graceful shutdown: every way of stopping a session saves the minutes recorded so far.

* Ctrl+C (SIGINT) already raises KeyboardInterrupt, which the pipeline turns into a clean stop.
* Closing the Terminal window (SIGHUP) or a shutdown / ``kill`` (SIGTERM) would otherwise end the
  program at once, without saving the last minute or marking the session finished. Inside
  ``stop_signals_as_ctrl_c()`` they raise ``StoppedBySystem`` (a KeyboardInterrupt) instead.
* While the data is being saved, ``saving()`` holds back a second Ctrl+C (or SIGTERM/SIGHUP), so
  an impatient second press cannot cut the save short; it prints "still saving" instead.

Signal handlers can only be set in the main thread; elsewhere (tests running the pipeline in a
worker thread, a web server) both helpers do nothing.
"""

from __future__ import annotations

import signal
import threading
from contextlib import contextmanager
from typing import Callable, Dict, Iterator, List, Optional


class StoppedBySystem(KeyboardInterrupt):
    """The session was ended by the operating system (terminal closed, shutdown, kill)."""


def _stop_signals() -> List[int]:
    sigs = [signal.SIGTERM]
    if hasattr(signal, "SIGHUP"):         # not on Windows
        sigs.append(signal.SIGHUP)
    return sigs


def _main_thread() -> bool:
    return threading.current_thread() is threading.main_thread()


@contextmanager
def _handlers(handlers: Dict[int, Callable]) -> Iterator[None]:
    old = {}
    if _main_thread():
        for sig, h in handlers.items():
            try:
                old[sig] = signal.signal(sig, h)
            except (ValueError, OSError):    # not allowed here
                pass
    try:
        yield
    finally:
        for sig, h in old.items():
            try:
                signal.signal(sig, h)
            except (ValueError, OSError):
                pass


@contextmanager
def stop_signals_as_ctrl_c() -> Iterator[None]:
    """Turn SIGTERM / SIGHUP into StoppedBySystem for the duration of the block."""
    def raise_stop(signum, frame):
        raise StoppedBySystem(signal.Signals(signum).name)

    with _handlers({s: raise_stop for s in _stop_signals()}):
        yield


@contextmanager
def saving(notify: Optional[Callable[[str], None]] = print) -> Iterator[List[int]]:
    """Hold back Ctrl+C and the stop signals while the block runs. Yields the list of signals that
    arrived meanwhile (they are not re-raised: the session is ending anyway)."""
    got: List[int] = []

    def hold(signum, frame):
        got.append(signum)
        if notify is not None and len(got) == 1:
            notify("Still saving the session, please wait a few seconds...")

    with _handlers({s: hold for s in [signal.SIGINT] + _stop_signals()}):
        yield got
