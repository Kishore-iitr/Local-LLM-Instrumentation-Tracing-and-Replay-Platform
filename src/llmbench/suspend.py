"""Detect system sleep/hibernate during a timed section.

A laptop that suspends mid-run adds hours to whichever request is in flight, and both
the client clock and llama-server's own timers count that time. On Windows,
QueryUnbiasedInterruptTime stops while the system is asleep, so the difference
between it and perf_counter over the same interval is the time spent suspended.
On other platforms the detector reports 0 (no suspend information).
"""

from __future__ import annotations

import ctypes
import sys
import time

SUSPEND_THRESHOLD_MS = 1000.0


def _unbiased_ms() -> float | None:
    if sys.platform != "win32":
        return None
    value = ctypes.c_ulonglong()
    if not ctypes.windll.kernel32.QueryUnbiasedInterruptTime(ctypes.byref(value)):
        return None
    return value.value / 10_000.0  # 100 ns units -> ms


class SuspendClock:
    """Context manager: `.suspended_ms` is the time the machine slept inside the block."""

    def __enter__(self) -> SuspendClock:
        self._t0 = time.perf_counter()
        self._u0 = _unbiased_ms()
        self.suspended_ms = 0.0
        return self

    def __exit__(self, *exc) -> None:
        wall = (time.perf_counter() - self._t0) * 1000.0
        u1 = _unbiased_ms()
        if self._u0 is not None and u1 is not None:
            self.suspended_ms = max(0.0, wall - (u1 - self._u0))

    @property
    def suspended(self) -> bool:
        return self.suspended_ms > SUSPEND_THRESHOLD_MS
