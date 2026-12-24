"""Peak VRAM / RAM sampling for one backend process.

VRAM: NVML device memory in use, sampled every `interval_s`, minus the baseline read
just before the server starts (Windows WDDM does not report per-process GPU memory).
RAM: the server process's peak working set (psutil `peak_wset` on Windows, else max
sampled RSS).
"""

from __future__ import annotations

import threading
import time

import psutil

try:
    import pynvml
except ImportError:  # pragma: no cover
    pynvml = None


def _nvml_handle():
    if pynvml is None:
        return None
    try:
        pynvml.nvmlInit()
        return pynvml.nvmlDeviceGetHandleByIndex(0)
    except Exception:  # noqa: BLE001 - no NVIDIA driver
        return None


def gpu_used_mib() -> float | None:
    h = _nvml_handle()
    if h is None:
        return None
    return pynvml.nvmlDeviceGetMemoryInfo(h).used / 2**20


class GpuBusyError(RuntimeError):
    pass


def wait_for_free_gpu(limit_mib: float, timeout_s: float, poll_s: float = 10.0,
                      read=None, sleep=time.sleep) -> float:
    """Block until other programs hold at most `limit_mib` of VRAM; return seconds waited."""
    read = read or gpu_used_mib
    waited = 0.0
    while True:
        used = read()
        if used is None or used <= limit_mib:
            return waited
        if waited >= timeout_s:
            raise GpuBusyError(f"{used:.0f} MiB of VRAM in use by other programs after waiting "
                               f"{waited:.0f} s (limit {limit_mib:.0f} MiB)")
        if waited == 0:
            print(f"waiting: {used:.0f} MiB of VRAM in use, limit {limit_mib:.0f} MiB", flush=True)
        sleep(poll_s)
        waited += poll_s


class ResourceMonitor:
    def __init__(self, interval_s: float = 0.1):
        self.interval_s = interval_s
        self._h = _nvml_handle()
        self.vram_baseline_mib = gpu_used_mib()
        self.vram_peak_mib: float | None = self.vram_baseline_mib
        self.rss_peak_mib: float | None = None
        self._pid: int | None = None
        self._stop = threading.Event()
        self._t: threading.Thread | None = None

    def attach(self, pid: int | None) -> None:
        self._pid = pid
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()

    def _sample(self) -> None:
        if self._h is not None:
            used = pynvml.nvmlDeviceGetMemoryInfo(self._h).used / 2**20
            self.vram_peak_mib = max(self.vram_peak_mib or 0.0, used)
        if self._pid:
            try:
                mi = psutil.Process(self._pid).memory_info()
                peak = getattr(mi, "peak_wset", mi.rss) / 2**20
                self.rss_peak_mib = max(self.rss_peak_mib or 0.0, peak)
            except psutil.Error:
                pass

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._sample()
            time.sleep(self.interval_s)

    def stop(self) -> dict:
        if self._t:
            self._sample()
            self._stop.set()
            self._t.join(timeout=2)
        delta = None
        if self.vram_peak_mib is not None and self.vram_baseline_mib is not None:
            delta = self.vram_peak_mib - self.vram_baseline_mib
        return {
            "vram_baseline_mib": self.vram_baseline_mib,
            "vram_peak_device_mib": self.vram_peak_mib,
            "vram_peak_mib": delta,
            "ram_peak_mib": self.rss_peak_mib,
        }
