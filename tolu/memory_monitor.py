"""Cross-platform RAM and process memory reporter for keeping Tolu within a 4GB Raspberry Pi 4 budget."""

from __future__ import annotations

import ctypes
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass
class MemoryStats:
    process_rss_mb: float
    system_used_mb: float
    system_available_mb: float
    system_total_mb: float

    @property
    def system_used_pct(self) -> float:
        if self.system_total_mb <= 0:
            return 0.0
        return round((self.system_used_mb / self.system_total_mb) * 100.0, 1)


def get_memory_stats() -> MemoryStats:
    """Collect current process RSS and system RAM usage on Linux (Raspberry Pi) or Windows."""
    if sys.platform.startswith("linux"):
        return _get_linux_memory()
    if sys.platform == "win32":
        return _get_windows_memory()
    return MemoryStats(0.0, 0.0, 0.0, 0.0)


def _get_linux_memory() -> MemoryStats:
    rss_kb = 0.0
    status_path = Path("/proc/self/status")
    if status_path.is_file():
        for line in status_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("VmRSS:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    rss_kb = float(parts[1])
                break

    total_kb = 0.0
    avail_kb = 0.0
    meminfo_path = Path("/proc/meminfo")
    if meminfo_path.is_file():
        for line in meminfo_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                if line.startswith("MemTotal:"):
                    total_kb = float(parts[1])
                elif line.startswith("MemAvailable:"):
                    avail_kb = float(parts[1])

    used_kb = max(0.0, total_kb - avail_kb)
    return MemoryStats(
        process_rss_mb=round(rss_kb / 1024.0, 1),
        system_used_mb=round(used_kb / 1024.0, 1),
        system_available_mb=round(avail_kb / 1024.0, 1),
        system_total_mb=round(total_kb / 1024.0, 1),
    )


def _get_windows_memory() -> MemoryStats:
    total_mb = 0.0
    avail_mb = 0.0
    rss_mb = 0.0

    try:
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        mem_status = MEMORYSTATUSEX()
        mem_status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem_status)):  # type: ignore[attr-defined]
            total_mb = mem_status.ullTotalPhys / (1024.0 * 1024.0)
            avail_mb = mem_status.ullAvailPhys / (1024.0 * 1024.0)
    except Exception:
        pass

    try:
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        k32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        handle = k32.GetCurrentProcess()
        fn = getattr(k32, "K32GetProcessMemoryInfo", None) or getattr(
            ctypes.windll.psapi, "GetProcessMemoryInfo", None  # type: ignore[attr-defined]
        )
        if fn is not None:
            fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), ctypes.c_ulong]
            fn.restype = ctypes.c_int
            if fn(handle, ctypes.byref(pmc), pmc.cb):
                rss_mb = pmc.WorkingSetSize / (1024.0 * 1024.0)
    except Exception:
        pass

    used_mb = max(0.0, total_mb - avail_mb)
    return MemoryStats(
        process_rss_mb=round(rss_mb, 1),
        system_used_mb=round(used_mb, 1),
        system_available_mb=round(avail_mb, 1),
        system_total_mb=round(total_mb, 1),
    )


def format_memory_report() -> str:
    """Return a concise single-line summary of Tolu's process and system RAM footprint."""
    stats = get_memory_stats()
    return (
        f"[RAM] Tolu RSS: {stats.process_rss_mb:.1f} MB | "
        f"System RAM: {stats.system_used_mb:.0f}/{stats.system_total_mb:.0f} MB used "
        f"({stats.system_available_mb:.0f} MB free, {stats.system_used_pct:.1f}%)"
    )
