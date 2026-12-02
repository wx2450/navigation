"""Time distributions and Windows process memory counters."""
import ctypes as c
from ctypes import wintypes as w
from statistics import median
import sys


def distribution(values):
    if not values:
        return None
    ordered = sorted(values)
    return {"p50": median(ordered), "p95": ordered[(95 * len(ordered) - 1) // 100],
            "max": ordered[-1], "n": len(ordered)}


def memory_counters():
    if sys.platform != "win32":
        return None

    class Counters(c.Structure):
        _fields_ = [("size", w.DWORD), ("page_faults", w.DWORD)] + [
            (field, c.c_size_t) for field in (
                "peak_working_set", "working_set", "quota_peak_paged", "quota_paged",
                "quota_peak_nonpaged", "quota_nonpaged", "pagefile_usage", "peak_pagefile_usage",
            )
        ]

    process = c.WinDLL("kernel32", use_last_error=True).GetCurrentProcess
    process.restype = w.HANDLE
    query = c.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
    query.argtypes = (w.HANDLE, c.POINTER(Counters), w.DWORD)
    query.restype = w.BOOL
    counts = Counters(size=c.sizeof(Counters))
    if not query(process(), c.byref(counts), counts.size):
        return {"win32_error": c.get_last_error()}
    return {"working_set_bytes": counts.working_set, "peak_working_set_bytes": counts.peak_working_set}
