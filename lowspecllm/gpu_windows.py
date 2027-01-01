"""DXGI identity and PDH adapter-wide byte counters. No process-budget inference."""
import ctypes as c
import os
import re
import uuid
from ctypes import wintypes as w


class _Desc(c.Structure):
    _fields_ = [("name", c.c_wchar * 128), ("vendor", w.UINT), ("device", w.UINT),
                ("subsystem", w.UINT), ("revision", w.UINT), ("dedicated", c.c_size_t),
                ("system", c.c_size_t), ("shared", c.c_size_t), ("low", w.DWORD),
                ("high", w.DWORD), ("flags", w.UINT)]


class _Value(c.Structure):
    _fields_ = [("status", w.DWORD), ("number", c.c_longlong)]


class _Item(c.Structure):
    _fields_ = [("name", c.c_wchar_p), ("value", _Value)]


def _method(ptr, slot, *types):
    vt = c.cast(ptr, c.POINTER(c.POINTER(c.c_void_p))).contents
    return c.WINFUNCTYPE(c.c_long, c.c_void_p, *types)(vt[slot])


def _adapters():
    # IDXGIFactory1::EnumAdapters1, IDXGIAdapter1::GetDesc1. Release both COM interfaces.
    factory = c.c_void_p()
    iid = uuid.UUID("770aae78-f26f-4dba-a829-253c83d1b387").bytes_le
    if c.windll.dxgi.CreateDXGIFactory1(c.byref(c.create_string_buffer(iid)), c.byref(factory)):
        return []
    rows = []
    try:
        enum = _method(factory, 12, w.UINT, c.POINTER(c.c_void_p))
        for i in range(32):
            p = c.c_void_p()
            if enum(factory, i, c.byref(p)):
                break
            try:
                d = _Desc()
                if _method(p, 10, c.POINTER(_Desc))(p, c.byref(d)) or d.flags & 2:
                    continue
                rows.append((d, (d.high, d.low)))
            finally:
                _method(p, 2)(p)
    finally:
        _method(factory, 2)(factory)
    return rows


def _usage():
    pdh = c.windll.pdh
    query = c.c_void_p()
    if pdh.PdhOpenQueryW(None, None, c.byref(query)):
        return {}
    result = {}
    try:
        counters = {}
        for key in ("Dedicated", "Shared"):
            handle = c.c_void_p()
            path = "\\GPU Adapter Memory(*)\\" + key + " Usage"
            if not pdh.PdhAddEnglishCounterW(query, path, None, c.byref(handle)):
                counters[key] = handle
        if pdh.PdhCollectQueryData(query):
            return {}
        for key, counter in counters.items():
            size, count = w.DWORD(), w.DWORD()
            pdh.PdhGetFormattedCounterArrayW(counter, 0x400, c.byref(size), c.byref(count), None)
            if not 0 < size.value < 1048576:
                continue
            buf = c.create_string_buffer(size.value)
            if pdh.PdhGetFormattedCounterArrayW(counter, 0x400, c.byref(size), c.byref(count), buf):
                continue
            items = c.cast(buf, c.POINTER(_Item))
            for i in range(min(count.value, len(buf) // c.sizeof(_Item))):
                item = items[i]
                match = re.search(r"luid_(0x[\da-f]+)_(0x[\da-f]+)_phys_0$", item.name or "", re.I)
                if match and item.value.status in (0, 1) and item.value.number >= 0:
                    luid = tuple(int(part, 16) for part in match.groups())
                    result.setdefault(luid, {})[key] = item.value.number
    finally:
        pdh.PdhCloseQuery(query)
    return result


def likely_integrated(name: str) -> bool:
    """Avoid counting an UMA frame buffer as independent model capacity."""
    label = re.sub(r"\(tm\)|\(r\)|[™®]", "", name.casefold())
    return bool(re.search(
        r"radeon\s+(?:\d{3,4}[ms]|graphics|vega\s*\d*)\b|intel\s+(?:iris|uhd|hd graphics|graphics|"
        r"arc\s+(?:graphics|\d{3}[vt]?\b))|adreno", label))


def probe_adapters():
    if os.name != "nt":
        return []
    try:
        adapters = _adapters()
    except (OSError, AttributeError, ValueError):
        return []
    try:
        readings = _usage()
    except (OSError, AttributeError, ValueError):
        readings = {}  # Preserve adapter names even without the PDH counters.
    rows = []
    for i, (d, luid) in enumerate(adapters):
        item = readings.get(luid, {})
        used = item.get("Dedicated")
        total = d.dedicated >> 20
        vendor = {0x10de: "NVIDIA", 0x1002: "AMD", 0x8086: "Intel"}.get(d.vendor, "GPU")
        integrated = total < 1024 or likely_integrated(d.name)
        rows.append(dict(name=d.name, index=str(i), vendor=vendor, luid="%08x:%08x" % luid,
                         integrated=integrated, vram_total_mib=total, vram_used_mib=(used or 0) >> 20,
                         vram_free_mib=max(0, d.dedicated - used) >> 20 if used is not None else 0,
                         shared_used_mib=item["Shared"] >> 20 if "Shared" in item else None,
                         vram_source="dxgi+pdh" if used is not None else "unknown",
                         driver_version="", compute_cap="", temperature_c=0, utilization_pct=0))
    return rows
