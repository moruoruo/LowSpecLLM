"""DXGI identity, optional DXCore topology and PDH adapter-wide byte counters."""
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
                # Ignore software renderers and remote display adapters.
                if _method(p, 10, c.POINTER(_Desc))(p, c.byref(d)) or d.flags & 3:
                    continue
                rows.append((d, (d.high, d.low)))
            finally:
                _method(p, 2)(p)
    finally:
        _method(factory, 2)(factory)
    return rows


def _topology(adapters):
    """Read DXCore IsHardware and IsIntegrated without allocating a graphics device.

    Optional on older Windows. Bind by adapter LUID, never by index or model name.
    ABI: microsoft/DirectX-Headers include/directx/dxcore_interface.h.
    """
    core = c.WinDLL("dxcore.dll", winmode=0x800)  # LOAD_LIBRARY_SEARCH_SYSTEM32
    factory, props = c.c_void_p(), {}
    factory_iid = c.create_string_buffer(uuid.UUID("78ee5945-c36e-4b13-a669-005dd11c0f06").bytes_le)
    adapter_iid = c.create_string_buffer(uuid.UUID("f0db4c7f-fe5a-42a2-bd62-f2a6cf6fc83e").bytes_le)
    if core.DXCoreCreateAdapterFactory(c.byref(factory_iid), c.byref(factory)):
        return props
    try:
        by_luid = _method(factory, 4, c.c_void_p, c.c_void_p, c.POINTER(c.c_void_p))
        for _, luid in adapters:
            high, low = luid
            identifier = (c.c_uint32 * 2)(low, high)
            ptr = c.c_void_p()
            if by_luid(factory, c.byref(identifier), c.byref(adapter_iid), c.byref(ptr)):
                continue
            try:
                get = _method(ptr, 6, c.c_uint32, c.c_size_t, c.c_void_p)
                row = props[luid] = {}
                for field, code in (("hardware", 11), ("integrated", 12)):
                    flag = c.c_bool()
                    if get(ptr, code, c.sizeof(flag), c.byref(flag)) == 0:
                        row[field] = flag.value
            finally:
                _method(ptr, 2)(ptr)
    finally:
        _method(factory, 2)(factory)
    return props


def _record_usage(result, key, name, value):
    if value < 0:
        return
    match = re.fullmatch(r"luid_(0x[\da-f]+)_(0x[\da-f]+)_phys_(\d+)", name, re.I)
    if not match:
        return
    luid = (int(match[1], 16), int(match[2], 16))
    # A linked multi-node adapter cannot be budgeted from only node zero.
    row = result.setdefault(luid, {})
    if match[3] != "0" or key in row:
        row["ambiguous"] = True
    row[key] = value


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
                if item.value.status in (0, 1):
                    _record_usage(result, key, item.name or "", item.value.number)
    finally:
        pdh.PdhCloseQuery(query)
    return result


def likely_integrated(name: str) -> bool:
    """Avoid counting an UMA frame buffer as independent model capacity."""
    label = " ".join(re.sub(r"\(tm\)|\(r\)|[™®]", "", name.casefold()).split())
    return bool(re.search(
        r"radeon (?:\d{3,4}[ms]|graphics|vega\s*\d*|r[347] graphics)\b|"
        r"intel (?:iris|uhd|hd graphics|graphics|arc (?:graphics|b3[79]0\b|\d{3}[vt]?\b))|adreno", label)
        and not re.search(r"iris xe max|radeon rx\b", label))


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
    try:
        topology = _topology(adapters)
    except (OSError, AttributeError, ValueError):
        topology = {}
    return _summarize(adapters, readings, topology)


def _summarize(adapters, readings, topology):
    rows = []
    for i, (d, luid) in enumerate(adapters):
        info = topology.get(luid, {})
        # Some headless Windows VM images expose the software renderer without
        # DXGI's software flag or an available DXCore hardware property.
        if (info.get("hardware") is False or not d.name.strip()
                or d.name.strip().casefold() in {"microsoft basic render driver", "microsoft basic display adapter"}
                or (d.vendor == 0x1414 and getattr(d, "device", None) == 0x008C)):
            continue
        item = readings.get(luid, {})
        used = None if item.get("ambiguous") else item.get("Dedicated")
        total = d.dedicated >> 20
        vendor = {0x10de: "NVIDIA", 0x1002: "AMD", 0x8086: "Intel", 0x5143: "Qualcomm"}.get(d.vendor, "GPU")
        integrated = info.get("integrated")
        source = "dxcore" if integrated is not None else "heuristic"
        if integrated is None:
            integrated = total < 1024 or likely_integrated(d.name)
        rows.append(dict(name=d.name, index=str(i), vendor=vendor, luid="%08x:%08x" % luid,
                         topology_source=source,
                         integrated=integrated, vram_total_mib=total, vram_used_mib=(used or 0) >> 20,
                         vram_free_mib=max(0, d.dedicated - used) >> 20 if used is not None else 0,
                         shared_used_mib=item["Shared"] >> 20 if "Shared" in item and not item.get("ambiguous") else None,
                         vram_source="dxgi+pdh" if used is not None else "unknown",
                         driver_version="", compute_cap="", temperature_c=0, utilization_pct=0))
    return rows
