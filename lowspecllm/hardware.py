"""Windows dGPU + iGPU hybrid hardware probe, fast real-time telemetry sampler,
WDDM shared segment estimator, Commit Charge / Pagefile auditor, and safe GUI
iGPU desktop offload manager (with automatic registry backup & rollback).

Zero external dependencies (pure Python stdlib + Win32 ctypes + OS tools).
"""

from __future__ import annotations

import ctypes
import csv
from ctypes import wintypes
import datetime as dt
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import struct
import threading
import time
from typing import Any

from .gpu_windows import likely_integrated, probe_adapters

KNOWN_VRAM_THIEF_EXES: dict[str, str] = {
    "msedge.exe": "Microsoft Edge",
    "chrome.exe": "Google Chrome",
    "brave.exe": "Brave Browser",
    "firefox.exe": "Mozilla Firefox",
    "code.exe": "VS Code / Electron",
    "cursor.exe": "Cursor IDE",
    "discord.exe": "Discord",
    "slack.exe": "Slack",
    "teams.exe": "Microsoft Teams",
    "ms-teams.exe": "Microsoft Teams (New)",
    "wechat.exe": "WeChat",
    "weixin.exe": "WeChat",
    "qq.exe": "QQ",
    "feishu.exe": "Feishu / Lark",
    "dingtalk.exe": "DingTalk",
    "spotify.exe": "Spotify",
    "steamwebhelper.exe": "Steam WebHelper",
    "wallpaper32.exe": "Wallpaper Engine (32-bit)",
    "wallpaper64.exe": "Wallpaper Engine (64-bit)",
}

DIRECTX_GPU_PREFS_KEY = r"Software\Microsoft\DirectX\UserGpuPreferences"

_STATIC_CACHE_LOCK = threading.Lock()
_CACHED_CPU: dict[str, Any] | None = None
_CACHED_VIDEO: tuple[float, list[dict[str, Any]], list[dict[str, Any]]] | None = None
_MONITORED_GPU: dict[str, Any] | None = None
_CACHED_DISKS: tuple[float, list[dict[str, Any]]] | None = None


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", wintypes.DWORD),
        ("dwMemoryLoad", wintypes.DWORD),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


class _PERFORMANCE_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("CommitTotal", ctypes.c_size_t),
        ("CommitLimit", ctypes.c_size_t),
        ("CommitPeak", ctypes.c_size_t),
        ("PhysicalTotal", ctypes.c_size_t),
        ("PhysicalAvailable", ctypes.c_size_t),
        ("SystemCache", ctypes.c_size_t),
        ("KernelTotal", ctypes.c_size_t),
        ("KernelPaged", ctypes.c_size_t),
        ("KernelNonpaged", ctypes.c_size_t),
        ("PageSize", ctypes.c_size_t),
        ("HandleCount", wintypes.DWORD),
        ("ProcessCount", wintypes.DWORD),
        ("ThreadCount", wintypes.DWORD),
    ]


def _run_cmd(args: list[str], timeout: float = 6.0) -> tuple[int, str]:
    """Run a subprocess quietly without flashing console windows on Windows."""
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        if args[0].lower() == "powershell":
            args = [str(Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"), *args[1:-1]] + ["[Console]::OutputEncoding = [Text.Encoding]::UTF8; " + args[-1]]
        proc = subprocess.run(
            args,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            creationflags=creationflags,
        )
        return proc.returncode, (proc.stdout or "").strip()
    except Exception as exc:
        return -1, str(exc)


def native_arch() -> str:
    """Detect the OS architecture even under x86/x64 emulation on Windows ARM64."""
    if os.name != "nt":
        return platform.machine()
    try:
        process, native = wintypes.USHORT(), wintypes.USHORT()
        query = ctypes.windll.kernel32.IsWow64Process2
        if query(wintypes.HANDLE(-1), ctypes.byref(process), ctypes.byref(native)):
            names = {0xAA64: "ARM64", 0x8664: "AMD64", 0x014C: "x86", 0x01C4: "ARM"}
            if native.value in names:
                return names[native.value]
    except (AttributeError, OSError):
        pass
    return os.environ.get("PROCESSOR_ARCHITEW6432") or platform.machine()


def probe_system_memory() -> dict[str, Any]:
    """Probe physical RAM, Windows Commit Limit, Commit Charge, Pagefile, and WDDM cap (< 1ms)."""
    if os.name == "nt":
        mem = _MEMORYSTATUSEX()
        mem.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)):
            mem = _MEMORYSTATUSEX()  # GetPerformanceInfo below is an independent fallback.

        total_phys_mib = int(mem.ullTotalPhys // (1024 * 1024))
        avail_phys_mib = int(mem.ullAvailPhys // (1024 * 1024))
        commit_limit_mib = int(mem.ullTotalPageFile // (1024 * 1024))
        avail_commit_mib = int(mem.ullAvailPageFile // (1024 * 1024))

        perf = _PERFORMANCE_INFORMATION()
        perf.cb = ctypes.sizeof(_PERFORMANCE_INFORMATION)
        try:
            valid = ctypes.windll.psapi.GetPerformanceInfo(ctypes.byref(perf), perf.cb)
        except (OSError, AttributeError):
            valid = False
        if valid and perf.PageSize:
            page_size = int(perf.PageSize)
            if not total_phys_mib:
                total_phys_mib = perf.PhysicalTotal * page_size >> 20
                avail_phys_mib = perf.PhysicalAvailable * page_size >> 20
            commit_limit_mib = int((perf.CommitLimit * page_size) // (1024 * 1024))
            commit_used_mib = int((perf.CommitTotal * page_size) // (1024 * 1024))
            commit_peak_mib = int((perf.CommitPeak * page_size) // (1024 * 1024))
            avail_commit_mib = max(0, commit_limit_mib - commit_used_mib)
        else:
            commit_used_mib = max(0, commit_limit_mib - avail_commit_mib)
            commit_peak_mib = commit_used_mib
    else:
        total_phys_mib = 16384
        avail_phys_mib = 8192
        commit_limit_mib = 24576
        avail_commit_mib = 12288
        commit_used_mib = 12288
        commit_peak_mib = 12288
        meminfo = Path("/proc/meminfo")
        if meminfo.exists():
            kv: dict[str, int] = {}
            for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    nums = [int(s) for s in v.split() if s.isdigit()]
                    if nums:
                        kv[k.strip()] = nums[0] // 1024
            total_phys_mib = kv.get("MemTotal", total_phys_mib)
            avail_phys_mib = kv.get("MemAvailable", avail_phys_mib)
            swap_total = kv.get("SwapTotal", 0)
            swap_free = kv.get("SwapFree", 0)
            commit_limit_mib = total_phys_mib + swap_total
            avail_commit_mib = avail_phys_mib + swap_free
            commit_used_mib = max(0, commit_limit_mib - avail_commit_mib)
            commit_peak_mib = commit_used_mib

    pagefile_allocated_mib = max(0, commit_limit_mib - total_phys_mib)
    wddm_shared_ceiling_mib = int(total_phys_mib * 0.50)
    headroom_mib = 4352
    safe_pagelocked_pool_mib = max(
        0, min(wddm_shared_ceiling_mib, avail_commit_mib - headroom_mib, avail_phys_mib - 2560)
    )

    return {
        "total_ram_mib": total_phys_mib,
        "avail_ram_mib": avail_phys_mib,
        "used_ram_mib": max(0, total_phys_mib - avail_phys_mib),
        "commit_limit_mib": commit_limit_mib,
        "commit_used_mib": commit_used_mib,
        "commit_peak_mib": commit_peak_mib,
        "avail_commit_mib": avail_commit_mib,
        "pagefile_allocated_mib": pagefile_allocated_mib,
        "wddm_shared_ceiling_mib": wddm_shared_ceiling_mib,
        "safe_pagelocked_pool_mib": safe_pagelocked_pool_mib,
    }


def probe_disks() -> list[dict[str, Any]]:
    """Inspect mounted Windows drive free space (cached for 30s)."""
    global _CACHED_DISKS
    now = time.monotonic()
    with _STATIC_CACHE_LOCK:
        if _CACHED_DISKS and (now - _CACHED_DISKS[0]) < 30.0:
            return list(_CACHED_DISKS[1])

    drives: list[dict[str, Any]] = []
    if os.name == "nt":
        bitmask = ctypes.windll.kernel32.GetLogicalDrives()
        for idx in range(26):
            if bitmask & (1 << idx):
                letter = f"{chr(65 + idx)}:\\"
                dtype = ctypes.windll.kernel32.GetDriveTypeW(ctypes.c_wchar_p(letter))
                if dtype == 3:
                    try:
                        usage = shutil.disk_usage(letter)
                        drives.append(
                            {
                                "drive": letter[:2],
                                "total_gib": round(usage.total / (1024**3), 1),
                                "free_gib": round(usage.free / (1024**3), 1),
                            }
                        )
                    except OSError:
                        continue
    else:
        usage = shutil.disk_usage("/")
        drives.append(
            {
                "drive": "/",
                "total_gib": round(usage.total / (1024**3), 1),
                "free_gib": round(usage.free / (1024**3), 1),
            }
        )
    with _STATIC_CACHE_LOCK:
        _CACHED_DISKS = (now, drives)
    return list(drives)


def _probe_nvidia_fast(*, telemetry=False) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Read NVIDIA board-wide memory. Older drivers may lack optional fields."""
    dgpu_list: list[dict[str, Any]] = []
    vram_processes: list[dict[str, Any]] = []
    if os.name == "nt":
        locations = (Path(os.environ["SystemRoot"]) / "System32/nvidia-smi.exe",
                     Path(os.environ.get("ProgramFiles", "")) / "NVIDIA Corporation/NVSMI/nvidia-smi.exe")
        nvsmi = next((str(p) for p in locations if p.is_absolute() and p.is_file()), None)
    else:
        nvsmi = shutil.which("nvidia-smi")
    if not nvsmi:
        return dgpu_list, vram_processes

    required = "index,name,memory.total,memory.used,memory.free,driver_version"
    fields = required if telemetry else required + ",compute_cap,temperature.gpu,utilization.gpu"

    def query(names):
        return _run_cmd([nvsmi, "--query-gpu=" + names, "--format=csv,noheader,nounits"],
                        timeout=0.9 if telemetry else 2.5)

    rc, out = query(fields)
    if rc > 0 and fields != required:
        rc, out = query(required)
    if rc == 0 and out:
        for parts in csv.reader(out.splitlines(), skipinitialspace=True):
            parts = [v.strip() for v in parts]
            if len(parts) < 6 or not parts[0].isdigit() or not parts[1]:
                continue
            try:
                total, used, free = (int(float(t)) for t in parts[2:5])
            except (ValueError, OverflowError):
                continue
            if total <= 0 or min(used, free) < 0 or max(used, free) > total:
                continue
            temp = parts[7] if len(parts) > 7 else ""
            util = parts[8] if len(parts) > 8 else ""
            dgpu_list.append(dict(
                index=parts[0], vendor="NVIDIA", name=parts[1], integrated=False,
                vram_source="nvidia-smi", vram_total_mib=total, vram_used_mib=used,
                vram_free_mib=min(free, total - used), driver_version=parts[5],
                compute_cap=parts[6] if len(parts) > 6 else "",
                temperature_c=int(float(temp)) if temp.replace(".", "", 1).isdecimal() else 0,
                utilization_pct=int(float(util)) if util.replace(".", "", 1).isdecimal() else 0,
            ))
    if telemetry or not dgpu_list:
        return dgpu_list, vram_processes

    rc_p, out_p = _run_cmd(
        [
            nvsmi,
            "--query-compute-apps=pid,process_name,used_gpu_memory",
            "--format=csv,noheader,nounits",
        ],
        timeout=3.0,
    )
    if rc_p == 0 and out_p:
        for line in out_p.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 3:
                vram_processes.append(
                    {
                        "pid": parts[0],
                        "process": Path(parts[1]).name,
                        "full_path": parts[1],
                        "used_mib": int(float(parts[2])) if parts[2].replace(".", "", 1).isdigit() else 0,
                    }
                )
    return dgpu_list, vram_processes


def _probe_static_video_controllers() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Enumerate Windows video controllers once and cache iGPUs + non-NVIDIA dGPUs."""
    global _CACHED_VIDEO
    igpu_list: list[dict[str, Any]] = []
    fallback_dgpus: list[dict[str, Any]] = []
    if os.name == "nt":
        ps_cmd = (
            "Get-CimInstance Win32_VideoController | "
            "Select-Object Name,AdapterCompatibility,DriverVersion | "
            "ConvertTo-Json -Compress"
        )
        rc, out = _run_cmd(["powershell", "-NoProfile", "-Command", ps_cmd], timeout=8.0)
        if rc == 0 and out:
            try:
                raw = json.loads(out)
                controllers = raw if isinstance(raw, list) else [raw]
                for ctrl in controllers:
                    if not isinstance(ctrl, dict):
                        continue
                    name = str(ctrl.get("Name") or "").strip()
                    compat = str(ctrl.get("AdapterCompatibility") or "").strip()
                    lname = name.lower()
                    if not name or any(
                        skip in lname
                        for skip in ("basic display", "basic render", "virtual", "parsec", "idd", "rdp", "oray", "todesk")
                    ):
                        continue
                    if likely_integrated(name):
                        igpu_list.append(
                            {
                                "vendor": compat or ("Qualcomm" if "adreno" in lname else
                                                    "AMD" if "amd" in lname or "radeon" in lname else "Intel"),
                                "name": name,
                                "integrated": True,
                                "driver_version": str(ctrl.get("DriverVersion") or ""),
                            }
                        )
                    else:
                        # Win32_VideoController.AdapterRAM truncates to DWORD. Never plan from it.
                        fallback_dgpus.append(
                            {
                                "index": str(len(fallback_dgpus)),
                                "vendor": "NVIDIA" if "nvidia" in lname else (compat or "GPU"),
                                "name": name,
                                "integrated": False,
                                "vram_total_mib": 0,
                                "vram_used_mib": 0,
                                "vram_free_mib": 0,
                                "vram_source": "unknown",
                                "driver_version": str(ctrl.get("DriverVersion") or ""),
                                "compute_cap": "",
                                "temperature_c": 0,
                                "utilization_pct": 0,
                            }
                        )
            except json.JSONDecodeError:
                pass
    with _STATIC_CACHE_LOCK:
        _CACHED_VIDEO = (time.monotonic(), igpu_list, fallback_dgpus)
    return igpu_list, fallback_dgpus


def _gpu_key(name):
    return "".join(name.casefold().removeprefix("nvidia ").replace("(tm)", "").replace("(r)", "").split())


def _merge_cards(adapters, nv):
    """Prefer nvidia-smi for each uniquely identified NVIDIA adapter. Never add capacities."""
    result = []
    native = [a for a in adapters if a["vendor"] == "NVIDIA"]
    for row in adapters:
        if row.get("integrated"):
            continue
        if row["vendor"] == "NVIDIA":
            key = _gpu_key(row["name"])
            matches = [n for n in nv if _gpu_key(n["name"]) == key]
            if len(matches) == 1 and sum(_gpu_key(a["name"]) == key for a in native) == 1:
                # Preserve the DXGI display name for Vulkan matching.
                row = {**row, **matches[0], "name": row["name"]}
        result.append(row)
    for n in nv:
        if not any(_gpu_key(a["name"]) == _gpu_key(n["name"]) for a in native):
            result.append(n)
    return sorted(result, key=lambda d: (d["vram_free_mib"], d["vram_total_mib"]), reverse=True)


def probe_gpus(use_cached_igpu: bool = True) -> dict[str, Any]:
    """Collect integrated and discrete devices without treating shared memory as VRAM."""
    nv, processes = _probe_nvidia_fast()
    adapters = probe_adapters()
    if adapters:
        igpus = [row for row in adapters if row["integrated"]]
    else:
        with _STATIC_CACHE_LOCK:
            cache = _CACHED_VIDEO if use_cached_igpu else None
        if cache and time.monotonic() - cache[0] < 30:
            igpus, adapters = cache[1:]
        else:
            igpus, adapters = _probe_static_video_controllers()
    cards = _merge_cards(adapters, nv)
    return {
        "is_hybrid_dgpu_igpu": bool(cards and igpus),
        "primary_dgpu": cards[0] if cards else None,
        "dgpus": cards,
        "igpus": list(igpus),
        "compute_processes": processes,
    }


def set_monitored_gpu(gpu: dict[str, Any] | None) -> None:
    """Pin telemetry to the card selected at launch. Clear it when a managed process stops."""
    global _MONITORED_GPU
    if os.name == "nt":
        with _STATIC_CACHE_LOCK:
            _MONITORED_GPU = dict(gpu) if gpu else None


def _tracked_card(cards, target):
    if not target:
        return cards[0] if cards else None
    if target.get("luid"):
        return next((d for d in cards if d.get("luid") == target["luid"]), None)
    matches = [d for d in cards if _gpu_key(d["name"]) == _gpu_key(target.get("name", ""))]
    return matches[0] if len(matches) == 1 else None


def probe_fast_telemetry() -> dict[str, Any]:
    """Sample adapter usage and OS memory independently of the desktop UI."""
    mem = probe_system_memory()
    adapters = probe_adapters()
    with _STATIC_CACHE_LOCK:
        target = _MONITORED_GPU
    cards = _merge_cards(adapters, [])
    dgpu = _tracked_card(cards, target)
    if ((not adapters and (not target or target.get("vendor") == "NVIDIA"))
            or (dgpu and dgpu["vram_source"] == "unknown" and dgpu["vendor"] == "NVIDIA")
            or (not dgpu and target and target.get("vendor") == "NVIDIA")):
        nv, _ = _probe_nvidia_fast(telemetry=True)
        dgpu = _tracked_card(_merge_cards(adapters, nv), target)
    return {
        "adapters": adapters,
        "monitored_luid": dgpu.get("luid") if dgpu else None,
        "vram_source": dgpu.get("vram_source", "unknown") if dgpu else "unknown",
        "timestamp": dt.datetime.now().strftime("%H:%M:%S"),
        "vram_total_mib": dgpu["vram_total_mib"] if dgpu else 0,
        "vram_used_mib": dgpu["vram_used_mib"] if dgpu else 0,
        "vram_free_mib": dgpu["vram_free_mib"] if dgpu else 0,
        "gpu_temp_c": dgpu["temperature_c"] if dgpu else 0,
        "gpu_util_pct": dgpu["utilization_pct"] if dgpu else 0,
        "ram_total_mib": mem["total_ram_mib"],
        "ram_used_mib": mem["used_ram_mib"],
        "ram_avail_mib": mem["avail_ram_mib"],
        "commit_limit_mib": mem["commit_limit_mib"],
        "commit_used_mib": mem["commit_used_mib"],
        "commit_avail_mib": mem["avail_commit_mib"],
        "safe_pagelocked_pool_mib": mem["safe_pagelocked_pool_mib"],
        "compute_processes": [],
    }


def read_windows_gpu_preferences(reg_subkey: str = DIRECTX_GPU_PREFS_KEY) -> dict[str, str]:
    """Read HKCU\\Software\\Microsoft\\DirectX\\UserGpuPreferences."""
    prefs: dict[str, str] = {}
    if os.name != "nt":
        return prefs
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, reg_subkey, 0, winreg.KEY_READ) as key:
            idx = 0
            while True:
                try:
                    val_name, val_data, _ = winreg.EnumValue(key, idx)
                    prefs[str(val_name)] = str(val_data)
                    idx += 1
                except OSError:
                    break
    except OSError:
        pass
    return prefs


_PREF_LOCK = threading.Lock()


def apply_igpu_preferences(exe_paths: list[str], backup_dir: Path,
                           reg_subkey: str = DIRECTX_GPU_PREFS_KEY) -> dict[str, Any]:
    """Journal only the selected registry values before changing them."""
    if os.name != "nt":
        raise OSError("GPU preference changes require Windows")
    import winreg

    with _PREF_LOCK:
        backup_dir.mkdir(parents=True, exist_ok=True)
        backup = backup_dir / "gpu_preferences_backup.json"
        journal = {"registry_key": f"HKCU\\{reg_subkey}", "owned": {}, "version": 2}
        if backup.is_file():
            existing = json.loads(backup.read_text("utf-8"))
            if existing.get("version") != 2:
                raise ValueError("检测到旧版完整备份，无法确定改动归属。请先保留并移走旧备份。")
            if existing.get("registry_key") != journal["registry_key"]:
                raise ValueError("GPU registry key mismatch")
            journal = existing
        pending = {}
        with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, reg_subkey, 0,
                                winreg.KEY_QUERY_VALUE | winreg.KEY_SET_VALUE) as key:
            for path in dict.fromkeys(p.strip() for p in exe_paths if p.strip()):
                if not Path(path).is_absolute() or not path.lower().endswith(".exe"):
                    raise ValueError("需要完整的 .exe 路径")
                try:
                    before, kind = winreg.QueryValueEx(key, path)
                    if kind != winreg.REG_SZ:
                        continue
                except FileNotFoundError:
                    before = None
                parts = [v for v in (before or "").split(";") if v and not v.lower().startswith("gpupreference=")]
                after = ";".join(["GpuPreference=1", *parts, ""])
                if before != after:
                    journal["owned"][path.casefold()] = {"path": path, "before": before, "after": after}
                    pending[path] = after
            if pending:
                tmp = backup.with_suffix(".tmp")
                tmp.write_text(json.dumps(journal, ensure_ascii=False, indent=2), "utf-8")
                tmp.replace(backup)
                for path, value in pending.items():
                    winreg.SetValueEx(key, path, 0, winreg.REG_SZ, value)
        return {"applied_count": len(pending), "applied_paths": list(pending), "backup_file": str(backup)}


def restore_igpu_preferences(backup_dir: Path, reg_subkey: str = DIRECTX_GPU_PREFS_KEY) -> dict[str, Any]:
    import winreg

    with _PREF_LOCK:
        backup = backup_dir / "gpu_preferences_backup.json"
        journal = json.loads(backup.read_text("utf-8"))
        if journal.get("version") != 2 or journal.get("registry_key") != f"HKCU\\{reg_subkey}":
            raise ValueError("备份无法确认改动归属，请手动核对，未改动注册表。")
        restored = removed = skipped = 0
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, reg_subkey, 0,
                            winreg.KEY_QUERY_VALUE | winreg.KEY_SET_VALUE) as key:
            for entry in journal["owned"].values():
                path = entry["path"]
                try:
                    current = winreg.QueryValueEx(key, path)
                except FileNotFoundError:
                    current = None
                if current != (entry["after"], winreg.REG_SZ):
                    skipped += 1
                elif entry["before"] is None:
                    winreg.DeleteValue(key, path)
                    removed += 1
                else:
                    winreg.SetValueEx(key, path, 0, winreg.REG_SZ, entry["before"])
                    restored += 1
        backup.replace(backup_dir / "gpu_preferences_last_restore.json")
        return {"restored_values": restored, "removed_added_values": removed, "skipped": skipped,
                "backup_file": str(backup_dir / "gpu_preferences_last_restore.json")}


class _ProcessEntry(ctypes.Structure):
    _fields_ = [
        ("size", wintypes.DWORD), ("usage", wintypes.DWORD), ("pid", wintypes.DWORD),
        ("heap", ctypes.c_size_t), ("module", wintypes.DWORD), ("threads", wintypes.DWORD),
        ("parent", wintypes.DWORD), ("priority", wintypes.LONG), ("flags", wintypes.DWORD),
        ("exe", wintypes.WCHAR * 260),
    ]


def _desktop_apps():
    """Use a read-only process snapshot. Query paths only for known desktop apps."""
    kernel = ctypes.WinDLL("kernel32")
    kernel.CreateToolhelp32Snapshot.restype = kernel.OpenProcess.restype = wintypes.HANDLE
    snapshot = kernel.CreateToolhelp32Snapshot(2, 0)  # TH32CS_SNAPPROCESS
    if snapshot in (None, wintypes.HANDLE(-1).value):
        return {}
    snapshot = wintypes.HANDLE(snapshot)
    apps = {}
    try:
        row = _ProcessEntry()
        row.size = ctypes.sizeof(row)
        more = kernel.Process32FirstW(snapshot, ctypes.byref(row))
        while more:
            name = row.exe.casefold()
            if name in KNOWN_VRAM_THIEF_EXES:
                handle = wintypes.HANDLE(kernel.OpenProcess(0x1000, False, row.pid))  # QUERY_LIMITED_INFORMATION
                if handle:
                    try:
                        path = ctypes.create_unicode_buffer(32768)
                        size = wintypes.DWORD(len(path))
                        if kernel.QueryFullProcessImageNameW(handle, 0, path, ctypes.byref(size)):
                            if Path(path.value).name.casefold() == name:
                                key = (name, path.value)
                                apps[key] = apps.get(key, 0) + 1
                    finally:
                        kernel.CloseHandle(handle)
            more = kernel.Process32NextW(snapshot, ctypes.byref(row))
    finally:
        kernel.CloseHandle(snapshot)
    return apps


def scan_running_vram_thieves(reg_subkey: str = DIRECTX_GPU_PREFS_KEY) -> list[dict[str, Any]]:
    """List known applications as candidates, without claiming measured VRAM usage."""
    if os.name != "nt":
        return []
    prefs = {k.casefold(): v for k, v in read_windows_gpu_preferences(reg_subkey).items()}
    found = []
    try:
        apps = _desktop_apps()
    except (AttributeError, OSError):
        return []
    for (name, path), count in sorted(apps.items()):
        pref = prefs.get(path.casefold(), "")
        found.append(dict(exe=name, label=KNOWN_VRAM_THIEF_EXES[name], path=path, instance_count=count,
                          current_pref=pref or "Default (Auto)",
                          pinned_to_igpu="gpupreference=1" in pref.casefold().replace(" ", "").split(";")))
    return found


def _physical_cores():
    """Each variable-size RelationProcessorCore record represents one physical core."""
    query = ctypes.windll.kernel32.GetLogicalProcessorInformationEx
    size = wintypes.DWORD()
    query(0, None, ctypes.byref(size))
    if not 8 <= size.value <= (1 << 20):
        return 0
    buf = ctypes.create_string_buffer(size.value)
    if not query(0, buf, ctypes.byref(size)):
        return 0
    pos = count = 0
    while pos + 8 <= size.value:
        relation, length = struct.unpack_from("<II", buf, pos)
        if relation or length < 8 or pos + length > size.value:
            return 0
        count += 1
        pos += length
    return count if pos == size.value else 0


def probe_cpu() -> dict[str, Any]:
    """Read CPU identity and topology without loading PowerShell or using WMI."""
    global _CACHED_CPU
    with _STATIC_CACHE_LOCK:
        if _CACHED_CPU is not None:
            return dict(_CACHED_CPU)

    logical = os.cpu_count() or 1
    physical = max(1, logical // 2)
    arch = native_arch()
    name = arch or "CPU"
    if os.name == "nt":
        import winreg
        try:
            physical = _physical_cores() or physical
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                name = str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip() or name
        except (OSError, AttributeError):
            pass
    res = dict(name=name, physical_cores=physical, logical_threads=logical, architecture=arch)
    with _STATIC_CACHE_LOCK:
        _CACHED_CPU = res
    return dict(res)


def classify_hardware_tier(vram_mib: int, ram_mib: int, is_hybrid: bool) -> dict[str, str]:
    """Classify the hardware. The live planner still checks available memory."""
    vram_gib = vram_mib / 1024.0
    ram_gib = ram_mib / 1024.0
    if vram_gib < 2:
        return {
            "tier_id": "cpu", "tier_name_zh": "CPU 兼容模式", "tier_name_en": "CPU compatible",
            "recommended_target_zh": "先试用 0.5B 或 1.5B，按剩余内存选择更大的模型。",
            "recommended_target_en": "Start with 0.5B or 1.5B and check available RAM before scaling up.",
        }
    if vram_gib >= 11.0 and ram_gib >= 28.0:
        return {
            "tier_id": "tier_1_plus",
            "tier_name_zh": "Tier 1+ · 12G 甜点旗舰越级档",
            "tier_name_en": "Tier 1+ · 12GB Sweet-Spot Flagship",
            "recommended_target_zh": "稀疏 MoE 与长文问答。请按实时内存预算选择模型和上下文。",
            "recommended_target_en": "Sparse MoE and document Q&A. Select the model and context using the current memory budget.",
        }
    if vram_gib >= 7.5 and ram_gib >= 28.0:
        return {
            "tier_id": "tier_1",
            "tier_name_zh": "Tier 1 · 8G 显存 + 32G 内存黄金越级档",
            "tier_name_en": "Tier 1 · 8GB VRAM + 32GB RAM Overdrive Tier",
            "recommended_target_zh": "35B MoE 可参考 Strata 128K 样例，实际窗口取决于可用内存和模型。",
            "recommended_target_en": "See the 128K Strata example for 35B MoE. Actual context depends on the model and available memory.",
        }
    if vram_gib >= 5.5 and ram_gib >= 14.5:
        return {
            "tier_id": "tier_2",
            "tier_name_zh": "Tier 2 · 6G~8G 显存 + 16G 内存主流平民档",
            "tier_name_en": "Tier 2 · 6GB-8GB VRAM + 16GB RAM Mainstream Budget Tier",
            "recommended_target_zh": "从 4B 开始，内存充足时可选 8B 或 14B。",
            "recommended_target_en": "Start with 4B. Consider 8B or 14B if memory permits.",
        }
    return {
        "tier_id": "tier_3",
        "tier_name_zh": "Tier 3 · 轻量模式",
        "tier_name_en": "Tier 3 · Lightweight",
        "recommended_target_zh": "从 1.5B 开始，按实时预算选择模型。",
        "recommended_target_en": "Start with 1.5B and check the live memory budget.",
    }


def run_squeeze_audit() -> dict[str, Any]:
    """Run a complete non-destructive Windows hardware squeeze audit."""
    cpu = probe_cpu()
    mem = probe_system_memory()
    gpu = probe_gpus()
    disks = probe_disks()
    thieves = scan_running_vram_thieves()

    dgpu = gpu.get("primary_dgpu")
    vram_total = int(dgpu["vram_total_mib"]) if dgpu else 0
    vram_used = int(dgpu["vram_used_mib"]) if dgpu else 0
    vram_free = int(dgpu["vram_free_mib"]) if dgpu else 0

    tier = classify_hardware_tier(vram_total, mem["total_ram_mib"], gpu["is_hybrid_dgpu_igpu"])

    findings: list[dict[str, Any]] = []
    score = 100
    reclaimable_vram_mib = 0

    unpinned_thieves = [t for t in thieves if not t["pinned_to_igpu"]]
    if dgpu and dgpu.get("vram_source") == "unknown":
        findings.append(dict(id="vram_unknown", severity="low",
                             title_zh="无法读取实时显存余量。", title_en="Live VRAM usage unavailable.",
                             action_zh="向导将按 CPU 估算。", action_en="The wizard will use the CPU."))
    elif gpu["is_hybrid_dgpu_igpu"] and vram_used > 1250:
        est_reclaim = max(300, min(1600, vram_used - 950))
        reclaimable_vram_mib += est_reclaim
        score -= 22
        findings.append(
            {
                "id": "igpu_offload",
                "severity": "high",
                "title_zh": f"独显已占用 {vram_used} MiB，可尝试将桌面应用切换到核显",
                "title_en": f"Dedicated VRAM in use: {vram_used} MiB. Consider moving desktop apps to the iGPU.",
                "action_zh": "可选操作。请重新启动所选应用，再检查实际显存余量。",
                "action_en": "Select desktop apps on the right and click 'Apply iGPU Binding' so dGPU VRAM stays dedicated to LLM attention & KV cache.",
            }
        )
    elif gpu["is_hybrid_dgpu_igpu"] and unpinned_thieves:
        est_reclaim = min(800, len(unpinned_thieves) * 180)
        reclaimable_vram_mib += est_reclaim
        score -= 10
        names = ", ".join(t["label"] for t in unpinned_thieves[:4])
        findings.append(
            {
                "id": "igpu_unpinned_apps",
                "severity": "medium",
                "title_zh": f"发现 {len(unpinned_thieves)} 款常驻应用（{names}）尚未固定到核显",
                "title_en": f"{len(unpinned_thieves)} running desktop apps ({names}) are not pinned to iGPU yet",
                "action_zh": "可在右侧图形面板一键勾选绑定到节能核显（自动备份原始注册表，随时一键还原）。",
                "action_en": "Pin selected apps to Power-Saving iGPU directly from the right panel (with 1-click rollback backup).",
            }
        )
    elif gpu["is_hybrid_dgpu_igpu"]:
        findings.append(
            {
                "id": "igpu_healthy",
                "severity": "ok",
                "title_zh": f"核显分流状态极佳（独显当前仅占用 {vram_used} MiB，净空率 {round(vram_free / max(1, vram_total) * 100)}%）",
                "title_en": f"Excellent dGPU headroom ({vram_used} MiB used, {round(vram_free / max(1, vram_total) * 100)}% free)",
                "action_zh": "独显余量充足，可直接开启高驻留 KV Cache 与 MTP 投机解码。",
                "action_en": "Clean dGPU VRAM budget ready for high-context KV cache & speculative decoding.",
            }
        )

    commit = mem["avail_commit_mib"]
    if commit < 3072:
        score -= 25
        findings.append(dict(
            id="commit_tight", severity="high",
            title_zh=f"系统提交余量偏低，当前可用 {commit} MiB。",
            title_en=f"Low system commit headroom ({commit} MiB).",
            action_zh="请关闭不需要的程序后重新检测，优先选择轻量模型。",
            action_en="Close unused apps, refresh and choose a smaller model.",
        ))
    else:
        findings.append(dict(
            id="commit_healthy", severity="ok",
            title_zh=f"系统提交余量 {commit / 1024:.1f} GiB。",
            title_en=f"Available commit: {commit / 1024:.1f} GiB.",
            action_zh="请根据实时内存余量选择方案，启动时还会再次检查。",
            action_en="Choose a plan according to available memory. Launch checks it again.",
        ))

    return {
        "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "squeeze_score": max(20, min(100, score)),
        "reclaimable_vram_mib": reclaimable_vram_mib,
        "projected_clean_vram_mib": min(max(0, vram_total - 850), vram_free + reclaimable_vram_mib),
        "tier": tier,
        "cpu": cpu,
        "memory": mem,
        "gpu": gpu,
        "disks": disks,
        "vram_thieves": thieves,
        "has_igpu_backup": False,
        "findings": findings,
    }


def export_igpu_offload_scripts(output_dir: Path, thieves: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Generate inspectable PowerShell apply & rollback scripts for iGPU pinning."""
    output_dir.mkdir(parents=True, exist_ok=True)
    if thieves is None:
        thieves = scan_running_vram_thieves()

    current_prefs = read_windows_gpu_preferences()
    backup_path = output_dir / "script_gpu_preferences_backup.json"
    backup_path.write_text(
        json.dumps(
            {
                "backed_up_at": dt.datetime.now().isoformat(timespec="seconds"),
                "registry_key": f"HKCU\\{DIRECTX_GPU_PREFS_KEY}",
                "values": current_prefs,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    def literal(value: str) -> str:
        return "'" + value.replace("'", "''") + "'"

    apply_lines = [
        "# LowSpecLLM - Pin Desktop Browsers & Electron Apps to Power-Saving iGPU (GpuPreference=1)",
        "# Scope: Current User Only (HKCU) - No Administrator privileges required.",
        f'$regPath = "HKCU:\\{DIRECTX_GPU_PREFS_KEY}"',
        "if (-not (Test-Path $regPath)) { New-Item -Path $regPath -Force | Out-Null }",
    ]
    targets = [t for t in thieves if t.get("path")]
    for item in targets:
        escaped_path = literal(item["path"])
        apply_lines.append(
            f'Set-ItemProperty -Path $regPath -Name {escaped_path} -Value "GpuPreference=1;"'
        )
    apply_lines.append(
        'Write-Host "[LowSpecLLM] Applied iGPU power-saving preference to desktop apps. Restart those apps to reclaim dGPU VRAM." -ForegroundColor Green'
    )

    apply_script = output_dir / "apply_igpu_offload.ps1"
    apply_script.write_text("\r\n".join(apply_lines) + "\r\n", encoding="utf-8-sig")

    restore_lines = [
        "# LowSpecLLM - Restore Original DirectX UserGpuPreferences Backup",
        f'$regPath = "HKCU:\\{DIRECTX_GPU_PREFS_KEY}"',
    ]
    for item in targets:
        p = item["path"]
        escaped_path = literal(p)
        if p in current_prefs:
            orig_val = literal(current_prefs[p])
            restore_lines.append(
                f'Set-ItemProperty -Path $regPath -Name {escaped_path} -Value {orig_val}'
            )
        else:
            restore_lines.append(
                f'Remove-ItemProperty -Path $regPath -Name {escaped_path} -ErrorAction SilentlyContinue'
            )
    restore_lines.append(
        'Write-Host "[LowSpecLLM] Restored original GPU preferences from backup." -ForegroundColor Cyan'
    )
    restore_script = output_dir / "restore_igpu_offload.ps1"
    restore_script.write_text("\r\n".join(restore_lines) + "\r\n", encoding="utf-8-sig")

    return {
        "target_count": len(targets),
        "targets": [t["label"] for t in targets],
        "backup_file": str(backup_path),
        "apply_script": str(apply_script),
        "restore_script": str(restore_script),
    }


def open_native_file_dialog(mode: str = "gguf", initial_dir: str = "") -> str:
    """Invoke a native Windows File/Folder Explorer dialog via PowerShell STA thread."""
    if os.name != "nt":
        return ""
    init_escaped = (initial_dir or "").replace("'", "''")
    if mode == "folder":
        ps = (
            "Add-Type -AssemblyName System.Windows.Forms; "
            "$dlg = New-Object System.Windows.Forms.FolderBrowserDialog; "
            "$dlg.Description = '选择 GGUF 模型所在目录 / Select GGUF Models Folder'; "
            + (f"if (Test-Path '{init_escaped}') {{ $dlg.SelectedPath = '{init_escaped}' }}; " if init_escaped else "")
            + "if ($dlg.ShowDialog() -eq 'OK') { Write-Output $dlg.SelectedPath }"
        )
    elif mode == "exe":
        ps = (
            "Add-Type -AssemblyName System.Windows.Forms; "
            "$dlg = New-Object System.Windows.Forms.OpenFileDialog; "
            "$dlg.Title = '选择推理引擎程序 (strata.exe / llama-server.exe)'; "
            "$dlg.Filter = 'Executable (*.exe)|*.exe|All Files (*.*)|*.*'; "
            + (f"if (Test-Path '{init_escaped}') {{ $dlg.InitialDirectory = '{init_escaped}' }}; " if init_escaped else "")
            + "if ($dlg.ShowDialog() -eq 'OK') { Write-Output $dlg.FileName }"
        )
    else:
        ps = (
            "Add-Type -AssemblyName System.Windows.Forms; "
            "$dlg = New-Object System.Windows.Forms.OpenFileDialog; "
            "$dlg.Title = '选择本地 GGUF 大模型权重文件 (.gguf)'; "
            "$dlg.Filter = 'GGUF Model (*.gguf)|*.gguf|All Files (*.*)|*.*'; "
            + (f"if (Test-Path '{init_escaped}') {{ $dlg.InitialDirectory = '{init_escaped}' }}; " if init_escaped else "")
            + "if ($dlg.ShowDialog() -eq 'OK') { Write-Output $dlg.FileName }"
        )
    rc, out = _run_cmd(["powershell", "-NoProfile", "-STA", "-Command", ps], timeout=120.0)
    return out.splitlines()[-1].strip() if (rc == 0 and out) else ""


if platform.system() == "Darwin":
    from .macos import (native_arch, open_native_file_dialog, probe_cpu, probe_fast_telemetry,
                        probe_gpus, probe_system_memory, run_squeeze_audit)
