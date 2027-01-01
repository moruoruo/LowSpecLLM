"""Read-only Darwin probes. Native code is loaded only on macOS.

Machine identity is static for a session. Memory is measured on every request.
The shared planner accepts Windows commit fields, so we supply one conservative
physical-memory budget there too, never a second pool or an estimate of swap.
"""
from __future__ import annotations

import ctypes as C
import datetime as dt
from functools import lru_cache
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import threading

_MIB = 1 << 20
_HOST_VM_INFO64 = 4  # XNU osfmk/mach/host_info.h
_DISPLAY_LOCK = threading.Lock()


@lru_cache(maxsize=1)
def _system():
    if sys.platform != "darwin":
        return None
    try:
        lib = C.CDLL("/usr/lib/libSystem.B.dylib")
        lib.sysctlbyname.argtypes = (C.c_char_p, C.c_void_p, C.POINTER(C.c_size_t),
                                     C.c_void_p, C.c_size_t)
        lib.sysctlbyname.restype = C.c_int
        return lib
    except (AttributeError, OSError):
        return None


@lru_cache(maxsize=16)
def _sysctl(name: str) -> bytes:
    """Only immutable, bounded-size values. No sysctl writes."""
    lib = _system()
    if lib is None:
        return b""
    buf = C.create_string_buffer(512)
    size = C.c_size_t(len(buf))
    if lib.sysctlbyname(name.encode("ascii"), buf, C.byref(size), None, 0) != 0:
        return b""
    return buf.raw[:size.value]


def _number(name: str) -> int:
    value = _sysctl(name)
    return int.from_bytes(value, "little") if len(value) in (4, 8) else 0


def native_arch() -> str:
    # https://developer.apple.com/documentation/apple-silicon/about-the-rosetta-translation-environment
    arch = platform.machine().lower()
    if arch in ("arm64", "aarch64") or _number("sysctl.proc_translated") == 1:
        return "arm64"
    return "x86_64" if arch in ("amd64", "x86_64") else arch


def probe_cpu() -> dict:
    arch = native_arch()
    name = _sysctl("machdep.cpu.brand_string").split(b"\0", 1)[0].decode("utf-8", "replace").strip()
    logical = _number("hw.logicalcpu") or os.cpu_count() or 1
    return dict(name=name or ("Apple Silicon" if arch == "arm64" else arch),
                architecture=arch, translated=_number("sysctl.proc_translated") == 1,
                physical_cores=_number("hw.physicalcpu") or 1, logical_threads=logical)


@lru_cache(maxsize=1)
def _host():
    """Retain a single host send right for this process, not one per poll."""
    lib = _system()
    if lib is None:
        return None
    try:
        lib.mach_host_self.argtypes = ()
        lib.mach_host_self.restype = C.c_uint32
        lib.host_page_size.argtypes = (C.c_uint32, C.POINTER(C.c_size_t))
        lib.host_page_size.restype = C.c_int
        lib.host_statistics64.argtypes = (C.c_uint32, C.c_int, C.c_void_p, C.POINTER(C.c_uint32))
        lib.host_statistics64.restype = C.c_int
        port = lib.mach_host_self()
        page = C.c_size_t()
        # The hardware page size can differ from the translated process's page size.
        if port and not lib.host_page_size(port, C.byref(page)) and page.value:
            return lib, port, page.value
    except (OSError, AttributeError):
        pass
    return None


def _mach_sample() -> tuple[int, int, int] | None:
    host = _host()
    if not host:
        return None
    lib, port, page = host
    # The first four fields in XNU vm_statistics64 are 32-bit page counts.
    # Leave room for new kernel revisions, keeping the full buffer 64-bit aligned.
    buf = (C.c_uint64 * 128)()
    count = C.c_uint32(C.sizeof(buf) // C.sizeof(C.c_uint32))
    if lib.host_statistics64(port, _HOST_VM_INFO64, buf, C.byref(count)) or count.value < 4:
        return None
    counters = C.cast(buf, C.POINTER(C.c_uint32))
    # XNU free_count already includes speculative_count.
    return page, counters[0], counters[2]


def _run(argv: list[str], timeout: int = 3) -> str:
    try:
        result = subprocess.run(argv, capture_output=True, timeout=timeout, check=False,
                                encoding="utf-8", errors="replace", env=dict(os.environ, LC_ALL="C"))
        return result.stdout if result.returncode == 0 else ""
    except (OSError, subprocess.TimeoutExpired):
        return ""


def _vm_stat_sample() -> tuple[int, int, int] | None:
    # vm_stat prints speculative pages separately from "Pages free".
    command = ["/usr/bin/vm_stat"]
    if _number("sysctl.proc_translated") == 1:
        command[:0] = ["/usr/bin/arch", "-arm64"]
    output = _run(command, 2)
    page = re.search(r"page size of (\d+) bytes", output)
    values = {k: int(n) for k, n in re.findall(r"^Pages (free|inactive|speculative):\s*(\d+)", output, re.M)}
    if page and "free" in values and "inactive" in values:
        return int(page[1]), values["free"] + values.get("speculative", 0), values["inactive"]
    return None


def probe_system_memory() -> dict:
    total = _number("hw.memsize") // _MIB
    sample = _mach_sample()
    source = "host_statistics64"
    if sample is None:
        source = "vm_stat"
        sample = _vm_stat_sample()
    page, free, inactive = sample or (0, 0, 0)
    # Inactive pages are an estimate of reclaimable data, not guaranteed free
    # pages. Purgeable, file-backed and compressed pages may overlap these counts.
    available = min(total, (free + inactive) * page // _MIB)
    used = total - available
    return dict(total_ram_mib=total, avail_ram_mib=available, used_ram_mib=used,
                free_ram_mib=min(total, free * page // _MIB), memory_source=source if page else "unknown",
                commit_limit_mib=total, commit_used_mib=used, avail_commit_mib=available,
                commit_source="ram_estimate", commit_peak_mib=None, pagefile_allocated_mib=0,
                wddm_shared_ceiling_mib=0, safe_pagelocked_pool_mib=0)


@lru_cache(maxsize=1)
def _intel_adapters() -> tuple[tuple[str, str, bool], ...]:
    """Inventory only. Never use display capacity as allocatable VRAM."""
    raw = _run(["/usr/sbin/system_profiler", "SPDisplaysDataType", "-json", "-detailLevel", "mini"])
    try:
        devices = json.loads(raw).get("SPDisplaysDataType", [])
    except (ValueError, AttributeError):
        return ()
    rows = []
    for device in devices if isinstance(devices, list) else []:
        if not isinstance(device, dict):
            continue
        name = device.get("sppci_model") or device.get("_name")
        if not isinstance(name, str) or not name.strip():
            continue
        label = name.lower()
        vendor = ("Intel" if "intel" in label else "AMD" if "amd" in label or "radeon" in label
                  else "NVIDIA" if "nvidia" in label or "geforce" in label else "GPU")
        rows.append((name, vendor, vendor == "Intel" or device.get("sppci_bus") == "spdisplays_builtin"))
    return tuple(rows)


def probe_gpus(use_cached_igpu: bool = True) -> dict:
    unified = native_arch() == "arm64"
    if unified:
        devices = [(probe_cpu()["name"] + " · 统一内存", "Apple", True)]
    else:
        with _DISPLAY_LOCK:
            if not use_cached_igpu:
                _intel_adapters.cache_clear()
            devices = _intel_adapters()
    rows = [dict(index=str(i), name=name, vendor=vendor, integrated=integrated,
                 vram_total_mib=0, vram_used_mib=0, vram_free_mib=0, shared_used_mib=None,
                 vram_source="unknown", temperature_c=None, utilization_pct=None)
            for i, (name, vendor, integrated) in enumerate(devices)]
    return dict(unified_memory=unified, primary_dgpu=None, is_hybrid_dgpu_igpu=False,
                metal_available=unified and os.getenv("LOWSPECLLM_NO_METAL") != "1",
                igpus=[a for a in rows if a["integrated"]], dgpus=[a for a in rows if not a["integrated"]],
                compute_processes=[])


def probe_fast_telemetry() -> dict:
    mem = probe_system_memory()
    gpu = probe_gpus()
    return dict(timestamp=dt.datetime.now().strftime("%H:%M:%S"), adapters=gpu["igpus"] + gpu["dgpus"],
                unified_memory=gpu["unified_memory"], vram_source="unknown", vram_total_mib=0,
                vram_used_mib=0, vram_free_mib=0, gpu_temp_c=None, gpu_util_pct=None,
                ram_total_mib=mem["total_ram_mib"], ram_used_mib=mem["used_ram_mib"],
                ram_avail_mib=mem["avail_ram_mib"], memory_source=mem["memory_source"],
                commit_limit_mib=mem["commit_limit_mib"], commit_used_mib=mem["commit_used_mib"],
                commit_avail_mib=mem["avail_commit_mib"], commit_source=mem["commit_source"],
                safe_pagelocked_pool_mib=0, compute_processes=[])


def _engine_error(version: str, arch: str) -> str:
    """The pinned prebuilt Mac engines target 13.3 or later."""
    match = re.fullmatch(r"(\d+)\.(\d+)(?:\.\d+)*", version)
    if not match or (int(match[1]), int(match[2])) < (13, 3):
        return "内置引擎需要 macOS 13.3 或更高版本。请检查系统版本，或连接已有服务。"
    if arch == "x86_64":
        # Apple XNU bsd/kern/kern_mib.c, hw.optional.* feature flags.
        if _number("hw.optional.avx2_0") != 1 or _number("hw.optional.fma") != 1:
            return "Intel Mac 内置引擎需要 AVX2 和 FMA。未确认支持，请改用已有服务。"
    elif arch != "arm64":
        return "无法确认 Mac 处理器架构，请连接已有服务。"
    return ""


def run_squeeze_audit() -> dict:
    version = platform.mac_ver()[0] or ""
    cpu, memory, gpu = probe_cpu(), probe_system_memory(), probe_gpus()
    unified = gpu["unified_memory"]
    mode = "Apple Silicon · 统一内存" if unified else "Intel Mac · CPU"
    tip = ("CPU 与 GPU 共用内存，选择方案时只计算一次容量。" if unified
           else "使用 CPU 推理。独立显卡仅列入硬件信息，不计入可用内存。")
    note = "可用量包含估算可回收的非活跃页。内存紧张时请关闭其他应用或选择小模型。"
    if not memory["total_ram_mib"] or memory["memory_source"] == "unknown":
        note = "无法确认可用内存，请重新检测。"
    try:
        disk = shutil.disk_usage("/")
        disks = [dict(drive="/", total_gib=round(disk.total / 2**30, 1), free_gib=round(disk.free / 2**30, 1))]
    except OSError:
        disks = []
    tier = dict(tier_id="mac_arm64" if unified else "mac_intel", tier_name_zh=mode,
                tier_name_en="Apple Silicon" if unified else "Intel Mac", recommended_target_zh=tip,
                recommended_target_en="Use the available physical memory estimate only.")
    return dict(timestamp=dt.datetime.now().isoformat(timespec="seconds"),
                os="macOS " + (version or "unknown"), engine_error=_engine_error(version, cpu["architecture"]),
                cpu=cpu, memory=memory,
                gpu=gpu, tier=tier, disks=disks, squeeze_score=None, reclaimable_vram_mib=0,
                projected_clean_vram_mib=0, vram_thieves=[], has_igpu_backup=False,
                findings=[dict(id="mac_memory", severity="info" if memory["avail_ram_mib"] else "warning",
                               title_zh=mode, action_zh=tip + note, title_en=tier["tier_name_en"],
                               action_en=tier["recommended_target_en"])])


def open_native_file_dialog(mode: str = "gguf", initial_dir: str = "") -> str:
    """Only fixed AppleScript expressions are executable. Paths are passed as data."""
    commands = {
        "folder": 'choose folder with prompt "选择模型目录"',
        "exe": 'choose file with prompt "选择 llama-server 引擎"',
        "gguf": 'choose file with prompt "选择 GGUF 模型文件"',
    }
    if mode not in commands:
        return ""
    folder = Path(initial_dir)
    initial = str(folder) if folder.is_absolute() and folder.is_dir() else ""
    script = """on run argv
    set startFolder to path to home folder
    if item 1 of argv is not "" then set startFolder to (POSIX file (item 1 of argv)) as alias
    set selectedPath to (""" + commands[mode] + """ default location startFolder)
    return POSIX path of selectedPath
end run"""
    return _run(["/usr/bin/osascript", "-e", script, initial], 120).rstrip("\r\n")
