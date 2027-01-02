"""Local, deterministic plan selection. No downloads, process launches or giant file reads during discovery."""
from __future__ import annotations

import math
import platform
from pathlib import Path
import re
import subprocess

from .discovery import compile_scenario_plan


# (display title, scenario, decoder layers, KV heads, head dimension, preferred context).
# Geometry from the respective Qwen config.json. Always inspect the real GGUF again before launch.
_SHAPES = {
    "qwen05": ("即刻体验", "eco", 24, 2, 64, 4096),
    "qwen15": ("轻量日常", "fast", 28, 2, 128, 8192),
    "qwen4": ("均衡助手", "fast", 36, 8, 128, 8192),
    "qwen8": ("进阶创作", "productivity", 36, 8, 128, 8192),
    "qwen14": ("深度任务", "productivity", 40, 8, 128, 8192),
}


def _device_name(text):
    # The branding symbols and spaces can differ between DXGI, nvidia-smi and Vulkan.
    return re.sub(r"\(tm\)|\(r\)|[™®\s]", "", text.casefold())


def match_vulkan(audit: dict, exe_path: str | Path) -> dict:
    """Run only after caller verifies the engine. Never assume DXGI index == Vulkan index."""
    gpu = audit.get("gpu") or {}
    primary = gpu.get("primary_dgpu") or {}
    if not _usable_gpu(primary):
        raise ValueError("当前没有可用的独显余量，请改用 CPU。")
    try:
        probe = subprocess.run([str(exe_path), "--list-devices"], stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, timeout=12, encoding="utf-8", errors="replace",
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ValueError("无法检测 Vulkan 设备，请改用 CPU。") from exc
    matches = []
    for line in probe.stdout.splitlines():
        m = re.fullmatch(r"\s*(Vulkan\d+):\s*(.+?)\s+\((\d+) MiB, (\d+) MiB free\)\s*", line)
        if m and _device_name(m[2]) == _device_name(primary["name"]):
            matches.append(m)
    if probe.returncode or len(matches) != 1:
        raise ValueError("无法唯一匹配 Vulkan 独显，请更新显卡驱动或改用 CPU。")
    device, _, total, free = matches[0].groups()
    card = dict(primary, llama_device=device,
                vram_total_mib=min(int(total), primary["vram_total_mib"]),
                vram_free_mib=min(int(free), int(total), primary["vram_free_mib"]))
    if not _usable_gpu(card):
        raise ValueError("引擎检测到独显余量偏低，请改用 CPU。")
    return dict(audit, gpu=dict(gpu, primary_dgpu=card))


def _usable_gpu(card):
    return (not card.get("integrated") and card.get("name")
            and card.get("vram_source") in ("dxgi+pdh", "nvidia-smi")
            and min(card.get("vram_total_mib") or 0, card.get("vram_free_mib") or 0) >= 2048)


def _model(key, item):
    _, _, layers, heads, dimension, _ = _SHAPES[key]
    return dict(name=item["name"], total_weight_mib=math.ceil(item["size"] / 1048576),
                is_moe=False, block_count=layers, head_count_kv=heads, key_length=dimension,
                value_length=dimension, native_context_length=32768)


def recommend(audit: dict, root: Path, settings: dict | None = None) -> list[dict]:
    """Rank the catalog using live free memory and target-volume space, with explicit failure reasons."""
    from .engine_assets import platform_engine
    from .catalog import CATALOG
    from .starter import install_info

    memory = audit.get("memory") or {}
    cpu = audit.get("cpu") or {}
    gpu = audit.get("gpu") or {}
    primary = gpu.get("primary_dgpu") or {}
    total = int(memory.get("total_ram_mib") or 0)
    free = int(memory.get("avail_ram_mib") or 0)
    commit = int(memory.get("avail_commit_mib") or 0)
    cores = int(cpu.get("physical_cores") or 1)
    settings = settings or {}
    automatic = settings.get("engine_preference") != "cpu"
    limit = settings.get("context_limit", 0)
    model_dir = Path(settings["model_dir"]) if settings.get("model_dir") else None
    no_gpu = dict(audit, gpu=dict(gpu, primary_dgpu=None))
    arch = str(cpu.get("architecture") or platform.machine()).lower()
    system = str(audit.get("os") or platform.system()).lower()

    native = platform_engine(system, arch)
    gpu_ok = native == "cpu" and automatic and _usable_gpu(primary)
    apple = native == "mac-arm64"
    metal = apple and automatic and gpu.get("metal_available", True)
    # Avoid recommending a huge CPU-bound download just because the RAM is available.
    usable_vram = primary["vram_free_mib"] if gpu_ok else 0
    if metal and free >= 15000 and total >= 23500:
        preferred = "qwen14"
    elif metal and free >= 8600:
        preferred = "qwen8"
    elif usable_vram >= 12000 and total >= 15000:
        preferred = "qwen14"
    elif (usable_vram >= 6400 and total >= 11000) or (cores >= 12 and free >= 16000):
        preferred = "qwen8"
    elif usable_vram >= 3600 or (cores >= 4 and free >= 5600):
        preferred = "qwen4"
    elif cores >= 2 and free >= 2900:
        preferred = "qwen15"
    else:
        preferred = "qwen05"

    plans = []
    for key, item in CATALOG.items():
        title, scenario, *_, context = _SHAPES[key]
        model = _model(key, item)
        # Keep one independent CPU path even when the graphics driver is unusable.
        use_gpu = bool(gpu_ok and key != "qwen05")
        engine = "vulkan" if use_gpu else ("metal" if metal and key != "qwen05" else "cpu")
        profile = "vulkan" if use_gpu else (native or "cpu")
        if total <= 8192 or free < 4096:
            context = min(context, 4096)
        if limit in (2048, 4096, 8192):
            context = min(context, limit)
        plan = compile_scenario_plan(scenario, model, audit if use_gpu else no_gpu,
                                     "llama.cpp", context_limit=context)
        sim = plan["simulation"]
        ctx = sim["context_tokens"]
        info = install_info(root, profile, key, model_dir=model_dir)
        remaining, required = info["download_bytes"], info["required_bytes"]
        failure = ""
        if not native:
            failure = "当前系统或处理器没有匹配的内置引擎。请连接已有本机服务。"
        elif audit.get("engine_error"):
            failure = audit["engine_error"]
        elif info["space_error"]:
            failure = info["space_error"]
        elif not free or not commit:
            failure = "未检测到可用内存或系统提交余量，请关闭其他程序后重试。"
        elif plan["tier_mode"] == "overflow":
            need = sim["host_memory_budget"]["allocated_host_ram_mib"]
            if commit < need + 1536:
                failure = "系统提交余量不足，请关闭其他程序或换小模型。"
            else:
                failure = "可用内存偏低，建议关闭大程序，或改选更小的模型。"
        elif not total:
            failure = "无法确认系统内存容量，请重新检测。"

        if info["installed"]:
            reason = "本机已备齐文件，校验后可离线启动。"
        elif engine == "metal":
            reason = f"Apple 统一内存可用 {free/1024:.1f} GiB，优先使用 Metal，显存不重复计算。"
        elif native == "win-arm64":
            reason = "使用 Windows ARM64 原生 CPU 引擎，无需独显。"
        elif native == "mac-x64":
            reason = "Intel Mac 使用 x86_64 CPU 引擎。"
        elif use_gpu:
            reason = (f"独显可用 {usable_vram / 1024:.1f} GiB，"
                      + ("预计模型可全部放入显存。" if plan["tier_mode"] == "full_gpu"
                         else "模型由独显与内存分担。"))
        elif key == "qwen05":
            reason = "下载最少，使用 CPU 即可开始对话。"
        elif gpu.get("igpus") and not primary:
            reason = "核显与系统共用内存，使用 CPU 避免重复计算容量。"
        else:
            reason = f"可用内存 {free / 1024:.1f} GiB，使用 CPU，无需独显。"
        plans.append(dict(id=key, name=item["name"], title=title, benefit=item["benefit"],
                          tradeoff=item["tradeoff"], engine=engine, runtime_profile=profile, scenario_id=scenario,
                          context_tokens=ctx, download_bytes=remaining, required_bytes=required,
                          installed=bool(info["installed"]), model_present=bool(info["model_present"]),
                          available=not failure, reason=failure or reason,
                          recommended=False, source=item["source"], license=item["license"]))
    order = list(_SHAPES)
    target = order.index(preferred)
    plans.sort(key=lambda p: (not p["available"], not p["installed"],
                              order.index(p["id"]) > target, abs(order.index(p["id"]) - target)))
    if plans and plans[0]["available"]:
        plans[0]["recommended"] = True
    return plans

def configure_mac_backend(plan: dict, backend: str, *, probe: bool = True):
    """Choose compute after budgeting against one shared pool of physical memory."""
    if plan["tier_mode"] == "overflow":
        return
    args = plan["argv"]
    # On macOS 15.3 arm64 the same Q4_K_M prompt produced repeated 8s at
    # ubatch >= 32 but correct answers at 1, 8 and 16. Limit prefill only,
    # keeping the context, logical batch and newer Mac defaults unchanged.
    if "-ub" in args:
        from .macos import native_arch
        major = platform.mac_ver()[0].split(".")[0]
        if major.isdigit() and int(major) < 26 and native_arch() == "arm64":
            idx = args.index("-ub") + 1
            args[idx] = str(min(int(args[idx]), 16))
    if backend == "cpu":
        args[args.index("-ngl") + 1] = "0"
        args.extend(["--device", "none"])
        return
    if backend != "metal":
        raise ValueError("不支持的 Mac 引擎。")
    if probe:
        result = subprocess.run([args[0], "--list-devices"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                timeout=12, encoding="utf-8", errors="replace")
        devices = re.findall(r"(?im)^\s*((?:Metal|MTL)\d*)\s*:", result.stdout)
        if result.returncode or len(devices) != 1:
            raise ValueError("未检测到可用的 Metal 设备，改用 CPU。")
        args.extend(["--device", devices[0]])
    args[args.index("-ngl") + 1] = "99"
    plan["simulation"]["tier_mode"] = plan["tier_mode"] = "metal_shared"
    plan["simulation"]["estimated_decode_speed"] = "Metal 模式，速度待测"
