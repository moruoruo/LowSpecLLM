"""Zero-configuration local asset discovery & plain-language scenario presets.

Eliminates manual file-path hunting and technical parameter guesswork for everyday users:
1. Fast (<1.2s) shallow scan of common directories across mounted drives to auto-find
   installed inference engines (strata.exe, llama-server.exe) and .gguf models.
2. Parallel localhost port probe (8180, 8080, 1234, 11434) to auto-detect any local
   LLM engine that is ALREADY running so users can chat immediately with zero setup.
3. Plain-language 3-mode Scenario Resolver ('fast', 'productivity', 'eco') that maps
   everyday user goals to optimal KV quantization, context window, and memory tiers.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import ctypes
import json
import os
from pathlib import Path
import re
import time
from typing import Any
import urllib.error
import urllib.request

from .runtime import local_open
from .autopilot import compile_launch_plan, format_commands
from .gguf_inspector import build_preset_model_profile, inspect_gguf_file, simulate_memory_budget

COMMON_LOCAL_LLM_PORTS: tuple[tuple[int, str], ...] = (
    (8180, "Strata / llama-server (8180)"),
    (8080, "llama-server 默认端口 (8080)"),
    (1234, "LM Studio 本地服务 (1234)"),
    (11434, "Ollama 本地服务 (11434)"),
)

SCENARIO_PROFILES: dict[str, dict[str, Any]] = {
    "fast": {
        "id": "fast",
        "title_zh": "🚀 日常极速问答模式",
        "title_en": "🚀 Everyday Fast Chat",
        "desc_zh": "响应最快、显存最宽松，适合日常问答、翻译与短代码编写（自动匹配 32K~64K 高速上下文）",
        "desc_en": "Fastest response & lowest VRAM pressure for daily Q&A, translation, and coding (32K-64K ctx).",
    },
    "productivity": {
        "id": "productivity",
        "title_zh": "📚 超长文档与多模态生产力模式（推荐）",
        "title_en": "📚 Long-Doc & Vision Productivity (Recommended)",
        "desc_zh": "按实时预算选择上下文，视觉支持取决于模型与引擎",
        "desc_en": "Uses the current memory budget to select a context size. Vision depends on the model and engine.",
    },
    "eco": {
        "id": "eco",
        "title_zh": "🛡 省内存后台共生模式",
        "title_en": "🛡 Eco Background Co-Existence",
        "desc_zh": "多留显存与内存给浏览器、办公软件或游戏，减少后台资源争用",
        "desc_en": "Reserves extra VRAM & RAM headroom so heavy desktop apps or games stay silky smooth.",
    },
}


def _fixed_drive_roots() -> list[Path]:
    roots: list[Path] = []
    if os.name == "nt":
        bitmask = ctypes.windll.kernel32.GetLogicalDrives()
        for idx in range(26):
            if bitmask & (1 << idx):
                letter = f"{chr(65 + idx)}:\\"
                if ctypes.windll.kernel32.GetDriveTypeW(ctypes.c_wchar_p(letter)) == 3:
                    roots.append(Path(letter))
    else:
        roots.append(Path.home())
    return roots


def _candidate_search_roots(extra_roots: list[Path] | None = None) -> list[Path]:
    """Build a safe, fast list of likely LLM directories without scanning OS system trees."""
    candidates: list[Path] = []
    if extra_roots:
        candidates.extend(extra_roots)

    home = Path.home()
    for sub in (
        home / ".lmstudio" / "models",
        home / "Models",
        home / "models",
        home / "LLM",
        home / "Downloads",
    ):
        if sub.is_dir():
            candidates.append(sub)

    keywords = ("model", "llm", "ai", "gguf", "llama", "strata", "qwen", "deepseek", "部署")
    skip_Top = {
        "windows",
        "program files",
        "program files (x86)",
        "programdata",
        "$recycle.bin",
        "system volume information",
        "perflogs",
        "recovery",
        "appdata",
        "node_modules",
    }

    for drive in _fixed_drive_roots():
        try:
            for child in drive.iterdir():
                if not child.is_dir():
                    continue
                cname = child.name.lower()
                if cname in skip_Top or cname.startswith("."):
                    continue
                if any(kw in cname for kw in keywords):
                    candidates.append(child)
        except OSError:
            continue

    # Deduplicate while preserving order
    seen: set[str] = set()
    unique: list[Path] = []
    for c in candidates:
        try:
            key = str(c.resolve()).lower()
        except OSError:
            key = str(c).lower()
        if key not in seen:
            seen.add(key)
            unique.append(c)
    return unique


def auto_discover_local_assets(
    project_root: Path | None = None,
    extra_roots: list[Path] | None = None,
    time_budget_sec: float = 1.5,
) -> dict[str, Any]:
    """Quickly discover local .gguf models and strata.exe / llama-server.exe binaries."""
    deadline = time.monotonic() + time_budget_sec
    extras: list[Path] = list(extra_roots or [])
    if project_root:
        for sub in (project_root / "models", project_root / "runtime", project_root):
            if sub.is_dir():
                extras.append(sub)

    roots = _candidate_search_roots(extras)
    found_ggufs: list[dict[str, Any]] = []
    found_engines: list[dict[str, str]] = []
    seen_files: set[str] = set()

    def _walk_bounded(folder: Path, depth: int) -> None:
        if depth > 3 or time.monotonic() > deadline:
            return
        try:
            entries = list(folder.iterdir())
        except OSError:
            return

        for entry in entries:
            if time.monotonic() > deadline:
                return
            ename = entry.name.lower()
            if entry.is_dir():
                if ename in {".git", "__pycache__", "node_modules", ".venv", "venv", "agent-data", ".local"}:
                    continue
                _walk_bounded(entry, depth + 1)
            elif entry.is_file():
                fkey = str(entry).lower()
                if fkey in seen_files:
                    continue
                if ename in ("strata.exe", "llama-server.exe", "llama-server"):
                    seen_files.add(fkey)
                    etype = "strata" if "strata" in ename else "llama.cpp"
                    found_engines.append(
                        {
                            "engine": etype,
                            "name": f"{entry.name} ({entry.parent.name})",
                            "path": str(entry),
                        }
                    )
                elif ename.endswith(".gguf"):
                    if "mmproj" in ename or "mtp-rt" in ename or "draft" in ename:
                        continue
                    m = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", ename)
                    if m and m.group(1) != "00001":
                        continue
                    seen_files.add(fkey)
                    try:
                        info = inspect_gguf_file(entry)
                        found_ggufs.append(info)
                    except Exception:
                        continue

    for r in roots:
        _walk_bounded(r, 0)

    # Prefer standard llama.cpp, then sort the model list by size.
    found_engines.sort(key=lambda e: (0 if e["engine"] == "llama.cpp" else 1, e["path"]))
    found_ggufs.sort(key=lambda m: (-int(m.get("total_weight_mib") or 0), str(m.get("name") or "")))

    return {
        "scanned_roots_count": len(roots),
        "engines": found_engines,
        "models": found_ggufs,
    }


def _probe_single_port(port: int, label: str) -> dict[str, Any] | None:
    base = f"http://127.0.0.1:{port}"
    for suffix in ("/health", "/v1/models", "/api/tags"):
        try:
            req = urllib.request.Request(base + suffix, method="GET")
            with local_open(req, timeout=0.35) as resp:
                if 200 <= resp.status < 300:
                    raw = resp.read(4096).decode("utf-8", errors="replace")
                    model_hint = ""
                    if suffix == "/v1/models":
                        try:
                            obj = json.loads(raw)
                            data = obj.get("data") or []
                            if data and isinstance(data[0], dict):
                                model_hint = str(data[0].get("id") or "")
                        except Exception:
                            pass
                    return {
                        "port": port,
                        "url": base,
                        "label": label,
                        "model_hint": model_hint,
                        "online": True,
                    }
        except urllib.error.HTTPError as exc:
            exc.close()
        except Exception:
            continue
    return None


def detect_active_local_endpoints(exclude_port: int = 8090) -> list[dict[str, Any]]:
    """Detect already-running local LLM inference servers on standard localhost ports."""
    targets = [(p, lbl) for p, lbl in COMMON_LOCAL_LLM_PORTS if p != exclude_port]
    active: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=len(targets)) as pool:
        futs = [pool.submit(_probe_single_port, p, lbl) for p, lbl in targets]
        for f in futs:
            res = f.result()
            if res:
                active.append(res)
    return active


def evaluate_model_fit_badge(model: dict[str, Any], hardware: dict[str, Any]) -> dict[str, str]:
    """Return a plain-Chinese traffic-light badge telling a beginner if this model fits their PC."""
    sim = simulate_memory_budget(
        model=model,
        hardware=hardware,
        context_tokens=min(65536, model.get("native_context_length", 65536)),
        kv_quant="q4_0",
        offload_vision_to_cpu=True,
        speculative_mtp=True,
    )
    st = sim["status"]
    if st == "optimal":
        return {
            "level": "great",
            "badge_zh": "🟢 极佳适配 · 流畅运行",
            "badge_en": "🟢 Great Fit · Smooth",
            "speed": sim["estimated_decode_speed"],
        }
    if st in ("commit_constrained", "partial_slowdown"):
        return {
            "level": "ok",
            "badge_zh": "🟡 可以运行 · 建议省内存模式",
            "badge_en": "🟡 Playable · Eco Recommended",
            "speed": sim["estimated_decode_speed"],
        }
    return {
        "level": "tight",
        "badge_zh": "🔴 显存/内存不足 · 建议先腾显存或换小模型",
        "badge_en": "🔴 Too Heavy · Free VRAM or Pick Smaller",
        "speed": sim["estimated_decode_speed"],
    }


def compile_scenario_plan(
    scenario_id: str,
    model: dict[str, Any] | None,
    hardware: dict[str, Any],
    engine: str = "strata",
    model_path: str = "",
    engine_binary_path: str = "",
    backend_port: int = 8180,
    context_limit: int | None = None,
) -> dict[str, Any]:
    """Translate a simple 1-click user scenario ('fast' | 'productivity' | 'eco')
    into a fully calibrated launch plan without exposing esoteric flags.
    """
    if model is None:
        model = build_preset_model_profile("qwen4-35b-a3b-iq4xs")

    dgpu = (hardware.get("gpu") or {}).get("primary_dgpu") or {}
    vram_total = int(dgpu.get("vram_total_mib") or 0)
    native_ctx = int(model.get("native_context_length") or 131072)

    sc = scenario_id if scenario_id in SCENARIO_PROFILES else "productivity"
    target = {"fast": 65536 if vram_total >= 7500 else 32768, "eco": 32768, "productivity": 524288}[sc]
    limited = (model.get("sizing_source") == "strata_converted_estimate"
               and hardware["memory"]["total_ram_mib"] <= 34000 and target > 131072)
    if limited:
        target = 131072
    if context_limit is not None:
        if type(context_limit) is not int or context_limit < 1:
            raise ValueError("上下文上限必须是正整数。")
        target = min(target, context_limit)
    guided = engine == "llama.cpp" and context_limit is not None
    candidates = sorted({min(target, native_ctx, n) for n in
                         (524288, 262144, 131072, 65536, 32768, 16384, 8192, 4096, 2048)}, reverse=True)
    fallback = None
    for ctx in candidates:
        kv = "q4_0" if sc == "eco" else ("k8v4" if sc == "fast" and engine == "strata" else "auto")
        if guided:
            # Avoid mandatory Flash Attention and quantized KV on older drivers.
            kv = "f16"
        plan = compile_launch_plan(
            model=model, hardware=hardware, engine=engine, context_tokens=ctx,
            kv_quant=kv, backend_port=backend_port, model_path=model_path or str(model.get("path") or ""),
            engine_binary_path=engine_binary_path, offload_vision_to_cpu=True,
            speculative_mtp=not guided and sc != "eco",
        )
        if plan["simulation"]["status"] == "optimal" or (guided and plan["tier_mode"] != "overflow"):
            break
        if plan["tier_mode"] != "overflow" and fallback is None:
            fallback = plan
    else:
        plan = fallback or plan
    if limited:
        plan["context_note"] = "32 GiB 级主机的 Strata 向导上限为 128K，给长文预填充保留内存。"
    if engine == "llama.cpp" and model.get("architecture") == "qwen3":
        from .starter import MODELS
        selected = Path(model_path or model.get("path") or "").name.casefold()
        if any(selected == item.name.casefold() for item in MODELS.values()):
            plan["argv"].extend(["--reasoning", "off"])
            plan["powershell_command"], plan["llama_swap_yaml"] = format_commands(plan["argv"], model)
    plan["scenario"] = SCENARIO_PROFILES[sc]
    return plan
