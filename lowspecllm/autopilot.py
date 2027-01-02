"""Dynamic Memory-Tier Autopilot & 0-VRAM Sidecar Process Orchestrator.

Evaluates live Windows VRAM, Physical RAM, and Commit Charge right at launch time
to compile optimal command lines, environment variables, and llama-swap configs
for llama.cpp, ik_llama.cpp, and Strata without OOM or silent SSD-thrashing cliffs.
"""

from __future__ import annotations

import os
import json
import re
from functools import wraps

from .runtime import local_open
from pathlib import Path
import subprocess
import threading
import time
import urllib.error
import urllib.request
from typing import Any

from .gguf_inspector import simulate_memory_budget
from .hardware import probe_cpu, probe_gpus, probe_system_memory


def compile_launch_plan(
    model: dict[str, Any],
    hardware: dict[str, Any] | None = None,
    engine: str = "llama.cpp",
    context_tokens: int = 131072,
    kv_quant: str = "auto",
    backend_port: int = 8180,
    model_path: str = "",
    engine_binary_path: str = "",
    offload_vision_to_cpu: bool = True,
    speculative_mtp: bool = True,
) -> dict[str, Any]:
    """Compile a live hardware-calibrated launch command & environment for Strata or llama.cpp."""
    if engine not in ("llama.cpp", "strata") or not 1 <= backend_port <= 65535:
        raise ValueError("无效的引擎或端口")
    if hardware is None:
        hardware = {
            "cpu": probe_cpu(),
            "memory": probe_system_memory(),
            "gpu": probe_gpus(),
        }

    # Auto-select KV quantization tier based on context depth & free VRAM
    if kv_quant == "auto":
        if context_tokens >= 262144:
            resolved_kv = "q4_0"
        elif context_tokens >= 131072:
            resolved_kv = "k8v4" if engine.lower() == "strata" else "q8_0"
        else:
            resolved_kv = "int8" if engine.lower() == "strata" else "q8_0"
    else:
        resolved_kv = kv_quant

    sim = simulate_memory_budget(
        engine=engine,
        model=model,
        hardware=hardware,
        context_tokens=context_tokens,
        kv_quant=resolved_kv,
        offload_vision_to_cpu=offload_vision_to_cpu,
        speculative_mtp=speculative_mtp,
    )

    cpu = hardware.get("cpu") or {}
    phys_cores = max(1, int(cpu.get("physical_cores") or 2))
    optimal_threads = max(2, phys_cores - 2) if phys_cores >= 8 else phys_cores

    vram_b = sim["vram_budget"]
    tier_mode = sim["tier_mode"]
    mpath = model_path or str(model.get("path") or r"models\your-model.gguf")

    env_vars: dict[str, str] = {}
    args: list[str] = []

    eng = engine.lower().strip()
    if eng == "strata":
        # HTTP requires a matching control server.
        if not model.get("control"):
            sim["warnings"].append("Strata 需要匹配的控制层和已转换的 pack，或连接本机已运行的服务。")
    else:
        # Standard llama.cpp / ik_llama.cpp
        exe = engine_binary_path or "llama-server.exe"
        ctk, ctv = ("q8_0", "q4_0") if resolved_kv == "k8v4" else (resolved_kv, resolved_kv)
        if ctk == "int8":
            ctk = ctv = "q8_0"

        compact = hardware.get("memory", {}).get("total_ram_mib", 0) <= 8192 or context_tokens <= 8192
        ubatch = 128 if compact else (256 if context_tokens >= 262144 and vram_b["total_dgpu_mib"] <= 8500 else 512)
        args = [
            exe,
            "-m",
            mpath,
            "--host",
            "127.0.0.1",
            "--port",
            str(backend_port),
            "-c",
            str(context_tokens),
            "-fa",
            "auto" if resolved_kv == "f16" else "on",
            "-ctk",
            ctk,
            "-ctv",
            ctv,
            "-b",
            "512" if compact else "2048",
            "-ub",
            str(ubatch),
            "-t",
            str(optimal_threads),
            "--jinja", "--parallel", "1",
        ]

        if tier_mode == "cpu":
            args.extend(["-ngl", "0"])
        elif model.get("is_moe"):
            args.extend(["-ngl", "99"])
            args.append("--cpu-moe")
            if sim["host_memory_budget"]["kv_cache_ram_offload_mib"]:
                args.append("--no-kv-offload")
            if tier_mode == "arena":
                args.extend(["--load-mode", "mlock"])
        else:
            # Dense layer split
            if tier_mode.startswith("partial_gpu_"):
                parts = tier_mode.split("_")
                ngl = parts[2] if len(parts) > 2 else "20"
            elif tier_mode == "full_gpu":
                ngl = "99"
            else:
                ngl = "0"
            args.extend(["-ngl", str(ngl)])

        device = ((hardware.get("gpu") or {}).get("primary_dgpu") or {}).get("llama_device")
        if device and re.fullmatch(r"Vulkan\d+", device):
            args.extend(["--device", "none" if tier_mode == "cpu" else device])

        if speculative_mtp:
            args.extend(["--spec-type", "ngram-mod", "--spec-draft-n-max", "16"])

        mmproj = model.get("companion_mmproj")
        if mmproj:
            args.extend(["--mmproj", str(mmproj)])
            if offload_vision_to_cpu:
                args.append("--no-mmproj-offload")

    # Format human-readable PowerShell one-liner & llama-swap YAML snippet
    powershell_command, llama_swap_yaml = format_commands(args, model)
    return {
        "engine": engine,
        "backend_port": backend_port,
        "vision_mode": ("cpu" if offload_vision_to_cpu else "gpu") if "--mmproj" in args else "disabled",
        "resolved_kv_quant": resolved_kv,
        "tier_mode": tier_mode,
        "optimal_threads": optimal_threads,
        "env": env_vars,
        "argv": args,
        "zero_vram_vision_sidecar_argv": [],  # compatibility, projector uses the same server
        "powershell_command": powershell_command,
        "llama_swap_yaml": llama_swap_yaml,
        "simulation": sim,
    }


def format_commands(args, model):
    if not args:
        return "需要 Strata 控制服务与转换后的模型。", ""
    def quote(token):
        return "'" + str(token).replace("'", "''") + "'"
    import shlex
    ps = shlex.join(args) if os.name != "nt" else "& " + " ".join(map(quote, args))
    slug = re.sub("[^a-z0-9-]", "-", str(model.get("name", "local")).lower())[:32]
    swap = list(args)
    if "--port" in swap:
        swap[swap.index("--port")+1] = "$" + "{PORT}"
    return ps, "models:\n  " + json.dumps(slug) + ":\n    cmd: " + json.dumps(subprocess.list2cmdline(swap), ensure_ascii=False)


def _serialized(method):
    @wraps(method)
    def run(self, *args, **kwargs):
        with self._lifecycle:
            return method(self, *args, **kwargs)
    return run


class BackendSupervisor:
    """Manages an optional local inference subprocess (llama-server or strata) cleanly."""

    def __init__(self) -> None:
        self._lifecycle = threading.RLock()
        self._close_job = None
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._active_plan: dict[str, Any] | None = None
        self._log_tail: list[str] = []
        self._started_at: float | None = None
        self.last_health = False

    def running(self):
        with self._lock:
            return self._proc is not None and self._proc.poll() is None

    def status(self, upstream_url: str) -> dict[str, Any]:
        with self._lock:
            running = self._proc is not None and self._proc.poll() is None
            pid = self._proc.pid if running and self._proc else None
            logs = list(self._log_tail[-40:])
            exit_code = self._proc.returncode if self._proc and not running else None
            plan = self._active_plan
            uptime_s = round(time.time() - self._started_at, 1) if running and self._started_at else 0.0

        upstream_healthy = False
        try:
            req = urllib.request.Request(f"{upstream_url.rstrip('/')}/health", method="GET")
            with local_open(req, timeout=1.2) as resp:
                upstream_healthy = 200 <= resp.status < 300
        except urllib.error.HTTPError as exc:
            exc.close()
        except Exception:
            upstream_healthy = False

        self.last_health = upstream_healthy
        return {
            "managed_process_running": running,
            "pid": pid,
            "exit_code": exit_code,
            "uptime_seconds": uptime_s,
            "upstream_url": upstream_url,
            "upstream_healthy": upstream_healthy,
            "active_tier": plan.get("tier_mode") if plan and running else None,
            "idle_seconds": plan.get("idle_seconds", 0) if plan and running else 0,
            "log_tail": logs,
        }

    @_serialized
    def start(self, plan: dict[str, Any]) -> dict[str, Any]:
        argv = plan.get("argv") or []
        if not argv:
            raise ValueError("Empty launch argv")
        exe_path = Path(argv[0])
        if not exe_path.is_file():
            import shutil

            if not shutil.which(argv[0]):
                raise FileNotFoundError(
                    f"Inference engine binary not found: {argv[0]}. Set the exact path to llama-server.exe or strata.exe."
                )

        self.stop()
        env = os.environ.copy()
        for k, v in (plan.get("env") or {}).items():
            env[str(k)] = str(v)

        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        with self._lock:
            self._log_tail.clear()
            self._proc = subprocess.Popen(
                argv,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
                cwd=plan.get("cwd"),
                creationflags=creationflags,
            )
            if os.name == "nt":
                from .jobs import own_process
                try:
                    self._close_job = own_process(self._proc)
                except OSError:
                    self._proc.terminate()
                    self._proc.wait(timeout=3)
                    self._proc.stdout.close()
                    self._proc = None
                    raise
            self._active_plan = plan
            self._started_at = time.time()
            proc = self._proc

        def _reader() -> None:
            assert proc.stdout is not None
            for line in proc.stdout:
                with self._lock:
                    if proc is not self._proc:
                        return
                    self._log_tail.append(line.rstrip("\r\n")[-4096:])
                    if len(self._log_tail) > 200:
                        self._log_tail = self._log_tail[-200:]

        threading.Thread(target=_reader, daemon=True).start()
        return {"started": True, "pid": proc.pid, "tier_mode": plan.get("tier_mode")}

    @_serialized
    def stop(self) -> dict[str, Any]:
        with self._lock:
            proc = self._proc
            self._proc = None
            self._active_plan = None
            self._started_at = None
        running = proc is not None and proc.poll() is None
        if self._close_job is not None:
            self._close_job()
            self._close_job = None
        elif running:
            proc.terminate()
        if running:
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2.0)
            if proc.stdout:
                try:
                    proc.stdout.close()
                except Exception:
                    pass
            return {"stopped": True, "pid": proc.pid}
        if proc and proc.stdout:
            try:
                proc.stdout.close()
            except Exception:
                pass
        return {"stopped": False}
