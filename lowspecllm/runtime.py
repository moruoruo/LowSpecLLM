"""Local transport, engine compatibility and pressure admission control."""
from __future__ import annotations

import os
from pathlib import Path
import socket
import subprocess
import threading
import urllib.parse
import urllib.request

from .hardware import probe_fast_telemetry


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


_local = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())


def local_url(value: str, exclude_port: int | None = None) -> str:
    u = urllib.parse.urlsplit(value)
    if (u.scheme not in ("http", "https") or u.hostname not in ("localhost", "127.0.0.1", "::1")
            or u.username is not None or u.password is not None or u.query or u.fragment
            or u.path.strip("/") or not u.port or u.port == exclude_port):
        raise ValueError("请指定其他端口上的本机推理服务，例如 http://127.0.0.1:8180")
    return f"{u.scheme}://{u.netloc}"


def local_open(request, timeout):
    return _local.open(request, timeout=timeout)


def check_port(port: int):
    if not 1 <= port <= 65535:
        raise ValueError("无效的端口号")
    with socket.socket() as sock:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        try:
            sock.bind(("127.0.0.1", port))
        except OSError as exc:
            raise ValueError(f"端口 {port} 已被占用，请连接现有服务或更改后端端口。") from exc


def validate_files(engine: str, path: str):
    exe, gguf = Path(engine), Path(path)
    for p in (exe, gguf):
        if not p.is_absolute() or str(p).startswith(("\\\\", "//")) or not p.is_file():
            raise ValueError(f"需要本地已存在的绝对路径 {p}")
    if exe.name.lower() not in ("llama-server.exe", "llama-server", "strata.exe") or gguf.suffix.lower() != ".gguf":
        raise ValueError("请选择 llama-server 或 strata.exe 和本机 GGUF 文件。")
    if os.name == "nt" and exe.suffix.lower() != ".exe":
        raise ValueError("Windows 需要 .exe 引擎")


def engine_help(executable):
    """Check that this native build loads on the actual CPU and OS."""
    proc = subprocess.run([str(executable), "--help"], encoding="utf-8", errors="replace", timeout=12,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if (proc.returncode & 0xffffffff) == 0xC0000135:
        from .engine_assets import native_engine
        arch = "arm64" if native_engine() == "win-arm64" else "x64"
        raise ValueError(f"缺少运行库，请安装微软 Visual C++ {arch} 后重试 → https://aka.ms/vc14/vc_redist.{arch}.exe")
    if proc.returncode == -4 or (proc.returncode & 0xffffffff) == 0xC000001D:
        raise ValueError("处理器不支持此引擎所需指令，请指定兼容的 llama-server 或连接本机已有服务。")
    help_text = proc.stdout
    if proc.returncode or "--host" not in help_text or "--port" not in help_text:
        raise ValueError("无法读取 llama-server 参数，请检查架构、版本和运行库。")
    return help_text


def adapt_llama(plan: dict, idle_seconds: int):
    """Probe the operator-selected executable immediately before launching."""
    args = plan["argv"]
    help_text = engine_help(args[0])
    for arg in ("--cpu-moe", "--no-kv-offload", "--no-mmproj-offload"):
        if arg in args and arg not in help_text:
            raise ValueError(f"当前引擎缺少 {arg}。请选择兼容构建。")
    if "--load-mode" in args and "--load-mode" not in help_text:
        i = args.index("--load-mode")
        args[i:i+2] = ["--mlock"] if "--mlock" in help_text else []
    if "--spec-type" in args and ("ngram-mod" not in help_text or "--spec-draft-n-max" not in help_text):
        i = args.index("--spec-type")
        del args[i:i+4]
        plan["simulation"]["speculative_mtp"] = False
        plan["simulation"]["warnings"].append("该版本不支持 ngram-mod，已关闭。")
    if idle_seconds and "--sleep-idle-seconds" in help_text:
        args.extend(["--sleep-idle-seconds", str(idle_seconds)])
        plan["idle_seconds"] = idle_seconds


class PressureGuard:
    """Reject only new requests. Never kill a busy engine or an external service."""
    def __init__(self):
        self.lock = threading.Lock()
        self.low = self.good = self.active = 0
        self.blocked = False
        self.cpu_only = False
        self.causes = []
        self.latest = None
        self.stop_event = threading.Event()
        self.thread = None

    def prevent_launch(self, cpu_only):
        with self.lock:
            return self.blocked and not (cpu_only and self.causes == ["VRAM"])

    def set_cpu_mode(self, enabled):
        with self.lock:
            self.cpu_only = enabled
            if enabled and self.causes == ["VRAM"]:
                self.causes = []
                self.blocked = False
                self.low = self.good = 0

    def observe(self, sample):
        with self.lock:
            self._observe_locked(sample)

    def _observe_locked(self, sample):
        levels = [("RAM", sample.get("ram_avail_mib"), 1024, 2048),
                  ("Commit", sample.get("commit_avail_mib"), 1536, 3072)]
        if not self.cpu_only and sample.get("vram_source") in {"nvidia-smi", "dxgi+pdh"} and sample.get("vram_total_mib"):
            levels.append(("VRAM", sample.get("vram_free_mib"), 128, 384))
        causes = [k for k, v, a, _ in levels if v is not None and v < a]
        self.latest = sample
        self.low = self.low + 1 if causes else 0
        recovered = all(v is not None and v >= b for _, v, _, b in levels)
        if not self.cpu_only and "VRAM" in self.causes and len(levels) == 2:
            recovered = False
        self.good = self.good + 1 if recovered else 0
        if causes:
            self.causes = causes
        if self.low >= 2:
            self.blocked = True
        elif self.good >= 3:
            self.blocked = False
            self.causes = []
        elif not self.blocked and not causes:
            self.causes = []

    def snapshot(self):
        with self.lock:
            return {"level": "paused" if self.blocked else ("warning" if self.causes else "normal"),
                    "causes": self.causes, "in_flight": self.active}

    def enter(self):
        with self.lock:
            if self.blocked or self.active >= 4:
                return False
            self.active += 1
            return True

    def leave(self):
        with self.lock:
            self.active -= 1

    def start(self):
        def monitor():
            while not self.stop_event.is_set():
                try:
                    self.observe(probe_fast_telemetry())
                except (ValueError, OSError):
                    with self.lock:
                        self.latest = None
                        self.low = self.good = 0
                self.stop_event.wait(2)
        self.thread = threading.Thread(target=monitor, daemon=True)
        self.thread.start()

    def close(self):
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=3)
