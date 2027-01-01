"""Coordinate one local, consented deployment. Never accept paths or URLs from a plan client."""
from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import threading
import time

from .runtime import check_port
from .starter import Installer, MODELS

ACTIVE = {"preparing", "downloading", "starting"}


def choose_port(preferred, gateway):
    for port in dict.fromkeys([preferred, *range(8180, 8200)]):
        if port == gateway:
            continue
        try:
            check_port(port)
            return port
        except ValueError:
            continue
    raise ValueError("本机推理端口已占用，请关闭不用的本地模型服务再试。")


def describe_hardware(audit, root):
    gpu = audit["gpu"]
    card = gpu.get("primary_dgpu") or {}
    integrated = gpu.get("igpus") or []
    return {
        "os": audit.get("os", "Windows"),
        "architecture": audit["cpu"].get("architecture", ""),
        "unified_memory": bool(gpu.get("unified_memory")),
        "cpu": audit["cpu"].get("name") or "CPU",
        "gpu": card.get("name") or (integrated[0]["name"] if integrated else "CPU 模式"),
        "ram_gib": round(audit["memory"]["total_ram_mib"] / 1024, 1),
        "vram_gib": round((card.get("vram_total_mib") or 0) / 1024, 1),
        "free_disk_gib": round(shutil.disk_usage(root).free / (1 << 30), 1),
    }


class Cancelled(Exception):
    pass


class Deployment:
    def __init__(self, state):
        self.state = state
        self.lock = threading.RLock()
        self.stop_event = threading.Event()
        self.current = {"phase": "idle"}
        self.worker = None

    def blocks_inference(self):
        with self.lock:
            return self.busy() and not self.current.get("download_only", False)

    def plans(self):
        from .profiles import recommend
        from .hardware import run_squeeze_audit
        audit = run_squeeze_audit()
        self.state.last_audit = audit
        root = self.state.project_root
        config = self.state.config.get_all()
        settings = {k: config[k] for k in ("engine_preference", "context_limit", "idle_seconds",
                                           "backend_port", "model_dir", "last_model_id")}
        models = Path(settings["model_dir"]) if settings["model_dir"] else root / "models/starter"
        running = ""
        if self.state.supervisor.running():
            running = self.state.active_model_id
        return dict(hardware=describe_hardware(audit, models if models.is_dir() else root),
                    settings=settings, running_id=running, plans=recommend(audit, root, settings),
                    storage=dict(models=str(models), downloads=str(root / "workspace/downloads")),
                    deployment=self.snapshot())

    def busy(self):
        with self.lock:
            return self.current["phase"] in ACTIVE

    def reset(self):
        with self.lock:
            if not self.busy():
                self.current = {"phase": "idle"}

    def snapshot(self):
        with self.lock:
            data = dict(id="", message="", error="", file="", percent=0,
                        downloaded=0, total=0, speed_bps=0, engine="")
            data.update(self.current)
            if data["phase"] == "ready" and not self.state.supervisor.running():
                data.update(phase="failed", error="推理服务已退出，请点击重新启动。", message="")
            return data

    def begin(self, model_id, download_only=False):
        if type(download_only) is not bool:
            raise ValueError("下载选项应为布尔值。")
        if not isinstance(model_id, str) or model_id not in MODELS:
            raise ValueError("请从本机推荐列表选择模型。")
        with self.state.control_lock, self.lock:
            if self.busy() or self.state.installer.status.get("phase") == "running":
                raise ValueError("正在部署一个方案，请等待或先取消。")
            if not download_only and self.state.supervisor.running():
                if self.current.get("id") == model_id and self.current["phase"] == "ready":
                    return self.snapshot()
                raise ValueError("请先停止当前模型，再切换方案。")
            if not download_only and self.state.guard.snapshot()["in_flight"]:
                raise ValueError("正在回答问题，请稍后再试。")
            self.stop_event.clear()
            directory = self.state.config.get_all()["model_dir"]
            if directory and not Path(directory).is_dir():
                raise ValueError("模型目录不可用，请在设置中重新选择。")
            self.state.installer = Installer(self.state.project_root, model_dir=directory or None)
            self.current = dict(phase="preparing", id=model_id, download_only=download_only,
                                message="正在复核可用内存和磁盘空间")
            self.worker = threading.Thread(target=self._run, args=(model_id,), daemon=True)
            self.worker.start()
            return self.snapshot()

    def cancel(self):
        with self.lock:
            if self.busy():
                self.stop_event.set()
                self.current.update(message="正在取消，已下载的部分会保留。")
                if self.state.installer.status.get("phase") == "running":
                    self.state.installer.cancel()
            return self.snapshot()

    def _checkpoint(self):
        if self.stop_event.is_set():
            raise Cancelled()

    def _update(self, **fields):
        with self.lock:
            self._checkpoint()
            self.current.update(fields)

    def _install(self, plan, engine, fallback):
        installer = self.state.installer
        with self.lock:
            self._update(phase="downloading", engine=engine, file="", percent=0,
                         downloaded=0, total=0, speed_bps=0,
                         message=fallback + ("正在准备引擎和模型" if self.current["download_only"]
                                             else "正在准备引擎和模型，完成后将自动启动"))
            profile = plan.get("runtime_profile", engine)
            if profile == "vulkan" and engine == "cpu":
                profile = "cpu"
            installer.begin(profile, plan["id"])
        while True:
            s = dict(installer.status)
            phase = s.get("phase")
            if phase != "running":
                break
            if self.stop_event.is_set():
                installer.cancel()
            else:
                with self.lock:
                    for k in ("percent", "file", "downloaded", "total", "speed_bps"):
                        self.current[k] = s.get(k, "" if k == "file" else 0)
            time.sleep(.15)
        self._checkpoint()
        if phase == "cancelled":
            raise Cancelled()
        if phase != "ready":
            raise ValueError(s.get("error") or "下载未完成，请重试。")
        self._update(downloaded=s.get("total", 0), total=s.get("total", 0),
                     file="", percent=100, speed_bps=0)
        return s

    def _start(self, plan, engine, files, fallback):
        self._update(phase="starting", percent=100, speed_bps=0,
                     message=fallback + "正在加载模型，首次启动可能需要一些时间")
        state = self.state
        launch = state.launch(dict(gguf_path=files["gguf_path"], engine_binary_path=files["engine_binary_path"],
                                   scenario_id=plan["scenario_id"]), True, deployment=dict(plan, engine=engine))
        try:
            deadline = time.monotonic() + 240
            while time.monotonic() < deadline:
                self._checkpoint()
                status = state.supervisor.status(launch["settings"]["upstream_url"])
                if not status["managed_process_running"]:
                    raise ValueError("引擎退出了。请关闭占用内存的程序，或选择更小的方案。")
                if status["upstream_healthy"]:
                    with state.control_lock, self.lock:
                        self._checkpoint()
                        state.commit_launch(launch)
                        self.current.update(phase="ready", message=fallback + "模型已就绪，可以开始对话。",
                                            context_tokens=launch["settings"]["context_tokens"])
                    return
                self.stop_event.wait(.35)
            raise ValueError("加载超过 4 分钟，已停止本次启动。请尝试较小的模型。")
        except Exception:
            state.supervisor.stop()
            raise

    def _run(self, model_id):
        try:
            plan = next((p for p in self.plans()["plans"] if p["id"] == model_id), None)
            self._checkpoint()
            if not plan or not plan["available"]:
                raise ValueError(plan["reason"] if plan else "方案不可用，请重新检测。")
            engine = plan["engine"]
            fallback = ""
            while True:
                try:
                    files = self._install(plan, engine, fallback)
                    if self.current["download_only"]:
                        self._update(phase="installed", message=fallback + "下载完成，模型已加入启动页。")
                    else:
                        self._start(plan, engine, files, fallback)
                    return
                except (ValueError, OSError, subprocess.TimeoutExpired) as exc:
                    self._checkpoint()
                    if engine not in ("vulkan", "metal"):
                        raise
                    # A missing model cannot be fixed by changing the backend.
                    if MODELS[model_id].name in str(exc) or (engine == "metal" and self.current["phase"] != "starting"):
                        raise
                    engine = "cpu"
                    fallback = "显卡方案暂不可用，已改用 CPU。"
        except Cancelled:
            with self.lock:
                self.current.update(phase="cancelled", message="已取消。再选同一方案可继续下载。", speed_bps=0)
        except Exception as exc:
            with self.lock:
                self.current.update(phase="failed", error=str(exc)[:400] or "部署失败，请重试。",
                                    message="部署失败，请重试。", speed_bps=0)
