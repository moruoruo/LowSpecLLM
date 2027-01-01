"""Loopback management API and local inference gateway."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hashlib
import json
import sys
from pathlib import Path
import time
import threading
import urllib.error
import urllib.parse
import urllib.request
import uuid
import webbrowser
from typing import Any

from . import __version__
from .deployment import Deployment, choose_port
from .starter import Installer, MODEL, ENGINES
from .engine_assets import native_engine, engine_layout
from .retrieval import document_question, recognize
from .protocols import from_chat, to_chat
from .autopilot import BackendSupervisor, compile_launch_plan, format_commands
from .runtime import PressureGuard, check_port, validate_files, adapt_llama, local_url, local_open
from .strata import prepared_model, prepare_strata
from .bench import export_shareable_recipe, load_seed_recipes, run_productivity_benchmark
from .config_store import ConfigStore
from .discovery import (
    SCENARIO_PROFILES,
    auto_discover_local_assets,
    compile_scenario_plan,
    detect_active_local_endpoints,
    evaluate_model_fit_badge,
)
from .gguf_inspector import (
    build_preset_model_profile,
    inspect_gguf_file,
    run_pareto_autotune_matrix,
    scan_directory_for_ggufs,
)
from .hardware import (
    apply_igpu_preferences,
    export_igpu_offload_scripts,
    open_native_file_dialog,
    probe_fast_telemetry,
    restore_igpu_preferences,
    run_squeeze_audit,
)
from .quant_armor import (
    PLAYGROUND_TOOLS_SPEC,
    QuantArmorStats,
    StreamingToolCallAssembler,
    ToolTagStreamFilter,
    armor_non_streaming_response,
    clear_spill_cache,
    execute_playground_tool,
    extract_and_strip_inline_tool_calls,
    list_spill_cache,
    prepare_armored_request,
    slim_tools_for_kv_cache,
    unwrap_meta_tool_calls,
)

_TRUSTED_LOCAL_HOSTS = {"127.0.0.1", "localhost", "[::1]", "::1"}


class AppState:
    def __init__(self, project_root: Path, upstream_url: str | None = None) -> None:
        self.project_root = project_root
        self.static_dir = Path(__file__).resolve().parent / "static"
        self.recipes_dir = project_root / "recipes"
        if not self.recipes_dir.is_dir() and sys.platform == "darwin":
            self.recipes_dir = Path(__file__).resolve().parent.parent / "recipes"
        self.workspace_dir = project_root / "workspace"
        self.spill_dir = self.workspace_dir / "tool_spills"
        self.igpu_dir = self.workspace_dir / "igpu_offload"
        self.config = ConfigStore(self.workspace_dir / "settings.json")
        self.override_url = local_url(upstream_url) if upstream_url else None
        self.gateway_port = None
        self.guard = PressureGuard()
        self.installer = Installer(project_root)
        self.control_lock = threading.RLock()
        self.supervisor = BackendSupervisor()
        self.active_model_id = ""
        self.deployment = Deployment(self)
        self.armor_stats = QuantArmorStats()
        self.last_audit: dict[str, Any] | None = None
        self.last_plan: dict[str, Any] | None = None
        self.last_bench: dict[str, Any] | None = None

    @property
    def upstream_url(self) -> str:
        return local_url(self.override_url or self.config.get_all()["upstream_url"], self.gateway_port)

    def set_upstream(self, url):
        self.config.update({"upstream_url": local_url(url, self.gateway_port)})
        self.override_url = None
        self.last_bench = None
        self.last_plan = None

    def launch(self, body, wizard, *, deployment=None):
        settings = self.config.get_all()
        gp = str(body.get("gguf_path", settings["gguf_path"]) or "").strip().strip('"')
        exe = str(body.get("engine_binary_path", settings["engine_binary_path"]) or "").strip().strip('"')
        preview = bool(body.get("preview_only"))
        eng = ("strata" if Path(exe).name.lower() == "strata.exe" else "llama.cpp") if exe else settings["engine"]
        cpu_only = (deployment["engine"] == "cpu" if deployment else
                    "win-cpu-" in Path(exe).parent.name.lower() or sys.platform == "darwin")
        if not preview:
            validate_files(exe, gp)
            if self.guard.prevent_launch(cpu_only=cpu_only):
                raise ValueError("资源压力过高，暂缓加载。")
        model = inspect_gguf_file(gp) if gp else build_preset_model_profile(body.get("preset_id") or settings["selected_preset"])
        if eng == "strata" and gp and exe:
            model = prepared_model(model, exe)
        if not preview and (not model.get("tensor_count") or model.get("total_weight_mib", 0) <= 0):
            raise ValueError("模型未包含有效权重。")
        port = int(settings["backend_port"])
        if deployment:
            port = choose_port(port, self.gateway_port)
        if port == self.gateway_port:
            raise ValueError("后端端口不能与网关相同。")
        # Only reuse static data. Refresh all resource measurements before launching.
        audit = self.last_audit or run_squeeze_audit()
        if not preview:
            from .hardware import probe_gpus, probe_system_memory
            audit = dict(audit, gpu=probe_gpus(), memory=probe_system_memory())
        physical_audit = audit
        if cpu_only or sys.platform == "darwin":
            audit = dict(audit, gpu=dict(audit["gpu"], primary_dgpu=None))
        elif deployment and deployment["engine"] == "vulkan":
            from .profiles import match_vulkan
            audit = match_vulkan(audit, Path(exe))
        params = dict(model=model, hardware=audit, engine=eng, model_path=gp, engine_binary_path=exe, backend_port=port)
        if deployment:
            params["context_limit"] = deployment["context_tokens"]
        if wizard:
            plan = compile_scenario_plan(scenario_id=str(body.get("scenario_id") or "productivity"), **params)
        else:
            plan = compile_launch_plan(**params, **{k: settings[k] for k in
                ("context_tokens", "kv_quant", "offload_vision_to_cpu", "speculative_mtp")})
        if sys.platform == "darwin" and eng == "llama.cpp":
            # All Apple Silicon layers share the same RAM pool. Account for the full
            # model and KV exactly once, regardless of the selected compute device.
            from .profiles import configure_mac_backend
            configure_mac_backend(plan, "cpu" if cpu_only else "metal", probe=not preview)
            plan["powershell_command"], plan["llama_swap_yaml"] = format_commands(plan["argv"], model)
        plan["architecture"] = model.get("architecture")
        if preview:
            return {"model": model, "plan": plan}
        if plan["tier_mode"] == "overflow":
            raise ValueError("资源预算不足，已取消启动。" + " ".join(plan["simulation"]["warnings"]))
        if self.supervisor.running():
            raise ValueError("请先停止当前托管模型，再切换模式。")
        check_port(port)
        if eng == "strata":
            prepare_strata(plan, model, exe, self.workspace_dir)
        else:
            adapt_llama(plan, settings["idle_seconds"])
        plan["powershell_command"], plan["llama_swap_yaml"] = format_commands(plan["argv"], model)
        result = self.supervisor.start(plan)
        launch = dict(started=True, process=result, model=model, plan=plan, audit=physical_audit, cpu_only=cpu_only,
                      settings=dict(gguf_path=gp, engine_binary_path=exe, engine=eng, backend_port=port,
                                    context_tokens=plan["simulation"]["context_tokens"],
                                    kv_quant=plan["resolved_kv_quant"], upstream_url=f"http://127.0.0.1:{port}"))
        if deployment:
            launch["settings"]["last_model_id"] = deployment["id"]
            return launch  # Persist only after the managed service passes its health check.
        try:
            self.commit_launch(launch)
        except Exception:
            self.supervisor.stop()
            raise
        return {"started": True, "process": result, "model": model, "plan": plan}

    def commit_launch(self, launch):
        self.config.update(launch["settings"])
        self.active_model_id = launch["settings"].get("last_model_id", "")
        self.override_url = None
        from .hardware import set_monitored_gpu
        cpu_only = launch.get("cpu_only", False)
        self.guard.set_cpu_mode(cpu_only)
        set_monitored_gpu(None if cpu_only else launch["audit"].get("gpu", {}).get("primary_dgpu"))
        self.last_plan, self.last_audit, self.last_bench = launch["plan"], launch["audit"], None


def _is_trusted_host_or_origin(host_hdr: str, origin_hdr: str) -> bool:
    try:
        host = urllib.parse.urlsplit("//" + host_hdr)
        if not host_hdr or host.hostname not in _TRUSTED_LOCAL_HOSTS or host.username is not None or host.path:
            return False
        if origin_hdr:
            origin = urllib.parse.urlsplit(origin_hdr)
            return (origin.scheme == "http" and origin.netloc.lower() == host_hdr.lower()
                    and not origin.path and not origin.query and not origin.fragment)
        return True
    except ValueError:
        return False


def _resolve_model_from_request(body: dict[str, Any], settings: dict[str, Any]) -> dict[str, Any]:
    gguf_path = str(body.get("gguf_path") if "gguf_path" in body else settings.get("gguf_path") or "").strip().strip('"')
    if gguf_path:
        return inspect_gguf_file(gguf_path)
    if isinstance(body.get("model"), dict):
        return body["model"]
    preset_id = str(body.get("preset_id") or settings.get("selected_preset") or "qwen4-35b-a3b-iq4xs")
    return build_preset_model_profile(preset_id)


def _make_handler(state: AppState) -> type[BaseHTTPRequestHandler]:
    class LowSpecHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = 30

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, data: Any, status: int = 200) -> None:
            raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _read_json_body(self) -> dict[str, Any]:
            if self.headers.get("Transfer-Encoding") or len(self.headers.get_all("Content-Length", [])) > 1:
                raise ValueError("Unsupported request framing")
            length = int(self.headers.get("Content-Length") or 0)
            if not 0 <= length <= 16 * 1024 * 1024:
                raise ValueError("请求超过 16 MiB 限制")
            if length <= 0:
                return {}
            raw = self.rfile.read(length).decode("utf-8", errors="replace")
            data = json.loads(raw) if raw.strip() else {}
            if not isinstance(data, dict):
                raise ValueError("JSON object required")
            return data

        def _check_csrf(self) -> bool:
            host_h = self.headers.get("Host") or ""
            orig_h = self.headers.get("Origin") or ""
            if (not _is_trusted_host_or_origin(host_h, orig_h)
                    or len(self.headers.get_all("Host", [])) != 1 or self.headers.get("Sec-Fetch-Site") == "cross-site"):
                self.close_connection = True
                self._send_json(
                    {"error": "Blocked untrusted Host/Origin header (CSRF / DNS-Rebinding protection)"},
                    status=403,
                )
                return False
            return True

        def do_GET(self) -> None:
            try:
                self._get()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                self.close_connection = True

        def _get(self) -> None:
            if not self._check_csrf():
                return
            parsed = urllib.parse.urlparse(self.path)
            route = parsed.path

            if route in ("/", "/index.html"):
                html_path = state.static_dir / "index.html"
                if not html_path.is_file():
                    self._send_json({"error": "Console UI missing"}, status=404)
                    return
                body = html_path.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-cache")
                self.send_header("X-Frame-Options", "DENY")
                self.end_headers()
                self.wfile.write(body)
                return

            if route == "/health":
                st = {"upstream_healthy": state.supervisor.last_health}
                self._send_json(
                    {
                        "status": "ok",
                        "service": "LowSpecLLM",
                        "version": __version__,
                        "instance": hashlib.sha256(str(state.project_root).lower().encode()).hexdigest()[:16],
                        "upstream_url": state.upstream_url,
                        "upstream_healthy": st["upstream_healthy"],
                        "armor_stats": state.armor_stats.snapshot(),
                    }
                )
                return

            if route == "/v1/models":
                try:
                    req = urllib.request.Request(f"{state.upstream_url}/v1/models", method="GET")
                    with local_open(req, timeout=2.5) as resp:
                        data = json.loads(resp.read().decode("utf-8", errors="replace"))
                        self._send_json(data)
                        return
                except Exception as exc:
                    if isinstance(exc, urllib.error.HTTPError):
                        exc.close()
                    self._send_json({"object": "list", "data": []})
                    return

            if route == "/api/settings":
                self._send_json(
                    {
                        "settings": state.config.get_all(),
                        "spills": list_spill_cache(state.spill_dir),
                    }
                )
                return

            if route == "/api/plans":
                try:
                    self._send_json(state.deployment.plans())
                except (OSError, ValueError, KeyError) as exc:
                    self._send_json({"error": "硬件检测未完成，请重新检测。" + str(exc)[:180]}, status=503)
                return
            if route == "/api/deploy":
                self._send_json(state.deployment.snapshot())
                return
            if route == "/api/starter":
                self._send_json(state.installer.status)
                return

            if route == "/api/telemetry":
                self._send_json(
                    {
                        "telemetry": state.guard.latest or probe_fast_telemetry(),
                        "guard": state.guard.snapshot(),
                        "backend": state.supervisor.status(state.upstream_url),
                        "armor_stats": state.armor_stats.snapshot(),
                    }
                )
                return

            if route == "/api/audit":
                audit = run_squeeze_audit()
                audit["has_igpu_backup"] = (state.igpu_dir / "gpu_preferences_backup.json").is_file()
                state.last_audit = audit
                self._send_json(audit)
                return

            if route == "/api/backend/status":
                self._send_json(
                    {
                        "backend": state.supervisor.status(state.upstream_url),
                        "armor_stats": state.armor_stats.snapshot(),
                        "spills": list_spill_cache(state.spill_dir),
                    }
                )
                return

            if route == "/api/recipes":
                self._send_json({"recipes": load_seed_recipes(state.recipes_dir)})
                return

            if route == "/api/wizard/bootstrap":
                audit = run_squeeze_audit()
                audit["has_igpu_backup"] = (state.igpu_dir / "gpu_preferences_backup.json").is_file()
                state.last_audit = audit

                discovered = auto_discover_local_assets(project_root=state.project_root)
                for m in discovered["models"]:
                    m["fit"] = evaluate_model_fit_badge(m, audit)

                active_eps = detect_active_local_endpoints(exclude_port=self.server.server_port)
                settings = state.config.get_all()

                # Discovery is advisory. A GET must not select or persist a new executable or endpoint.
                settings["upstream_url"] = state.upstream_url
                starter = state.project_root / "models" / "starter" / MODEL.name
                asset = ENGINES.get(native_engine())
                cpu = (state.project_root / "runtime").joinpath(*engine_layout(asset.name)) if asset else None
                if starter.is_file() and cpu and cpu.is_file() and not settings.get("gguf_path"):
                    settings.update(gguf_path=str(starter), engine_binary_path=str(cpu), engine="llama.cpp")
                saved = settings.get("gguf_path")
                if saved and Path(saved).is_file() and all(m["path"] != saved for m in discovered["models"]):
                    try:
                        m = inspect_gguf_file(saved)
                        m["fit"] = evaluate_model_fit_badge(m, audit)
                        discovered["models"].insert(0, m)
                    except (ValueError, OSError, EOFError):
                        pass
                if saved and Path(settings.get("engine_binary_path") or "").name.lower() == "strata.exe":
                    for m in discovered["models"]:
                        if m["path"] == saved:
                            try:
                                converted = prepared_model(m, settings["engine_binary_path"])
                                m["fit"] = evaluate_model_fit_badge(converted, audit)
                            except (ValueError, OSError, EOFError):
                                pass
                self._send_json(
                    {
                        "audit": audit,
                        "discovered": discovered,
                        "active_endpoints": active_eps,
                        "scenarios": list(SCENARIO_PROFILES.values()),
                        "settings": settings,
                        "backend": state.supervisor.status(state.upstream_url),
                    }
                )
                return

            self._send_json({"error": f"Not found: {route}"}, status=404)

        def do_POST(self) -> None:
            if not self._check_csrf():
                return
            route = urllib.parse.urlparse(self.path).path
            try:
                body = self._read_json_body()
            except (ValueError, RecursionError) as exc:
                self.close_connection = True
                self._send_json({"error": str(exc)}, status=400)
                return
            inference = route in ("/v1/chat/completions", "/api/playground/chat", "/api/bench", "/api/document/ocr",
                                  "/v1/messages", "/v1/responses")
            if inference:
                with state.control_lock:
                    if state.deployment.blocks_inference():
                        self._send_json({"error": "模型正在部署，请等到就绪再试。"}, status=503)
                        return
                    if not state.guard.enter():
                        self._send_json({"error": "资源压力或并发过高，请稍后重试。", "guard": state.guard.snapshot()}, status=503)
                        return
            try:
                self._dispatch(route, body)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                self.close_connection = True
            except (ValueError, TypeError, KeyError, IndexError, RecursionError, OverflowError, EOFError, OSError) as exc:
                self._send_json({"error": str(exc)}, status=400)
            finally:
                if inference:
                    state.guard.leave()

        def _dispatch(self, route, body):
            if sys.platform == "darwin" and route in ("/api/igpu/apply", "/api/igpu/restore",
                                                       "/api/export-igpu-scripts", "/api/document/ocr"):
                raise ValueError("此操作仅在 Windows 上可用。")
            if route == "/api/deploy":
                if "id" not in body or set(body) - {"id", "download_only"}:
                    raise ValueError("请只提交方案编号。")
                self._send_json(state.deployment.begin(body["id"], body.get("download_only", False)), status=202)
                return
            if route == "/api/deploy/cancel":
                self._send_json(state.deployment.cancel())
                return
            if state.deployment.busy() and route in ("/api/settings", "/api/plan"):
                self._send_json({"error": "部署期间暂时不能更改设置。"}, status=409)
                return
            if route == "/api/document/ocr":
                self._send_json({"text": recognize(body.get("data"), state.workspace_dir)})
                return
            if route == "/api/starter":
                with state.control_lock:
                    if state.deployment.busy():
                        raise ValueError("已有方案正在部署。")
                    if state.installer.status["phase"] != "running":
                        state.installer = Installer(state.project_root, state.config.get_all()["model_dir"] or None)
                    result = state.installer.begin(body.get("profile", native_engine()))
                self._send_json(result, status=202)
                return
            if route == "/api/settings":
                if "upstream_url" in body:
                    raise ValueError("请通过后端连接入口设置推理服务。")
                if body.get("engine_preference", "auto") not in ("auto", "cpu"):
                    raise ValueError("请选择自动或仅 CPU。")
                limit = body.get("context_limit", 0)
                if type(limit) is not int or limit not in (0, 2048, 4096, 8192):
                    raise ValueError("请选择有效的上下文上限。")
                folder = body.get("model_dir", "")
                if not isinstance(folder, str):
                    raise ValueError("请选择模型目录。")
                if folder:
                    path = Path(folder)
                    if (not path.is_absolute() or path.anchor.startswith(("//", chr(92)*2))
                            or not path.is_dir() or len(str(path)) > 180):
                        raise ValueError("请选择已存在的本地文件夹，路径不超过 180 个字符。")
                    body["model_dir"] = str(path.resolve())
                for k in ("backend_port", "idle_seconds"):
                    if k in body and (type(body[k]) is not int or not (int(k == "backend_port") <= body[k] <= 65535)):
                        raise ValueError(k)
                if set(body) - {"engine_preference", "model_dir", "context_limit", "backend_port", "idle_seconds", "engine_binary_path", "quant_armor", "language",
                                "gguf_path", "context_tokens", "kv_quant", "engine", "offload_vision_to_cpu", "speculative_mtp"}:
                    raise ValueError("无效设置")
                qa = body.get("quant_armor", {})
                if not isinstance(qa, dict):
                    raise ValueError("quant_armor")
                for k, minimum in [("max_tool_output_chars", 512), ("slim_tool_threshold", 1), ("max_identical_tool_loops", 0)]:
                    if k in qa and (type(qa[k]) is not int or not minimum <= qa[k] <= 1000000):
                        raise ValueError(k)
                if "engine" in body and body["engine"] not in ("strata", "llama.cpp"):
                    raise ValueError("无效引擎")
                if "context_tokens" in body and (type(body["context_tokens"]) is not int or body["context_tokens"] < 1):
                    raise ValueError("无效上下文长度")
                for key in ("engine_binary_path", "gguf_path", "kv_quant"):
                    if key in body and not isinstance(body[key], str):
                        raise ValueError(key)
                if "engine_binary_path" in body and body["engine_binary_path"]:
                    body["engine"] = "strata" if Path(body["engine_binary_path"]).name.lower() == "strata.exe" else "llama.cpp"
                with state.control_lock:
                    if state.deployment.busy():
                        raise ValueError("请在部署结束后更改设置。")
                    saved = state.config.update(body)
                self._send_json({"settings": saved})
                return

            if route == "/api/dialog/pick":
                mode = str(body.get("mode") or "gguf")
                init_dir = str(body.get("initial_dir") or "")
                picked = open_native_file_dialog(mode=mode, initial_dir=init_dir)
                self._send_json({"picked": picked})
                return

            if route == "/api/export-igpu-scripts":
                res = export_igpu_offload_scripts(state.igpu_dir)
                self._send_json(res)
                return

            if route == "/api/igpu/apply":
                paths = [str(p) for p in (body.get("paths") or []) if str(p).strip()]
                if not paths:
                    self._send_json({"error": "No executable paths selected"}, status=400)
                    return
                res = apply_igpu_preferences(paths, backup_dir=state.igpu_dir)
                self._send_json(res)
                return

            if route == "/api/igpu/restore":
                try:
                    res = restore_igpu_preferences(backup_dir=state.igpu_dir)
                    self._send_json(res)
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=400)
                return

            if route == "/api/inspect-gguf":
                try:
                    if body.get("gguf_path"):
                        gp = str(body["gguf_path"]).strip().strip('"')
                        model = inspect_gguf_file(gp)
                        state.config.update({"gguf_path": gp})
                        self._send_json({"model": model})
                        return
                    if body.get("scan_dir"):
                        sd = str(body["scan_dir"]).strip().strip('"')
                        models = scan_directory_for_ggufs(sd)
                        state.config.update({"models_scan_dir": sd})
                        self._send_json({"models": models})
                        return
                    preset_id = str(body.get("preset_id") or "qwen4-35b-a3b-iq4xs")
                    self._send_json({"model": build_preset_model_profile(preset_id)})
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=400)
                return

            if route == "/api/plan":
                try:
                    settings = state.config.get_all()
                    model = _resolve_model_from_request(body, settings)
                    if state.last_audit is None:
                        state.last_audit = run_squeeze_audit()

                    eng = str(body.get("engine") or settings.get("engine") or "strata")
                    ctx = int(body.get("context_tokens") or settings.get("context_tokens") or 262144)
                    kv = str(body.get("kv_quant") or settings.get("kv_quant") or "auto")
                    bport = int(body.get("backend_port") or settings.get("backend_port") or 8180)
                    gp = str(body.get("gguf_path") if "gguf_path" in body else settings.get("gguf_path") or "").strip().strip('"')
                    ebin = str(
                        body.get("engine_binary_path")
                        if "engine_binary_path" in body
                        else settings.get("engine_binary_path") or ""
                    ).strip().strip('"')
                    zvis = bool(body.get("offload_vision_to_cpu", settings.get("offload_vision_to_cpu", True)))
                    mtp = bool(body.get("speculative_mtp", settings.get("speculative_mtp", True)))

                    if eng == "strata" and gp and ebin:
                        model = prepared_model(model, ebin)
                    plan = compile_launch_plan(
                        model=model,
                        hardware=state.last_audit,
                        engine=eng,
                        context_tokens=ctx,
                        kv_quant=kv,
                        backend_port=bport,
                        model_path=gp or str(model.get("path") or ""),
                        engine_binary_path=ebin,
                        offload_vision_to_cpu=zvis,
                        speculative_mtp=mtp,
                    )
                    state.config.update(
                        {
                            "selected_preset": str(body.get("preset_id") or settings.get("selected_preset") or "qwen4-35b-a3b-iq4xs"),
                            "gguf_path": gp,
                            "engine": eng,
                            "engine_binary_path": ebin,
                            "context_tokens": ctx,
                            "kv_quant": kv,
                            "backend_port": bport,
                            "offload_vision_to_cpu": zvis,
                            "speculative_mtp": mtp,
                        }
                    )

                    self._send_json({"model": model, "plan": plan})
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=400)
                return

            if route == "/api/autotune":
                try:
                    settings = state.config.get_all()
                    model = _resolve_model_from_request(body, settings)
                    if state.last_audit is None:
                        state.last_audit = run_squeeze_audit()
                    eng = str(body.get("engine") or settings.get("engine") or "strata")
                    if eng == "strata" and model.get("path") and settings.get("engine_binary_path"):
                        model = prepared_model(model, settings["engine_binary_path"])
                    matrix = run_pareto_autotune_matrix(model=model, hardware=state.last_audit, engine=eng)
                    self._send_json({"model": model, "autotune": matrix})
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=400)
                return

            if route in ("/api/wizard/quick-start", "/api/backend/start", "/api/backend/stop", "/api/backend/config"):
                if any(k in body for k in ("plan", "argv", "env")):
                    raise ValueError("只接受模型与引擎选择，启动命令由网关构造。")
                with state.control_lock:
                    if state.deployment.busy():
                        self._send_json({"error": "正在部署，请等待或先取消。"}, status=409)
                        return
                    if state.guard.snapshot()["in_flight"] and not (
                            route == "/api/wizard/quick-start" and body.get("preview_only")):
                        self._send_json({"error": "仍有推理请求在运行，请完成后重试。"}, status=409)
                        return
                    if route == "/api/backend/config":
                        if state.supervisor.running():
                            raise ValueError("请先停止托管模型。")
                        state.set_upstream(str(body.get("upstream_url") or ""))
                        result = {"upstream_url": state.upstream_url}
                    elif route == "/api/backend/stop":
                        result = state.supervisor.stop()
                        state.active_model_id = ""
                        from .hardware import set_monitored_gpu
                        set_monitored_gpu(None)
                        state.guard.set_cpu_mode(False)
                        state.deployment.reset()
                    else:
                        result = state.launch(body, route.endswith("quick-start"))
                self._send_json(result)
                return

            if route == "/api/armor/spills/clear":
                removed = clear_spill_cache(state.spill_dir)
                self._send_json({"removed": removed, "spills": list_spill_cache(state.spill_dir)})
                return

            if route == "/api/armor/stats/reset":
                state.armor_stats.reset()
                self._send_json({"armor_stats": state.armor_stats.snapshot()})
                return

            if route == "/api/armor/self-test":
                demo_tools = [
                    {
                        "type": "function",
                        "function": {
                            "name": f"mcp_tool_{i:02d}",
                            "description": f"Sample productivity MCP tool #{i} with verbose schema definition.",
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "limit": {"type": "integer"},
                                    "recursive": {"type": "boolean"},
                                    "query": {"type": "string"},
                                },
                                "required": ["limit", "recursive"],
                            },
                        },
                    }
                    for i in range(1, 13)
                ]
                slimmed, schema_map, _ = slim_tools_for_kv_cache(
                    demo_tools, threshold=8, stats=state.armor_stats
                )
                raw_broken_model_output = (
                    "<think>Hmm, should I emit <tool_call>{\"name\":\"wrong_tool\"}</tool_call>? "
                    "No, I must invoke mcp_tool_03 via the compact meta tool.</think>\n"
                    "I will check the workspace now.\n"
                    '<tool_call>{"name": "lowspec_invoke_tool", "arguments": '
                    '{"tool_name": "mcp_tool_03", "arguments": {"limit": "25", "recursive": "true",}}}</tool_call>'
                )
                clean_txt, rescued = extract_and_strip_inline_tool_calls(
                    raw_broken_model_output,
                    schema_map,
                    stats=state.armor_stats,
                    protect_think_blocks=True,
                )
                unwrapped = unwrap_meta_tool_calls(rescued, schema_map, stats=state.armor_stats)
                self._send_json(
                    {
                        "original_tool_count": len(demo_tools),
                        "slimmed_tool_count": len(slimmed),
                        "raw_quantized_output": raw_broken_model_output,
                        "clean_visible_content": clean_txt,
                        "rescued_openai_tool_calls": unwrapped,
                        "armor_stats": state.armor_stats.snapshot(),
                    }
                )
                return

            if route == "/api/playground/chat":
                self._handle_playground_chat(body)
                return

            if route == "/api/bench":
                target_ep = local_url(str(body.get("endpoint_url") or state.upstream_url).strip(), self.server.server_port)
                needle_toks = int(body.get("needle_tokens") or 4096)
                if not 128 <= needle_toks <= 524288:
                    raise ValueError("取针长度须为 128 到 524288")
                res = run_productivity_benchmark(
                    endpoint_url=target_ep,
                    needle_tokens=needle_toks,
                )
                state.last_bench = res if target_ep == state.upstream_url and state.last_plan else None
                self._send_json(res)
                return

            if route == "/api/recipes/export":
                audit = state.last_audit or run_squeeze_audit()
                plan = state.last_plan
                if not plan:
                    raise ValueError("请先启动本机托管模型，再导出实际配置。")
                card = export_shareable_recipe(audit, plan, state.last_bench)
                out_path = state.workspace_dir / "exported_hardware_recipe.json"
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(json.dumps(card, indent=2, ensure_ascii=False), encoding="utf-8")
                self._send_json({"saved_to": str(out_path), "recipe": card})
                return

            if route in ("/v1/messages", "/v1/responses"):
                self._handle_quant_armor_proxy(to_chat(route, body), route)
                return

            if route == "/v1/chat/completions":
                self._handle_quant_armor_proxy(body)
                return

            self._send_json({"error": f"Unknown endpoint: {route}"}, status=404)

        def _handle_playground_chat(self, body: dict[str, Any]) -> None:
            """Execute a multi-step ReAct turn against the upstream local engine with built-in sandbox tools."""
            messages = body.get("messages")
            if not isinstance(messages, list) or not messages or not all(isinstance(m, dict) for m in messages):
                raise ValueError("需要有效的对话消息")
            enable_tools = bool(body.get("enable_tools", True))
            sources = []
            if body.get("document"):
                messages, sources = document_question(body["document"], messages[-1].get("content") if messages else "")
                enable_tools = False
            use_armor = bool(body.get("use_armor", True))
            model_name = str(body.get("model") or "local-model")

            trace_steps: list[dict[str, Any]] = []
            t_start = time.perf_counter()
            total_completion_tokens = 0

            for step_idx in range(3):
                req_payload: dict[str, Any] = {
                    "model": model_name,
                    "messages": messages,
                    "stream": False,
                    "temperature": float(body.get("temperature", 0 if sources else 0.3)),
                    "max_tokens": int(body.get("max_tokens", 1024)),
                }
                if enable_tools and step_idx < 2:
                    req_payload["tools"] = PLAYGROUND_TOOLS_SPEC

                schema_map: dict[str, dict[str, Any]] = {
                    t["function"]["name"]: t["function"]["parameters"] for t in PLAYGROUND_TOOLS_SPEC
                }
                if "tools" not in req_payload:
                    schema_map = {}
                    req_payload["messages"] = [dict(role="user", content="工具返回资料 " + str(m.get("content")))
                        if m.get("role") == "tool" else dict(role=m["role"], content=m.get("content") or "")
                        for m in messages if m.get("content")]
                if use_armor:
                    qa_cfg = state.config.get_all().get("quant_armor") or {}
                    req_payload, slim_map = prepare_armored_request(
                        payload=req_payload,
                        spill_dir=state.spill_dir,
                        max_tool_output_chars=int(qa_cfg.get("max_tool_output_chars", 12000)),
                        slim_tool_threshold=int(qa_cfg.get("slim_tool_threshold", 8)),
                        max_identical_tool_loops=int(qa_cfg.get("max_identical_tool_loops", 3)),
                        stats=state.armor_stats,
                    )
                    schema_map = slim_map

                try:
                    up_req = urllib.request.Request(
                        f"{state.upstream_url}/v1/chat/completions",
                        data=json.dumps(req_payload, ensure_ascii=False).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with local_open(up_req, timeout=180.0) as up_resp:
                        resp_obj = json.loads(up_resp.read().decode("utf-8", errors="replace"))
                except Exception as exc:
                    self._send_json(
                        {
                            "error": f"无法连接上游本地推理引擎 ({state.upstream_url})：{exc}。请先在「02 // 模型沙盘」启动引擎，或点击右侧「离线模拟防崩救援」体验。",
                        },
                        status=502,
                    )
                    return

                if use_armor:
                    state.armor_stats.inc("requests_proxied")
                    resp_obj = armor_non_streaming_response(
                        resp_obj, schema_map, stats=state.armor_stats, protect_think_blocks=True
                    )

                usage = resp_obj.get("usage") or {}
                total_completion_tokens += int(usage.get("completion_tokens") or 0)
                choice = (resp_obj.get("choices") or [{}])[0]
                msg = choice.get("message") or {}
                tcs = msg.get("tool_calls") or []

                if not tcs or not enable_tools or "tools" not in req_payload:
                    elapsed = max(0.01, time.perf_counter() - t_start)
                    est_toks = total_completion_tokens or max(1, len(str(msg.get("content") or "")) // 3)
                    self._send_json(
                        {
                            "assistant_message": msg,
                            "sources": sources,
                            "trace_steps": trace_steps,
                            "elapsed_seconds": round(elapsed, 2),
                            "effective_tps": round(est_toks / elapsed, 1),
                            "armor_stats": state.armor_stats.snapshot(),
                        }
                    )
                    return

                messages.append(
                    {
                        "role": "assistant",
                        "content": msg.get("content") or "",
                        "tool_calls": tcs,
                    }
                )
                for tc in tcs:
                    fn = tc.get("function") or {}
                    tname = str(fn.get("name") or "")
                    targs = str(fn.get("arguments") or "{}")
                    tool_out = execute_playground_tool(tname, targs)
                    trace_steps.append(
                        {
                            "tool_name": tname,
                            "arguments": targs,
                            "result": tool_out,
                        }
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.get("id") or "call_0",
                            "content": tool_out,
                        }
                    )

            self._send_json(
                {
                    "assistant_message": {"role": "assistant", "content": "已完成工具调用循环。"},
                    "trace_steps": trace_steps,
                    "elapsed_seconds": round(time.perf_counter() - t_start, 2),
                    "effective_tps": 0.0,
                    "armor_stats": state.armor_stats.snapshot(),
                }
            )

        def _handle_quant_armor_proxy(self, payload: dict[str, Any], protocol=None) -> None:
            messages = payload.get("messages")
            if not isinstance(messages, list) or not messages or not all(isinstance(m, dict) for m in messages):
                raise ValueError("需要有效的 messages")
            if payload.get("stream") and payload.get("n", 1) != 1:
                raise ValueError("流式请求仅支持 n=1")
            state.armor_stats.inc("requests_proxied")
            qa_cfg = state.config.get_all().get("quant_armor") or {}
            armor_enabled = bool(qa_cfg.get("enabled", True))
            protect_think = bool(qa_cfg.get("strip_think_tags_before_tool_rescue", True))

            if armor_enabled:
                armored_req, schema_map = prepare_armored_request(
                    payload=payload,
                    spill_dir=state.spill_dir,
                    max_tool_output_chars=int(qa_cfg.get("max_tool_output_chars", 12000)),
                    slim_tool_threshold=int(qa_cfg.get("slim_tool_threshold", 8)),
                    max_identical_tool_loops=int(qa_cfg.get("max_identical_tool_loops", 3)),
                    stats=state.armor_stats,
                )
            else:
                armored_req = payload
                schema_map = {}

            is_stream = bool(armored_req.get("stream", False))
            upstream_target = f"{state.upstream_url}/v1/chat/completions"

            req_bytes = json.dumps(armored_req, ensure_ascii=False).encode("utf-8")
            headers = {"Content-Type": "application/json"}
            auth = self.headers.get("Authorization")
            if auth:
                headers["Authorization"] = auth

            up_req = urllib.request.Request(
                upstream_target, data=req_bytes, headers=headers, method="POST"
            )

            try:
                up_resp = local_open(up_req, timeout=600.0)
            except urllib.error.HTTPError as exc:
                with exc:
                    err_body = exc.read().decode("utf-8", errors="replace")
                self._send_json(
                    {"error": {"message": f"Upstream HTTP {exc.code}: {err_body}"}},
                    status=exc.code,
                )
                return
            except Exception as exc:
                self._send_json(
                    {
                        "error": {
                            "message": f"Upstream engine at {state.upstream_url} is unreachable ({exc}). Start your local llama-server or Strata backend first."
                        }
                    },
                    status=502,
                )
                return

            if not is_stream:
                with up_resp:
                    raw_resp = up_resp.read().decode("utf-8", errors="replace")
                try:
                    resp_obj = json.loads(raw_resp)
                except json.JSONDecodeError:
                    self._send_json({"error": {"message": "Malformed JSON from upstream"}}, status=502)
                    return
                if armor_enabled:
                    resp_obj = armor_non_streaming_response(
                        resp_obj,
                        schema_map,
                        stats=state.armor_stats,
                        protect_think_blocks=protect_think,
                    )
                if protocol:
                    resp_obj = from_chat(protocol, resp_obj, payload["model"])
                self._send_json(resp_obj)
                return

            self.close_connection = True
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            finish_reason = None
            usage_chunk = None
            tag_filter = ToolTagStreamFilter(protect_think_blocks=protect_think)
            tc_assembler = StreamingToolCallAssembler()
            model_id = str(payload.get("model") or "lowspec-local")
            stream_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"

            def _write_sse(obj: dict[str, Any]) -> None:
                line = f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8")
                self.wfile.write(line)
                self.wfile.flush()

            with up_resp:
                for raw_line in up_resp:
                    line_txt = raw_line.decode("utf-8", errors="replace").strip()
                    if not line_txt or not line_txt.startswith("data:"):
                        continue
                    data_str = line_txt[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk_obj = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue

                    if not armor_enabled:
                        _write_sse(chunk_obj)
                        continue

                    model_id = str(chunk_obj.get("model") or model_id)
                    stream_id = str(chunk_obj.get("id") or stream_id)
                    choices = chunk_obj.get("choices") or []
                    if not choices:
                        if chunk_obj.get("usage"):
                            usage_chunk = chunk_obj
                        else:
                            _write_sse(chunk_obj)
                        continue

                    choice0 = choices[0]
                    delta = choice0.get("delta") or {}
                    if choice0.get("finish_reason"):
                        finish_reason = choice0["finish_reason"]
                        choice0["finish_reason"] = None

                    # Buffer native streamed delta.tool_calls so meta-tool & fuzzy JSON can be unwrapped cleanly
                    if isinstance(delta.get("tool_calls"), list) and delta["tool_calls"]:
                        tc_assembler.feed_delta_tool_calls(delta["tool_calls"])
                        delta.pop("tool_calls", None)

                    if isinstance(delta.get("content"), str) and delta["content"]:
                        safe_piece = tag_filter.feed(delta["content"]) if schema_map else delta["content"]
                        if safe_piece:
                            delta["content"] = safe_piece
                            _write_sse(chunk_obj)
                        elif any(k != "content" for k in delta.keys()):
                            delta.pop("content", None)
                            _write_sse(chunk_obj)
                    elif delta or (choice0.get("finish_reason") and not tc_assembler.has_calls()):
                        _write_sse(chunk_obj)

            if armor_enabled:
                tail_txt = tag_filter.flush()
                if tail_txt:
                    _write_sse(
                        {
                            "id": stream_id,
                            "object": "chat.completion.chunk",
                            "created": int(time.time()),
                            "model": model_id,
                            "choices": [{"index": 0, "delta": {"content": tail_txt}, "finish_reason": None}],
                        }
                    )

                final_tool_calls: list[dict[str, Any]] = []
                if tc_assembler.has_calls():
                    final_tool_calls.extend(
                        tc_assembler.finalize(schema_map, stats=state.armor_stats)
                    )

                if tag_filter.captured_tag_blocks:
                    joined_blocks = "\n".join(tag_filter.captured_tag_blocks)
                    _, rescued_tcs = extract_and_strip_inline_tool_calls(
                        joined_blocks,
                        schema_map,
                        stats=state.armor_stats,
                        protect_think_blocks=False,
                    )
                    if rescued_tcs:
                        unwrapped_tcs = unwrap_meta_tool_calls(
                            rescued_tcs, schema_map, stats=state.armor_stats
                        )
                        base_idx = len(final_tool_calls)
                        for idx, tc in enumerate(unwrapped_tcs):
                            tc["index"] = base_idx + idx
                        final_tool_calls.extend(unwrapped_tcs)

                if final_tool_calls and finish_reason not in ("length", "content_filter"):
                    finish_reason = "tool_calls"
                    _write_sse(
                        {
                            "id": stream_id,
                            "object": "chat.completion.chunk",
                            "created": int(time.time()),
                            "model": model_id,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"tool_calls": final_tool_calls},
                                    "finish_reason": None,
                                }
                            ],
                        }
                    )

                if not final_tool_calls and finish_reason == "tool_calls":
                    finish_reason = "stop"
                _write_sse({"id": stream_id, "model": model_id, "created": int(time.time()),
                            "object": "chat.completion.chunk", "choices": [
                                {"index": 0, "delta": {}, "finish_reason": finish_reason or "stop"}]})
                if usage_chunk:
                    _write_sse(usage_chunk)
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    return LowSpecHandler


def run_server(
    host: str = "127.0.0.1",
    port: int = 8090,
    upstream_url: str | None = None,
    open_browser: bool = True,
    project_root: Path | None = None,
) -> None:
    if host not in ("localhost", "127.0.0.1"):
        raise ValueError("管理服务只允许本机回环地址")
    root = project_root or Path(__file__).resolve().parent.parent
    state = AppState(project_root=root, upstream_url=upstream_url)
    httpd = ThreadingHTTPServer((host, port), _make_handler(state))
    state.gateway_port = httpd.server_port
    try:
        local_url(state.upstream_url, state.gateway_port)
    except ValueError:
        state.override_url = "http://127.0.0.1:" + ("8180" if state.gateway_port != 8180 else "8080")
    state.guard.start()
    url = f"http://{host}:{httpd.server_port}"
    print(f"============================================================")
    print(f"  LowSpecLLM v{__version__} - Graphical Studio & Quant-Armor")
    print(f"  Web Studio      : {url}")
    print(f"  OpenAI Proxy API: {url}/v1")
    print(f"  Upstream Engine : {state.upstream_url}")
    print(f"============================================================")
    if open_browser:
        webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[LowSpecLLM] Shutting down...")
    finally:
        state.deployment.cancel()
        state.guard.close()
        state.supervisor.stop()
        httpd.server_close()
