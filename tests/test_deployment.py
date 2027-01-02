"""Launcher behavior with a real loopback gateway and controlled engine/download fixtures."""
from pathlib import Path
import json
import socket
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from unittest.mock import patch, Mock

from lowspecllm.deployment import choose_port
from lowspecllm.runtime import local_open, PressureGuard
from lowspecllm.server import AppState, _make_handler, ThreadingHTTPServer


class LaunchPad(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.state = AppState(self.root)
        self.job = self.state.deployment
        server = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(self.state))
        self.state.gateway_port = server.server_port
        self.url = "http://127.0.0.1:" + str(server.server_port)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .03}, daemon=True).start()
        self.plan = dict(id="qwen05", engine="cpu", scenario_id="eco", available=True, context_tokens=4096)
        self.files = dict(gguf_path="sample.gguf", engine_binary_path="llama-server.exe")
        self.launch = dict(settings=dict(engine_binary_path="llama-server.exe", context_tokens=4096,
                                         last_model_id="qwen05", upstream_url="http://127.0.0.1:18180"),
                           plan={}, audit={})

    def call(self, path, data=None, code=200):
        request = urllib.request.Request(self.url+"/api/"+path,
                                         data=json.dumps(data).encode() if data is not None else None)
        try:
            resp = local_open(request, timeout=4)
        except urllib.error.HTTPError as error:
            resp = error
        with resp:
            self.assertEqual(resp.code, code)
            return json.load(resp)

    def finish(self, phase):
        self.job.worker.join(3)
        self.assertFalse(self.job.worker.is_alive())
        result = self.call("deploy")
        self.assertEqual(result["phase"], phase, result)
        return result

    def test_reject_arbitrary_sources_and_invalid_choices(self):
        for data in ({"id": "qwen05", "url": "https://example.org"},
                     {"id": "qwen05", "download_only": "true"}, {"id": "unknown"}, {"id": []}):
            self.call("deploy", data, 400)
        self.assertEqual(self.call("deploy")["phase"], "idle")
        self.assertFalse(self.state.workspace_dir.exists())

    def test_settings_and_persistent_library(self):
        models = self.root/"模型 目录"
        models.mkdir()
        for bad in ({"model_dir": ".."}, {"model_dir": str(self.root/"absent")}, {"engine_preference": "command"},
                    {"context_limit": True}, {"context_limit": 2500}, {"idle_seconds": -1},
                    {"last_model_id": "qwen05"}, {"backend_port": 0}):
            self.call("settings", bad, 400)
        config = dict(engine_preference="cpu", model_dir=str(models), context_limit=2048, idle_seconds=0)
        self.call("settings", config)
        restored = AppState(self.root).config.get_all()
        for k, v in config.items():
            self.assertEqual(restored[k], v)
        audit = dict(os="Windows 11", cpu=dict(architecture="AMD64", name="test", physical_cores=6),
                     gpu={}, memory=dict(total_ram_mib=16384, avail_ram_mib=10000, avail_commit_mib=12000))
        with patch("lowspecllm.hardware.run_squeeze_audit", return_value=audit):
            plans = self.call("plans")
        self.assertEqual(plans["storage"]["models"], str(models))
        self.assertEqual(len(plans["plans"]), 5)
        self.assertTrue(all(p["engine"]=="cpu" and p["context_tokens"]<=2048 for p in plans["plans"]))

    def test_cancel_during_prepare_blocks_mutations(self):
        waiting, release = threading.Event(), threading.Event()

        def delay():
            waiting.set()
            release.wait(2)
            return {"plans": [self.plan]}

        with patch.object(self.job, "plans", side_effect=delay), patch.object(self.job, "_install") as install:
            self.call("deploy", {"id": "qwen05"}, 202)
            self.assertTrue(waiting.wait(1))
            self.call("deploy", {"id": "qwen05"}, 400)
            self.call("settings", {"context_limit": 2048}, 409)
            self.call("backend/stop", {}, 409)
            self.call("playground/chat", {}, 503)
            self.call("deploy/cancel", {})
            release.set()
            self.finish("cancelled")
            install.assert_not_called()

    def test_independent_download_does_not_touch_busy_model(self):
        self.state.active_model_id = "qwen8"
        self.assertTrue(self.state.guard.enter())
        self.addCleanup(self.state.guard.leave)
        with patch.object(self.state.supervisor, "running", return_value=True), \
             patch.object(self.job, "plans", return_value={"plans": [self.plan]}), \
             patch.object(self.job, "_install", return_value=self.files), \
             patch.object(self.state, "launch") as launch:
            self.call("deploy", dict(id="qwen05", download_only=True), 202)
            self.assertFalse(self.job.blocks_inference())
            self.finish("installed")
            launch.assert_not_called()
            self.assertEqual(self.state.active_model_id, "qwen8")
            self.assertEqual(self.state.guard.snapshot()["in_flight"], 1)

    def test_metal_fallback_reuses_native_mac_bundle(self):
        self.check_fallback("metal", "mac-arm64", "mac-arm64")

    def test_vulkan_fallback_and_restart(self):
        self.check_fallback("vulkan", "vulkan", "cpu")

    def check_fallback(self, compute, profile, fallback):
        sup = Mock()
        sup.stop.return_value = dict(stopped=True)
        sup.running.side_effect = lambda: self.state.active_model_id == "qwen05"
        sup.status.return_value = dict(managed_process_running=True, upstream_healthy=True)
        self.state.supervisor = sup
        with patch.object(self.job, "plans", return_value={"plans":[dict(self.plan, engine=compute, runtime_profile=profile)]}), \
             patch("lowspecllm.deployment.Installer") as installer, \
             patch.object(self.state, "launch", side_effect=[ValueError(compute), self.launch]):
            installer.return_value.status = dict(phase="ready", total=34, **self.files)
            self.call("deploy", {"id":"qwen05"}, 202)
            result = self.finish("ready")
            self.assertEqual(result["downloaded"], 34)
            self.assertEqual(result["engine"], "cpu")
            self.assertEqual([call.args[0] for call in installer.return_value.begin.call_args_list], [profile, fallback])
            self.assertEqual(AppState(self.root).config.get_all()["last_model_id"], "qwen05")
            self.assertEqual(self.call("deploy", {"id":"qwen05"}, 202)["phase"], "ready")
            self.call("backend/stop", {})
            self.assertEqual(self.call("deploy")["phase"], "idle")

    def test_failed_health_does_not_overwrite_previous_model(self):
        self.state.config.update(dict(last_model_id="qwen8", backend_port=8185))
        old = self.state.config.get_all()
        with patch.object(self.job, "plans", return_value={"plans":[self.plan]}), \
             patch.object(self.job, "_install", return_value=self.files), \
             patch.object(self.state, "launch", return_value=self.launch), \
             patch.object(self.state.supervisor, "status", return_value=dict(managed_process_running=False)), \
             patch.object(self.state.supervisor, "stop") as stop:
            self.call("deploy", {"id":"qwen05"}, 202)
            self.finish("failed")
            stop.assert_called_once()
            self.assertEqual(old, AppState(self.root).config.get_all())

    def test_cpu_mode_ignores_only_vram(self):
        guard = PressureGuard()
        sample = dict(vram_source="dxgi+pdh", vram_total_mib=4096, vram_free_mib=0,
                      ram_avail_mib=4000, commit_avail_mib=8000)
        for _ in range(2):
            guard.observe(sample)
        self.assertTrue(guard.prevent_launch(False))
        self.assertFalse(guard.prevent_launch(True))
        guard.set_cpu_mode(True)
        for _ in range(2):
            guard.observe(sample)
        self.assertEqual(guard.snapshot()["level"], "normal")
        for _ in range(2):
            guard.observe(dict(sample, commit_avail_mib=100))
        self.assertTrue(guard.prevent_launch(True))

    def test_occupied_backend_port_uses_another(self):
        with socket.socket() as occupied:
            occupied.bind(("127.0.0.1", 0))
            occupied.listen()
            preferred = occupied.getsockname()[1]
            self.assertNotIn(choose_port(preferred, 8180), (preferred, 8180))
