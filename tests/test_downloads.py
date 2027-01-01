"""Small synthetic files exercise the complete installer without internet or a GPU."""
from __future__ import annotations

import hashlib
import io
import os
from pathlib import Path
from types import SimpleNamespace
import re
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
from urllib.parse import urlsplit
import zipfile

from lowspecllm import starter
from lowspecllm.catalog import Asset, CATALOG, MODELS


def sha(data):
    return hashlib.sha256(data).hexdigest()


def response(data, start=0):
    r = io.BytesIO(data[start:])
    r.status = 206 if start else 200
    r.headers = {"Content-Length": str(len(data) - start)}
    if start:
        r.headers["Content-Range"] = f"bytes {start}-{len(data)-1}/{len(data)}"
    return r


class Downloads(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="便携 download ")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.asset = Asset("demo.gguf", 6, sha(b"123456"), "https://a.example/demo",
                           ("https://b.example/demo",))

    def test_pinned_catalog(self):
        self.assertEqual(set(CATALOG), set(MODELS))
        self.assertIs(starter.MODEL, MODELS["qwen05"])
        for key, asset in MODELS.items():
            self.assertEqual(CATALOG[key]["size"], asset.size)
            self.assertRegex(asset.sha, r"^[0-9a-f]{64}$")
            hosts = []
            for url in (asset.url, *asset.mirrors):
                parts = urlsplit(url)
                self.assertEqual(parts.scheme, "https")
                self.assertRegex(parts.path, "/resolve/[a-f0-9]{40}/" + re.escape(asset.name) + "$")
                hosts.append(parts.hostname)
            self.assertEqual(hosts, ["huggingface.co", "modelscope.cn"])

    def test_retry_another_source_and_resume(self):
        calls = []
        def opener(req, timeout):
            calls.append((req.full_url, req.get_header("Range")))
            if len(calls) == 1:
                # Connection closed before all bytes advertised by the header.
                r = response(b"123")
                r.headers["Content-Length"] = "6"
                return r
            return response(b"123456", 3)
        path = starter.download(self.asset, self.root, opener=opener)
        self.assertEqual(calls, [(self.asset.url, None), (self.asset.mirrors[0], "bytes=3-")])
        self.assertEqual(path.read_bytes(), b"123456")

    def test_cancel_preserves_partial_then_resume(self):
        raw = b"m" * 600000
        asset = Asset("m", len(raw), sha(raw), self.asset.url)
        stop = threading.Event()
        with self.assertRaises(starter.Cancelled):
            starter.download(asset, self.root, lambda *_: stop.set(),
                             lambda *a, **k: response(raw), cancel=stop)
        offset = (self.root / "m.part").stat().st_size
        self.assertTrue(0 < offset < len(raw))
        self.assertFalse((self.root / "m").exists())
        def resume(req, timeout):
            self.assertEqual(req.get_header("Range"), f"bytes={offset}-")
            return response(raw, offset)
        self.assertEqual(starter.download(asset, self.root, opener=resume).read_bytes(), raw)

    def test_cached_file_is_verified_before_reuse(self):
        file = self.root / self.asset.name
        file.write_bytes(b"ABCDEF")
        with self.assertRaisesRegex(ValueError, "校验失败"):
            starter.download(self.asset, self.root, opener=self.fail)
        self.assertEqual(file.read_bytes(), b"ABCDEF")
        file.write_bytes(b"123456")
        self.assertEqual(starter.download(self.asset, self.root, opener=self.fail), file)

    def test_low_disk_stops_before_network(self):
        with patch("lowspecllm.starter.shutil.disk_usage") as usage:
            usage.return_value.free = 1
            with self.assertRaisesRegex(ValueError, "空间不足"):
                starter.download(self.asset, self.root, opener=self.fail)

    def test_html_response_does_not_truncate_progress(self):
        part = self.root / "demo.gguf.part"
        part.write_bytes(b"123")
        r = response(b"<html>")
        r.headers["Content-Type"] = "text/html"
        with self.assertRaisesRegex(ValueError, "返回了网页"):
            starter.download(self.asset, self.root, opener=lambda *a, **k: r, attempts=1)
        self.assertEqual(part.read_bytes(), b"123")

    def test_no_plaintext_redirect_or_url_input(self):
        with self.assertRaisesRegex(ValueError, "HTTPS"):
            starter.SecureRedirect().redirect_request(None, None, 302, None, None, "http://a.example")
        installer = starter.Installer(self.root)
        for profile, model in [("cpu", "https://other.example/model"), ({}, []), ("../../", "qwen05")]:
            with self.assertRaises(ValueError):
                installer.begin(profile, model)
        self.assertEqual(installer.status["phase"], "idle")

    def test_same_volume_shares_reserve_and_does_not_create_folder(self):
        models = self.root / "自定义 路径" / "weights"
        engine = starter.ENGINES["cpu"].size + starter._TREES["cpu"][0]
        expected = starter.MODEL.size + engine + starter._RESERVE
        with patch("lowspecllm.starter.shutil.disk_usage") as usage:
            usage.return_value.free = expected - 1
            info = starter.install_info(self.root, model_dir=models)
            self.assertEqual(info["required_bytes"], expected)
            self.assertIn("空间不足", info["space_error"])
            self.assertFalse(info["model_present"])
            self.assertEqual(Path(info["gguf_path"]), models / starter.MODEL.name)
            self.assertFalse(models.exists())
            self.assertEqual(usage.call_count, 1)

    def test_two_volumes_check_each_budget_independently(self):
        models = self.root / "separate"
        models.mkdir()
        partial = models / (starter.MODEL.name + ".part")
        partial.write_bytes(b"GGUF")
        needed = {models: starter.MODEL.size - 4 + starter._RESERVE,
                  self.root: starter.ENGINES["cpu"].size + starter._TREES["cpu"][0] + starter._RESERVE}
        free = dict(needed)
        with patch("lowspecllm.starter._volume", side_effect=lambda p: (str(p), p)), \
             patch("lowspecllm.starter.shutil.disk_usage", side_effect=lambda p: SimpleNamespace(free=free[p])):
            def info():
                return starter.install_info(self.root, "cpu", "qwen05", models)
            self.assertEqual(info()["required_bytes"], sum(needed.values()))
            self.assertEqual(info()["space_error"], "")
            for folder, label in [(models, "模型盘"), (self.root, "安装盘")]:
                free[folder] -= 1
                self.assertIn(label, info()["space_error"])
                free[folder] += 1

    def test_file_in_place_of_model_folder_is_reported(self):
        wrong = self.root / "file"
        wrong.write_text("keep")
        info = starter.install_info(self.root, model_dir=wrong)
        self.assertIn("模型盘", info["space_error"])
        self.assertEqual(wrong.read_text(), "keep")

    def test_disk_estimate_uses_part_and_unpacked_engine(self):
        empty = starter.install_info(self.root)
        path = Path(empty["gguf_path"])
        path.parent.mkdir(parents=True)
        path.with_name(path.name + ".part").write_bytes(b"abc")
        exe = Path(empty["engine_binary_path"])
        exe.parent.mkdir(parents=True)
        exe.write_bytes(b"exe")
        info = starter.install_info(self.root)
        self.assertEqual(info["download_bytes"], starter.MODEL.size - 3)
        self.assertGreater(empty["required_bytes"] - info["required_bytes"], starter.ENGINES["cpu"].size)
        self.assertFalse(info["installed"])


@unittest.skipUnless(os.name == "nt" and starter.native_engine() == "cpu", "Windows x64 portable installer")
class InstallerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.installer = starter.Installer(self.root)
        archive = io.BytesIO()
        with zipfile.ZipFile(archive, "w") as z:
            z.writestr("llama-server.exe", b"stub")
        self.engine = archive.getvalue()
        self.model = b"GGUF0001"
        self.id = "test-model"
        tree = sha(b"llama-server.exe\0" + hashlib.sha256(b"stub").digest())
        for table, key, value in [
            (starter._TREES, "cpu", (4, tree)),
            (starter.ENGINES, "cpu", Asset("cpu.zip", len(self.engine), sha(self.engine), "https://a.example/cpu")),
            (starter.MODELS, self.id, Asset("model.gguf", 8, sha(self.model), "https://a.example/model")),
        ]:
            guard = patch.dict(table, {key: value})
            guard.start()
            self.addCleanup(guard.stop)

    def wait(self):
        until = time.monotonic() + 5
        while self.installer.status["phase"] == "running" and time.monotonic() < until:
            time.sleep(0.01)
        return self.installer.status

    def test_installs_then_verifies_offline_and_rejects_tampered_engine(self):
        with patch("lowspecllm.starter.urllib.request.build_opener") as build:
            build.return_value.open.side_effect = [response(self.engine), response(self.model)]
            self.installer.begin("cpu", self.id)
            s = self.wait()
            self.assertEqual(s["phase"], "ready", s)
            self.assertEqual(s["percent"], 100)
            self.assertEqual(s["total"], s["downloaded"])
            self.assertEqual(Path(s["gguf_path"]).read_bytes(), self.model)
            self.assertTrue(starter.install_info(self.root, "cpu", self.id)["installed"])
            (self.root / "workspace/downloads/cpu.zip").unlink()
            self.installer.begin("cpu", self.id)
            self.assertEqual(self.wait()["phase"], "ready")
            Path(s["engine_binary_path"]).write_bytes(b"bad")
            self.installer.begin("cpu", self.id)
            self.assertEqual(self.wait()["phase"], "failed")
            self.assertEqual(build.return_value.open.call_count, 2)

    def test_custom_model_folder_resumes_and_keeps_engine_in_app(self):
        folder = self.root / "本地模型 资料"
        folder.mkdir()
        part = folder / "model.gguf.part"
        part.write_bytes(self.model[:3])
        self.installer = starter.Installer(self.root, folder)
        with patch("lowspecllm.starter.urllib.request.build_opener") as build:
            build.return_value.open.side_effect = [response(self.engine), response(self.model, 3)]
            self.installer.begin("cpu", self.id)
            s = self.wait()
            self.assertEqual(s["phase"], "ready", s)
            self.assertEqual(build.return_value.open.call_args.args[0].get_header("Range"), "bytes=3-")
        self.assertEqual(Path(s["gguf_path"]), folder / "model.gguf")
        self.assertEqual((folder / "model.gguf").read_bytes(), self.model)
        self.assertFalse(part.exists())
        self.assertFalse((self.root / "models").exists())
        self.assertTrue(Path(s["engine_binary_path"]).is_relative_to(self.root / "runtime"))
        self.assertTrue(starter.install_info(self.root, "cpu", self.id, folder)["installed"])
        self.assertFalse(starter.install_info(self.root, "cpu", self.id)["model_present"])
        other = starter.install_info(self.root, "vulkan", self.id, folder)
        self.assertTrue(other["model_present"])
        self.assertFalse(other["installed"])

    def test_custom_model_drive_shortage_blocks_engine_fetch(self):
        folder = self.root / "other"
        self.installer = starter.Installer(self.root, folder)
        with patch("lowspecllm.starter._volume", side_effect=lambda p: (str(p), p)), \
             patch("lowspecllm.starter.shutil.disk_usage",
                   side_effect=lambda p: SimpleNamespace(free=1 if p == folder else 2 << 30)), \
             patch("lowspecllm.starter.urllib.request.build_opener") as build:
            self.installer.begin("cpu", self.id)
            s = self.wait()
            self.assertEqual(s["phase"], "failed")
            self.assertIn("模型盘", s["error"])
            build.assert_not_called()

    def test_cancel_and_repeat_begin_share_one_job(self):
        started, finish = threading.Event(), threading.Event()
        def fetch(req, timeout):
            started.set()
            finish.wait(2)
            return response(self.engine)
        with patch("lowspecllm.starter.urllib.request.build_opener") as build:
            build.return_value.open.side_effect = fetch
            self.installer.begin("cpu", self.id)
            self.assertTrue(started.wait(3))
            self.assertEqual(self.installer.begin("cpu", "qwen05")["model_id"], self.id)
            self.installer.cancel()
            finish.set()
            self.assertEqual(self.wait()["phase"], "cancelled")
            self.assertEqual(build.return_value.open.call_count, 1)
            self.assertFalse((self.root / "runtime").exists())


if __name__ == "__main__":
    unittest.main()
