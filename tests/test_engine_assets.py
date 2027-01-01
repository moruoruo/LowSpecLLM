"""Offline engine-selection and unpacking checks. Never launch foreign binaries."""
from __future__ import annotations

import hashlib
import io
import os
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from lowspecllm import starter
from lowspecllm.engine_assets import ENGINES, TREES, engine_layout, native_engine, platform_engine


class Selection(unittest.TestCase):
    def test_platform_selection(self):
        for system, arch, expected in (
            ("Windows 11", "AMD64", "cpu"), ("windows", "x86_64", "cpu"),
            ("Windows 11", "ARM64", "win-arm64"), ("Windows", "aarch64", "win-arm64"),
            ("Darwin", "arm64", "mac-arm64"), ("macOS 14.4", "aarch64", "mac-arm64"),
            ("macOS 13.3", "x86_64", "mac-x64"), ("Darwin", "x64", "mac-x64"),
            ("Windows", "i386", ""), ("Linux", "x86_64", ""), ("macOS", "arm", ""),
        ):
            with self.subTest(system=system, arch=arch):
                self.assertEqual(platform_engine(system, arch), expected)

    def test_use_native_arch_not_process_arch(self):
        with patch("lowspecllm.engine_assets.platform.system", return_value="Darwin"), \
             patch("lowspecllm.hardware.native_arch", return_value="arm64"):
            self.assertEqual(native_engine(), "mac-arm64")
        with patch("lowspecllm.engine_assets.platform.system", return_value="Windows"), \
             patch("lowspecllm.hardware.native_arch", return_value="ARM64"):
            self.assertEqual(native_engine(), "win-arm64")

    def test_foreign_engine_blocked_before_download(self):
        with patch("lowspecllm.starter.native_engine", return_value="mac-arm64"), \
             patch("lowspecllm.starter.download") as download:
            for profile in ("mac-x64", "cpu", "vulkan", "win-arm64"):
                with self.assertRaisesRegex(ValueError, "不匹配"):
                    starter.Installer(Path.cwd()).begin(profile)
            download.assert_not_called()

    def test_native_paths_and_manifest_pins(self):
        self.assertEqual(set(ENGINES), set(TREES))
        with tempfile.TemporaryDirectory() as tmp:
            for profile, asset in ENGINES.items():
                with self.subTest(profile=profile):
                    path = Path(starter.install_info(tmp, profile)["engine_binary_path"])
                    self.assertEqual(path.parent.parent, Path(tmp) / "runtime")
                    self.assertTrue(asset.url.startswith("https://github.com/ggml-org/llama.cpp/releases/download/"))
                    self.assertTrue(asset.url.endswith("/" + asset.name))
                    self.assertRegex(asset.sha, r"^[0-9a-f]{64}$")
                    self.assertRegex(TREES[profile][1], r"^[0-9a-f]{64}$")
                    self.assertGreater(TREES[profile][0], asset.size)
                    if profile.startswith("mac-"):
                        self.assertEqual(path.name, "llama-server")
                        self.assertEqual(path.parent.name + ".tar.gz", asset.name)
                    else:
                        self.assertEqual(path.name, "llama-server.exe")
                        self.assertEqual(path.parent.name + ".zip", asset.name)


class Unpack(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="安装 验证 ")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.runtime = self.root / "runtime"
        self.tar = self.root / ENGINES["mac-arm64"].name
        self.bundle = "llama-b13689/"
        self.entries = [
            ("llama-server", b"mock"),
            ("libtest.dylib", "libtest.1.dylib"),
            ("libtest.1.dylib", "libtest.1.2.dylib"),
            ("libtest.1.2.dylib", b"library"),
        ]

    def make_tar(self, entries):
        with tarfile.open(self.tar, "w:gz") as tar:
            folder = tarfile.TarInfo(self.bundle)
            folder.type = tarfile.DIRTYPE
            tar.addfile(folder)
            for name, value in entries:
                entry = tarfile.TarInfo(self.bundle + name)
                if isinstance(value, str):
                    entry.type = tarfile.SYMTYPE
                    entry.linkname = value
                    tar.addfile(entry)
                elif value is None:
                    entry.type = tarfile.FIFOTYPE
                    tar.addfile(entry)
                else:
                    entry.size = len(value)
                    entry.mode = 0o644
                    tar.addfile(entry, io.BytesIO(value))

    def test_mac_alias_chain_verified_and_no_external_links(self):
        self.make_tar(self.entries)
        server = starter.unpack_engine(self.tar, self.runtime)
        self.assertEqual(server.name, "llama-server")
        if os.name == "posix":
            self.assertTrue(os.access(server, os.X_OK))
        for name, _ in self.entries[1:]:
            self.assertFalse((server.parent / name).is_symlink())
            self.assertEqual((server.parent / name).read_bytes(), b"library")
        manifest = hashlib.sha256()
        for name, _ in sorted(self.entries):
            data = b"mock" if name == "llama-server" else b"library"
            manifest.update(name.encode() + b"\0" + hashlib.sha256(data).digest())
        with patch.dict(TREES, {"mac-arm64": (25, manifest.hexdigest())}):
            starter._verify_engine(server.parent, "mac-arm64", None)
            (server.parent / "libtest.1.dylib").write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "校验失败"):
                starter._verify_engine(server.parent, "mac-arm64", None)

    def test_alias_fallback_if_filesystem_has_no_hardlinks(self):
        self.make_tar(self.entries)
        with patch("lowspecllm.starter.os.link", side_effect=OSError("no hardlinks")):
            path = starter.unpack_engine(self.tar, self.runtime)
        self.assertEqual((path.parent / "libtest.dylib").read_bytes(), b"library")

    def test_reject_invalid_tar_without_partial_install(self):
        for entry in (
            ("../extra", b"data"), ("nested/file", b"data"), ("bad", None),
            ("LLAMA-SERVER", b"duplicate"), ("lib.dylib", "../escape.dylib"),
            ("lib.dylib", "/tmp/file.dylib"), ("lib.dylib", "missing.dylib"),
            ("lib.dylib", "lib.dylib"), ("lib.dylib", "llama-server"),
            ("lib.dylib", r"..\escape.dylib"),
        ):
            with self.subTest(entry=entry):
                self.make_tar([*self.entries, entry])
                with self.assertRaises(ValueError):
                    starter.unpack_engine(self.tar, self.runtime)
                self.assertFalse((self.runtime / engine_layout(self.tar.name)[0]).exists())
                self.assertFalse((self.root / "extra").exists())

    def test_arm_windows_layout_and_no_zip_links(self):
        zip_path = self.root / ENGINES["win-arm64"].name
        with zipfile.ZipFile(zip_path, "w") as z:
            z.writestr("llama-server.exe", b"test")
        server = starter.unpack_engine(zip_path, self.runtime)
        self.assertEqual(server.parent.name, zip_path.stem)
        self.assertEqual(server.read_bytes(), b"test")
        with zipfile.ZipFile(zip_path, "a") as z:
            entry = zipfile.ZipInfo("mock.dll")
            entry.create_system = 3
            entry.external_attr = 0o120777 << 16
            z.writestr(entry, b"../x")
        with self.assertRaisesRegex(ValueError, "特殊条目"):
            starter.unpack_engine(zip_path, self.runtime)


if __name__ == "__main__":
    unittest.main()
