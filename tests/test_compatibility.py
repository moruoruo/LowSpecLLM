import unittest
from types import SimpleNamespace
from unittest.mock import patch
from lowspecllm.profiles import configure_mac_backend
from tools.compat_matrix import SAMPLES, evaluate


class Coverage(unittest.TestCase):
    def test_arm_instruction_error_precedes_weight_download(self):
        import tempfile
        from pathlib import Path
        from lowspecllm import starter
        with tempfile.TemporaryDirectory() as temp:
            installer = starter.Installer(temp)
            info = starter.install_info(temp, "win-arm64")
            binary = Path(info["engine_binary_path"])
            binary.parent.mkdir(parents=True)
            binary.write_bytes(b"fixture")
            with patch.object(starter, "_verify_engine") as verify, patch.object(starter, "download") as fetch, \
                 patch("subprocess.run", return_value=SimpleNamespace(returncode=0xC000001D)):
                installer._install("win-arm64", "qwen05")
            verify.assert_called_once()
            fetch.assert_not_called()
            self.assertIn("指令", installer.status["error"])

    def test_resource_matrix(self):
        rows = list(evaluate())
        self.assertEqual(len(rows), 16 * len(SAMPLES))
        self.assertEqual({r[12] for r in rows}, {"cpu", "metal", "vulkan", ""})

    def test_metal_uses_shared_budget_and_verified_device(self):
        plan = dict(tier_mode="cpu", argv=["llama-server", "-ngl", "0"], simulation=dict(host_memory_budget=4096))
        with patch("subprocess.run", return_value=SimpleNamespace(returncode=0, stdout="  MTL0: Apple GPU")):
            configure_mac_backend(plan, "metal")
        self.assertEqual(plan["argv"][2:], ["99", "--device", "MTL0"])
        self.assertEqual(plan["simulation"]["host_memory_budget"], 4096)
        self.assertEqual(plan["tier_mode"], "metal_shared")

    def test_mac_prefill_preserves_context_and_smaller_batches(self):
        for version, arch, initial, expected in [
            ("15.3.2", "arm64", "128", "16"), ("14.6", "arm64", "512", "16"),
            ("15.4", "arm64", "8", "8"), ("26.5.1", "arm64", "128", "128"),
            ("15.3.2", "x86_64", "128", "128"), ("", "arm64", "128", "128")
        ]:
            for backend in ("cpu", "metal"):
                args = ["llama-server", "-c", "4096", "-b", "512", "-ub", initial, "-ngl", "0"]
                plan = dict(tier_mode="cpu", argv=args, simulation={})
                with self.subTest(version=version, arch=arch, backend=backend, initial=initial), \
                     patch("platform.mac_ver", return_value=(version, (), "")), \
                     patch("lowspecllm.macos.native_arch", return_value=arch):
                    configure_mac_backend(plan, backend, probe=False)
                    self.assertEqual(args[1:7], ["-c", "4096", "-b", "512", "-ub", expected])

    def test_missing_metal_or_overflow(self):
        plan = dict(tier_mode="cpu", argv=["llama-server", "-ngl", "0"])
        with patch("subprocess.run", return_value=SimpleNamespace(returncode=0, stdout="no devices")):
            with self.assertRaisesRegex(ValueError, "Metal"):
                configure_mac_backend(plan, "metal")
        configure_mac_backend(plan, "cpu")
        self.assertEqual(plan["argv"][-2:], ["--device", "none"])
        plan = dict(tier_mode="overflow")
        configure_mac_backend(plan, "metal")
        self.assertEqual(plan["tier_mode"], "overflow")
