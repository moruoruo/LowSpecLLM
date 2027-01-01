import unittest
from types import SimpleNamespace
from unittest.mock import patch
from lowspecllm.profiles import configure_mac_backend
from tools.compat_matrix import SAMPLES, evaluate


class Coverage(unittest.TestCase):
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
