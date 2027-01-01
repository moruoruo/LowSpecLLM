"""Windows catalog selection and launcher regression tests. No network or external programs."""
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from lowspecllm.catalog import CATALOG, MODELS
from lowspecllm.discovery import compile_scenario_plan
from lowspecllm.gguf_inspector import build_preset_model_profile
from lowspecllm.gpu_windows import likely_integrated
from lowspecllm.profiles import _model, match_vulkan, recommend


def hardware(total=16384, free=9400, commit=14200, gpu=None):
    return dict(os="Windows 11", cpu=dict(physical_cores=6, architecture="AMD64"),
                gpu=dict(primary_dgpu=gpu, igpus=[]),
                memory=dict(total_ram_mib=total, avail_ram_mib=free, avail_commit_mib=commit))


def discrete(name="NVIDIA GeForce RTX 4060 Laptop GPU", free=7100):
    return dict(name=name, vram_total_mib=8192, vram_free_mib=free, vram_source="dxgi+pdh")


def install_fixture(root, engine, key, model_dir=None):
    return dict(installed=False, model_present=False, space_error="", download_bytes=CATALOG[key]["size"] + 30_000_000,
                required_bytes=CATALOG[key]["size"] + 380_000_000)


class CatalogPlanner(unittest.TestCase):
    def setUp(self):
        self.installer = patch("lowspecllm.starter.install_info", side_effect=install_fixture)
        self.mock_installer = self.installer.start()
        self.addCleanup(self.installer.stop)

    def plans(self, sample):
        output = recommend(sample, Path.cwd())
        self.assertEqual({p["id"] for p in output}, set(MODELS))
        self.assertEqual(sum(p["recommended"] for p in output), int(any(p["available"] for p in output)))
        for p in output:
            self.assertTrue(p["reason"] and p["benefit"] and p["tradeoff"] and p["source"])
            self.assertLessEqual(p["download_bytes"], p["required_bytes"])
        return output

    def test_cpu_choice_by_free_memory(self):
        tiny = self.plans(hardware(3900, 2200, 3000))
        self.assertEqual([p["id"] for p in tiny if p["available"]], ["qwen05"])
        budget = self.plans(hardware(7900, 3700, 6000))
        self.assertEqual([p["id"] for p in budget if p["available"]], ["qwen15", "qwen05"])
        self.assertTrue(all(p["engine"] == "cpu" for p in budget))
        self.assertEqual(self.plans(hardware())[0]["id"], "qwen4")

    def test_uma_unknown_and_zero_are_not_discrete_capacity(self):
        for label in ["AMD Radeon 890M Graphics", "AMD Radeon(TM) 8060S Graphics",
                      "Intel(R) Arc(TM) 140V GPU", "Intel(R) Iris(R) Xe Graphics"]:
            self.assertTrue(likely_integrated(label), label)
        for card in [dict(discrete(), integrated=True), dict(discrete(), vram_source="unknown"), discrete(free=0)]:
            hw = hardware(gpu=card)
            self.assertTrue(all(p["engine"] == "cpu" for p in self.plans(hw)))
            hw["gpu"].update(igpus=[card], primary_dgpu=None)
            self.assertTrue(all(p["engine"] == "cpu" for p in self.plans(hw)))

    def test_vendors_and_independent_cpu_choice(self):
        for name in ["AMD Radeon RX 7800 XT", "Intel(R) Arc(TM) A770 Graphics", "NVIDIA GeForce RTX 4060"]:
            self.assertFalse(likely_integrated(name), name)
            plans = self.plans(hardware(gpu=discrete(name)))
            self.assertEqual(plans[0]["id"], "qwen8")
            self.assertEqual(plans[0]["engine"], "vulkan")
            self.assertTrue(any(p["engine"] == "cpu" and p["available"] for p in plans))
        large = dict(discrete(free=15000), vram_total_mib=16384)
        self.assertEqual(self.plans(hardware(gpu=large))[0]["id"], "qwen14")

    def test_unknown_memory_unsupported_os_or_low_space(self):
        for hw in [hardware(free=0), hardware(commit=0), hardware(total=0), hardware(commit=1750),
                   dict(hardware(), os="Linux"), dict(hardware(), cpu=dict(architecture="ARM64"))]:
            self.assertFalse(any(p["available"] for p in self.plans(hw)))
        self.mock_installer.side_effect = lambda *a, **kw: dict(install_fixture(*a, **kw), space_error="安装盘空间不足。")
        self.assertTrue(all("安装盘" in p["reason"] for p in self.plans(hardware())))

    def test_preferences_and_model_volume(self):
        folder = Path.cwd() / "本机 模型"
        self.mock_installer.side_effect = lambda *a, **kw: dict(install_fixture(*a, **kw), model_present=True)
        plans = recommend(hardware(gpu=discrete()), Path.cwd(), dict(
            engine_preference="cpu", context_limit=2048, model_dir=str(folder)))
        self.assertTrue(all(p["engine"] == "cpu" and p["context_tokens"] == 2048 for p in plans))
        self.assertTrue(all(p["model_present"] and not p["installed"] for p in plans))
        self.assertTrue(all(c.kwargs["model_dir"] == folder for c in self.mock_installer.call_args_list))

    def test_local_files_before_network(self):
        def offline(root, engine, key, model_dir=None):
            if key == "qwen05":
                return dict(installed=True, model_present=True, space_error="", download_bytes=0, required_bytes=256 << 20)
            return install_fixture(root, engine, key)
        self.mock_installer.side_effect = offline
        plans = self.plans(hardware(gpu=discrete()))
        self.assertTrue(plans[0]["installed"])
        self.assertEqual(plans[0]["download_bytes"], 0)

    def test_plans_agree_with_launch_guard(self):
        for hw in (hardware(7900, 3600, 6600), hardware(gpu=discrete()), hardware(gpu=discrete(free=2250))):
            for p in self.plans(hw):
                if not p["available"]:
                    continue
                model = _model(p["id"], CATALOG[p["id"]])
                sample = hw if p["engine"] == "vulkan" else dict(hw, gpu={})
                launch = compile_scenario_plan(p["scenario_id"], model, sample, "llama.cpp",
                                               context_limit=p["context_tokens"])
                self.assertNotEqual(launch["tier_mode"], "overflow")
                self.assertEqual(launch["simulation"]["context_tokens"], p["context_tokens"])
                self.assertNotIn("--spec-type", launch["argv"])
                if p["engine"] == "cpu":
                    self.assertEqual(launch["tier_mode"], "cpu")


class LaunchTests(unittest.TestCase):
    @patch("lowspecllm.profiles.subprocess.run")
    def test_vulkan_order_not_assumed(self, command):
        name = "Intel(R) Arc(TM) A770 Graphics"
        hw = hardware(gpu=discrete(name))
        line = "  Vulkan2: Intel Arc A770 Graphics (7900 MiB, 5800 MiB free)\n"
        command.return_value = SimpleNamespace(returncode=0, stdout="  Vulkan0: Intel UHD (16384 MiB, 15000 MiB free)\n" + line)
        actual = match_vulkan(hw, "llama-server.exe")
        self.assertEqual(actual["gpu"]["primary_dgpu"]["vram_free_mib"], 5800)
        self.assertEqual(hw["gpu"]["primary_dgpu"]["vram_free_mib"], 7100)
        plan = compile_scenario_plan("fast", _model("qwen4", CATALOG["qwen4"]), actual,
                                     "llama.cpp", context_limit=8192)
        self.assertIn("Vulkan2", plan["argv"])
        for output in ("", line + line, line.replace("5800", "50")):
            command.return_value = SimpleNamespace(returncode=0, stdout=output)
            with self.assertRaises(ValueError):
                match_vulkan(hw, "llama-server.exe")

    def test_catalog_qwen3_and_limits(self):
        for key in ("qwen4", "qwen8", "qwen14"):
            model = dict(_model(key, CATALOG[key]), architecture="qwen3", path=MODELS[key].name)
            plan = compile_scenario_plan("productivity", model, hardware(gpu=discrete()), "llama.cpp",
                                         context_limit=4096)
            self.assertIn("--reasoning", plan["argv"])
            self.assertIn("--reasoning", plan["powershell_command"])
            self.assertEqual(plan["simulation"]["context_tokens"], 4096)
            self.assertEqual(plan["resolved_kv_quant"], "f16")
        model.update(path="custom.gguf")
        self.assertNotIn("--reasoning", compile_scenario_plan("fast", model, hardware(), "llama.cpp")["argv"])
        with self.assertRaises(ValueError):
            compile_scenario_plan("fast", model, hardware(), "llama.cpp", context_limit=0)

    def test_no_gpu_moe_cpu_only(self):
        moe = build_preset_model_profile("qwen3-30b-a3b-q4km")
        hw = hardware(65536, 42000, 43000)
        hw["cpu"]["physical_cores"] = 1
        plan = compile_scenario_plan("fast", moe, hw, "llama.cpp", context_limit=4096)
        self.assertEqual(plan["tier_mode"], "cpu")
        self.assertEqual(plan["optimal_threads"], 1)
        self.assertEqual(plan["argv"][plan["argv"].index("-ngl") + 1], "0")
        self.assertEqual(plan["simulation"]["vram_budget"]["allocated_total_mib"], 0)
        self.assertEqual(compile_scenario_plan("fast", moe, hw, "strata")["tier_mode"], "overflow")


if __name__ == "__main__":
    unittest.main()
