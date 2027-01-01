"""DXGI/PDH, fallback inventory and native architecture. No network or driver installation."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import os
import unittest

from lowspecllm import gpu_windows as gpu, hardware as hw


def descriptor(vendor, name, size, index=1):
    return SimpleNamespace(vendor=vendor, name=name, dedicated=size << 20), (0, index)


def board(name, luid, free, vendor="NVIDIA"):
    return dict(name=name, vendor=vendor, luid=luid, vram_total_mib=8192, vram_free_mib=free,
                vram_used_mib=8192 - free, vram_source="dxgi+pdh", integrated=False,
                temperature_c=0, utilization_pct=0)


@unittest.skipIf(os.sys.platform == "darwin", "hardware selects Darwin implementation")
class WindowsGraphics(unittest.TestCase):
    def test_modern_mobile_and_discrete_fallbacks(self):
        for name in ("Qualcomm(R) Adreno(TM) X1-85 GPU", "AMD Radeon 8060S Graphics",
                     "Intel(R) Arc(TM) B390 GPU", "Intel Arc 140T", "Radeon(TM) Vega 8 Graphics",
                     "Intel UHD Graphics 620", "AMD Radeon 780M Graphics"):
            self.assertTrue(gpu.likely_integrated(name), name)
        for name in ("Intel(R) Arc(TM) B580 Graphics", "Intel Iris Xe MAX Graphics",
                     "AMD Radeon RX 7600M XT", "NVIDIA GeForce RTX 4060 Laptop GPU"):
            self.assertFalse(gpu.likely_integrated(name), name)

    def test_headless_renderer_is_not_a_gpu(self):
        soft = descriptor(0x1414, "Microsoft Basic Render Driver", 8192)
        localized = descriptor(0x1414, "Microsoft 基本呈现驱动程序", 8192, 2)
        localized[0].device = 0x008C
        self.assertEqual(gpu._summarize([soft, localized], {}, {}), [])

    def test_dxcore_classification_precedes_name_and_size(self):
        devices = [descriptor(0x1002, "Unrecognized mobile display", 16384, 1),
                   descriptor(0x10de, "Small discrete card", 512, 2),
                   descriptor(0x1414, "Virtual", 8192, 3)]
        topo = {(0, 1): dict(integrated=True), (0, 2): dict(integrated=False),
                (0, 3): dict(hardware=False)}
        rows = gpu._summarize(devices, {}, topo)
        self.assertEqual([r["integrated"] for r in rows], [True, False])
        self.assertEqual([r["topology_source"] for r in rows], ["dxcore", "dxcore"])
        self.assertTrue(all(r["vram_source"] == "unknown" and r["vram_free_mib"] == 0 for r in rows))

    def test_only_dedicated_bytes_and_correct_luid(self):
        readings = {}
        gpu._record_usage(readings, "Dedicated", "luid_0x00000000_0x00000002_phys_0", 512 << 20)
        gpu._record_usage(readings, "Shared", "luid_0x00000000_0x00000002_phys_0", 2048 << 20)
        gpu._record_usage(readings, "Dedicated", "luid_0x00000000_0x00000001_phys_0", 0)
        gpu._record_usage(readings, "Dedicated", "invalid", 99999999)
        gpu._record_usage(readings, "Dedicated", "luid_0x0_0x03_phys_0", -1)
        devices = [descriptor(0x8086, "Intel Arc A770", 16384, 2),
                   descriptor(0x1002, "AMD Radeon RX 7900 XTX", 24576, 1),
                   descriptor(0x5143, "Qualcomm Adreno X1", 2048, 3)]
        intel, amd, arm = gpu._summarize(devices, readings, {})
        self.assertEqual(intel["vram_free_mib"], 16384 - 512)
        self.assertEqual(intel["shared_used_mib"], 2048)
        self.assertEqual(amd["vram_free_mib"], 24576)
        self.assertTrue(arm["integrated"])
        self.assertEqual(arm["vendor"], "Qualcomm")
        self.assertEqual(arm["vram_source"], "unknown")

    def test_linked_or_duplicate_nodes_do_not_invent_free_vram(self):
        for index in (0, 1):
            readings = {}
            for i in (0, index):
                gpu._record_usage(readings, "Dedicated", f"luid_0x0_0x01_phys_{i}", 2 << 30)
            rows = gpu._summarize([descriptor(0x8086, "Intel Arc A750", 8192)], readings, {})
            self.assertEqual(rows[0]["vram_source"], "unknown")
            self.assertEqual(rows[0]["vram_free_mib"], 0)

    def test_discrete_merge_preserves_other_drivers(self):
        a = board("NVIDIA GeForce RTX 3050", "A", 2800)
        b = board("NVIDIA GeForce RTX 4070", "B", 4900)
        c = board("Intel Arc A770", "C", 5900, "Intel")
        d = board("AMD Radeon RX 6700", "D", 7900, "AMD")
        nv = dict(a, name="GeForce RTX 3050", vram_source="nvidia-smi", vram_free_mib=2600)
        del nv["luid"]
        cards = hw._merge_cards([a, b, c, d], [nv])
        self.assertEqual([r["luid"] for r in cards], list("DCBA"))
        self.assertEqual(cards[-1]["name"], a["name"])
        self.assertEqual(cards[-1]["vram_free_mib"], 2600)
        self.assertEqual(cards[-2]["vram_source"], "dxgi+pdh")

    def test_same_model_does_not_merge_by_index(self):
        a, b = board("RTX 4090", "A", 50), board("RTX 4090", "B", 7000)
        nv = [dict(a, vram_source="nvidia-smi"), dict(b, vram_source="nvidia-smi")]
        rows = hw._merge_cards([a, b], nv)
        self.assertTrue(all(r["vram_source"] == "dxgi+pdh" for r in rows))
        self.assertIsNone(hw._tracked_card(rows, dict(name="RTX 4090")))
        self.assertEqual(hw._tracked_card(rows, a)["vram_free_mib"], 50)
        self.assertIsNone(hw._tracked_card([b], a))

    @patch.object(hw, "_probe_nvidia_fast", return_value=([], []))
    @patch.object(hw, "_probe_static_video_controllers", return_value=([], []))
    def test_cpu_only_and_uma_avoid_double_counting(self, static, nv):
        for devices in [[], [descriptor(0x1002, "AMD Radeon 8060S Graphics", 16384)]]:
            rows = gpu._summarize(devices, {(0, 1): {"Dedicated": 50 << 20}}, {})
            with patch.object(hw, "probe_adapters", return_value=rows):
                info = hw.probe_gpus(use_cached_igpu=False)
            self.assertFalse(info["is_hybrid_dgpu_igpu"])
            self.assertIsNone(info["primary_dgpu"])
            self.assertEqual(len(info["igpus"]), len(devices))


@unittest.skipUnless(os.name == "nt", "Windows API boundary")
class WindowsNative(unittest.TestCase):
    def test_arm64_under_emulation(self):
        def emulated(handle, process, native):
            process._obj.value = 0x8664
            native._obj.value = 0xaa64
            return 1
        with patch.object(hw.ctypes.windll.kernel32, "IsWow64Process2", emulated, create=True):
            self.assertEqual(hw.native_arch(), "ARM64")
        with patch.object(hw.ctypes.windll.kernel32, "IsWow64Process2", return_value=0, create=True), \
             patch.dict(os.environ, {"PROCESSOR_ARCHITEW6432": "ARM64"}):
            self.assertEqual(hw.native_arch(), "ARM64")

    def test_missing_dxcore_and_pdh_preserve_adapter(self):
        with patch.object(gpu, "_adapters", return_value=[descriptor(0x8086, "Intel Arc B580", 12288)]), \
             patch.object(gpu, "_topology", side_effect=OSError()), patch.object(gpu, "_usage", side_effect=OSError()):
            device = gpu.probe_adapters()[0]
        self.assertEqual(device["vram_source"], "unknown")
        self.assertEqual(device["topology_source"], "heuristic")
        self.assertEqual(device["vram_total_mib"], 12288)
        self.assertEqual(device["vram_free_mib"], 0)

    def test_missing_inventory_and_bad_wmi_values(self):
        cim = '[null,{"Name":"AMD Radeon RX 7800 XT","AdapterRAM":4294967295},{"Name":"Qualcomm Adreno GPU"}]'
        with patch.object(hw, "_run_cmd", return_value=(0, cim)), patch.object(hw, "_CACHED_VIDEO", None):
            integrated, cards = hw._probe_static_video_controllers()
        self.assertEqual(integrated[0]["vendor"], "Qualcomm")
        self.assertEqual((cards[0]["vram_total_mib"], cards[0]["vram_free_mib"]), (0, 0))

    def test_driver_capability_fallback(self):
        rows = ("0, NVIDIA RTX 3070, 8192, 800, 7300, 550.00\n"
                "1, NVIDIA RTX 2070, 8192, 8090, 0, 550.00\n"
                "2, Missing, N/A, 0, 0, 550.00\n"
                "3, Bogus, 8192, -1, 8200, 550.00")
        with patch.object(Path, "is_file", return_value=True), \
             patch.object(hw, "_run_cmd", side_effect=[(2, "invalid field"), (0, rows), (0, "")]) as run:
            cards, _ = hw._probe_nvidia_fast()
        self.assertNotIn("compute_cap", run.call_args_list[1].args[0][1])
        self.assertEqual([r["vram_free_mib"] for r in cards], [7300, 0])

    def test_pinned_gpu_under_pressure_does_not_switch(self):
        a = board("Radeon RX 7900 XT", "A", 50, "AMD")
        b = board("Intel Arc A770", "B", 7500, "Intel")
        with patch.object(hw, "_MONITORED_GPU", None), patch.object(hw, "probe_adapters", return_value=[a, b]):
            hw.set_monitored_gpu(a)
            self.assertEqual(hw.probe_fast_telemetry()["vram_free_mib"], 50)
            hw.set_monitored_gpu(None)
            self.assertEqual(hw.probe_fast_telemetry()["monitored_luid"], "B")

    def test_failed_memory_queries_are_not_estimates(self):
        with patch.object(hw.ctypes.windll.kernel32, "GlobalMemoryStatusEx", return_value=0), \
             patch.object(hw.ctypes.windll.psapi, "GetPerformanceInfo", return_value=0):
            sample = hw.probe_system_memory()
        self.assertEqual((sample["avail_ram_mib"], sample["avail_commit_mib"]), (0, 0))
        self.assertEqual(sample["safe_pagelocked_pool_mib"], 0)


if __name__ == "__main__":
    unittest.main()
