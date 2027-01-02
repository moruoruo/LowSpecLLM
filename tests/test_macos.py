"""Darwin fixtures run on Windows or macOS, without touching machine preferences."""
import ctypes as C
import json
import subprocess
import unittest
from unittest.mock import patch

from lowspecllm import macos as mac


class MacProbes(unittest.TestCase):
    def setUp(self):
        mac._intel_adapters.cache_clear()
        self.addCleanup(mac._intel_adapters.cache_clear)
        self.cpu = "arm64"
        self.sys = {"machdep.cpu.brand_string": b"Apple M2\0", "hw.memsize": 16 << 30,
                    "hw.logicalcpu": 8, "hw.physicalcpu": 8}
        for mocked in (
            patch.object(mac.platform, "machine", side_effect=lambda: self.cpu),
            patch.object(mac.platform, "mac_ver", return_value=("14.5", (), "arm64")),
            patch.object(mac, "_sysctl", side_effect=self.read),
            patch.object(mac, "_host", return_value=None),
        ):
            mocked.start()
            self.addCleanup(mocked.stop)

    def read(self, name):
        value = self.sys.get(name, b"")
        return value.to_bytes(8 if name == "hw.memsize" else 4, "little") if isinstance(value, int) else value

    def test_rosetta_unified_memory_counted_once(self):
        self.cpu = "x86_64"
        self.sys["sysctl.proc_translated"] = 1
        with patch.object(mac, "_mach_sample", return_value=(16384, 65536, 131072)), \
                patch.object(mac, "_run", side_effect=AssertionError("expensive process spawned")):
            audit = mac.run_squeeze_audit()
            status = mac.probe_fast_telemetry()
        self.assertEqual(audit["os"], "macOS 14.5")
        self.assertEqual(audit["cpu"]["architecture"], "arm64")
        self.assertTrue(audit["cpu"]["translated"])
        self.assertEqual(audit["engine_error"], "")
        self.assertTrue(audit["gpu"]["unified_memory"])
        self.assertIsNone(audit["gpu"]["primary_dgpu"])
        self.assertEqual(status["ram_total_mib"], 16384)
        self.assertEqual(status["ram_avail_mib"], 3072)
        self.assertEqual(status["vram_free_mib"], 0)
        self.assertEqual(status["commit_avail_mib"], 3072)
        self.assertEqual(status["commit_source"], "ram_estimate")
        self.assertEqual(status["safe_pagelocked_pool_mib"], 0)
        json.dumps(audit, allow_nan=False)
        json.dumps(status, allow_nan=False)

    def test_mac_engine_version_boundary(self):
        for arch in ("arm64", "x86_64"):
            self.sys.update({"hw.optional.avx2_0": 1, "hw.optional.fma": 1})
            for version in ("", "13.2.1", "not a version", "12.7"):
                self.assertIn("13.3", mac._engine_error(version, arch))
            for version in ("13.3", "13.10.1", "26.0"):
                self.assertEqual(mac._engine_error(version, arch), "")
        self.assertTrue(mac._engine_error("14.2", "unknown"))

    def test_intel_engine_requires_both_instruction_sets(self):
        self.cpu = "x86_64"
        with patch.object(mac, "_run", return_value=""):
            self.assertIn("AVX2", mac.run_squeeze_audit()["engine_error"])
            for avx, fma in ((1, 0), (0, 1), (1, 1)):
                self.sys.update({"hw.optional.avx2_0": avx, "hw.optional.fma": fma})
                self.assertEqual(bool(mac.run_squeeze_audit()["engine_error"]), not (avx and fma))

    def test_mach_word_offsets_and_page_size(self):
        class Host:
            def host_statistics64(self, port, flavor, output, length):
                self.called = (port, flavor)
                words = C.cast(output, C.POINTER(C.c_uint32))
                words[0], words[1], words[2], words[3] = 262144, 100000, 524288, 42
                # speculative_count is already included in free_count.
                words[23] = 65536
                C.cast(length, C.POINTER(C.c_uint32))[0] = 40
                return 0

        host = Host()
        with patch.object(mac, "_host", return_value=(host, 7, 4096)):
            result = mac.probe_system_memory()
        self.assertEqual(host.called, (7, 4))
        self.assertEqual(result["free_ram_mib"], 1024)
        self.assertEqual(result["avail_ram_mib"], 3072)
        self.assertEqual(result["memory_source"], "host_statistics64")

    def test_vm_stat_on_translated_process_uses_native_tool(self):
        self.cpu = "x86_64"
        self.sys["sysctl.proc_translated"] = 1
        output = """Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                               32768.
Pages speculative:                        32768.
Pages inactive:                           65536.
Pages purgeable:                          65536.
File-backed pages:                       131072.
"""
        with patch.object(mac, "_run", return_value=output) as command:
            mem = mac.probe_system_memory()
        self.assertEqual(command.call_args.args[0], ["/usr/bin/arch", "-arm64", "/usr/bin/vm_stat"])
        self.assertEqual(mem["avail_ram_mib"], 2048)
        self.assertEqual(mem["memory_source"], "vm_stat")

    def test_missing_or_invalid_measurements_fail_closed(self):
        with patch.object(mac, "_run", return_value="Pages free: 200."):
            self.assertEqual(mac.probe_system_memory()["avail_ram_mib"], 0)
        self.sys.pop("hw.memsize")
        with patch.object(mac, "_mach_sample", return_value=(4096, 1000000, 2000000)):
            mem = mac.probe_system_memory()
        self.assertEqual(mem["avail_ram_mib"], 0)
        self.assertEqual(mem["avail_commit_mib"], 0)

    def test_intel_discrete_inventory_not_in_budget_and_cached(self):
        self.cpu = "x86_64"
        self.sys["machdep.cpu.brand_string"] = b"Intel Core i7"
        fixtures = {"SPDisplaysDataType": [
            {"sppci_model": "Intel Iris Plus", "_name": "Integrated"},
            {"_name": "AMD Radeon Pro 5500M", "spdisplays_vram": "8 GB"},
        ]}
        with patch.object(mac, "_run", return_value=json.dumps(fixtures)) as spy, \
                patch.object(mac, "_mach_sample", return_value=(4096, 65536, 65536)):
            audit = mac.run_squeeze_audit()
            gpu = audit["gpu"]
            self.assertFalse(gpu["unified_memory"])
            self.assertEqual(audit["cpu"]["architecture"], "x86_64")
            self.assertEqual(gpu["dgpus"][0]["vendor"], "AMD")
            self.assertEqual(gpu["igpus"][0]["vendor"], "Intel")
            self.assertIsNone(gpu["primary_dgpu"])
            gpu["igpus"][0]["name"] = "modified"
            telemetry = mac.probe_fast_telemetry()
            self.assertEqual(telemetry["adapters"][0]["name"], "Intel Iris Plus")
            self.assertEqual(telemetry["vram_total_mib"], 0)
            self.assertEqual(spy.call_count, 1)

    def test_unavailable_display_inventory_and_timeouts(self):
        self.cpu = "x86_64"
        with patch.object(mac.subprocess, "run", side_effect=subprocess.TimeoutExpired("mac", 2)):
            self.assertEqual(mac.probe_gpus()["igpus"], [])
            self.assertEqual(mac.probe_system_memory()["memory_source"], "unknown")

    def test_picker_never_interpolates_paths(self):
        with patch.object(mac, "_run", return_value="/tmp/测试 模型.gguf\n") as command:
            initial = "/tmp/中文测\"试"
            with patch.object(mac.Path, "is_dir", return_value=True), patch.object(mac.Path, "is_absolute", return_value=True):
                self.assertEqual(mac.open_native_file_dialog("gguf", initial), "/tmp/测试 模型.gguf")
            argv = command.call_args.args[0]
            self.assertEqual(argv[:2], ["/usr/bin/osascript", "-e"])
            self.assertNotIn("中文测", argv[2])
            self.assertIn("中文测", argv[-1])
            self.assertEqual(mac.open_native_file_dialog("not a picker"), "")
            self.assertEqual(command.call_count, 1)


if __name__ == "__main__":
    unittest.main()
