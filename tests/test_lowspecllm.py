"""Comprehensive unit, edge-case, security, registry-sandbox, streaming SSE,
ReAct playground, and real-hardware integration test suite for LowSpecLLM v0.2.
"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import struct
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request

from lowspecllm.autopilot import BackendSupervisor, compile_launch_plan
from lowspecllm.bench import (
    export_shareable_recipe,
    load_seed_recipes,
    run_productivity_benchmark,
)
from lowspecllm.config_store import ConfigStore
from lowspecllm.gguf_inspector import (
    build_preset_model_profile,
    inspect_gguf_file,
    run_pareto_autotune_matrix,
    scan_directory_for_ggufs,
    simulate_memory_budget,
)
from lowspecllm.hardware import (
    apply_igpu_preferences,
    classify_hardware_tier,
    export_igpu_offload_scripts,
    probe_fast_telemetry,
    read_windows_gpu_preferences,
    restore_igpu_preferences,
    run_squeeze_audit,
)
from lowspecllm.quant_armor import (
    META_CALL_TOOL_NAME,
    QuantArmorStats,
    StreamingToolCallAssembler,
    ToolTagStreamFilter,
    armor_non_streaming_response,
    clear_spill_cache,
    execute_playground_tool,
    extract_and_strip_inline_tool_calls,
    heal_fuzzy_json_arguments,
    list_spill_cache,
    prepare_armored_request,
    slim_tools_for_kv_cache,
)
from lowspecllm.server import AppState, _make_handler


def _pack_gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _pack_tensor_info(name: str, dims: list[int], ggml_type: int, offset: int = 0) -> bytes:
    out = [_pack_gguf_str(name), struct.pack("<I", len(dims))]
    for d in dims:
        out.append(struct.pack("<Q", d))
    out.append(struct.pack("<IQ", ggml_type, offset))
    return b"".join(out)


def _write_synthetic_moe_gguf_with_tensors(path: Path) -> None:
    """Create a valid GGUF v3 binary file with BOTH KV metadata AND Tensor Info Directory."""
    kvs: list[bytes] = [
        _pack_gguf_str("general.architecture") + struct.pack("<I", 8) + _pack_gguf_str("qwen4exp"),
        _pack_gguf_str("general.name") + struct.pack("<I", 8) + _pack_gguf_str("Synthetic-Qwen4-MoE"),
        _pack_gguf_str("qwen4exp.block_count") + struct.pack("<II", 4, 4),
        _pack_gguf_str("qwen4exp.context_length") + struct.pack("<II", 4, 524288),
        _pack_gguf_str("qwen4exp.expert_count") + struct.pack("<II", 4, 64),
        _pack_gguf_str("qwen4exp.expert_used_count") + struct.pack("<II", 4, 4),
    ]
    # 4 tensors: 3 recurrent GDN layers (blk.0, blk.1, blk.2), 1 full attention layer (blk.3),
    # plus a large routed expert tensor in IQ4_XS (ggml_type=23) and smaller trunk tensor in Q6_K (14)
    tensors: list[bytes] = [
        _pack_tensor_info("blk.0.gdn_in.weight", [256, 256], 14),
        _pack_tensor_info("blk.1.ssm_in.weight", [256, 256], 14),
        _pack_tensor_info("blk.2.gdn_out.weight", [256, 256], 14),
        _pack_tensor_info("blk.3.attn_k.weight", [256, 256], 14),
        _pack_tensor_info("blk.3.ffn_gate_exps.weight", [2048, 2048], 23),  # IQ4_XS dominant routed experts
    ]
    header = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs)) + b"".join(kvs) + b"".join(tensors)
    # Pad file size to 10 MiB so MiB calculations have realistic non-zero weight size
    path.write_bytes(header + b"\x00" * (10 * 1024 * 1024 - len(header)))


class LowSpecLLMComprehensiveTests(unittest.TestCase):
    def test_01_real_hardware_squeeze_audit_and_fast_telemetry(self) -> None:
        audit = run_squeeze_audit()
        if audit["os"].startswith("macOS"):
            self.assertIsNone(audit["squeeze_score"])
            self.assertEqual(audit["memory"]["commit_source"], "ram_estimate")
            self.assertEqual(audit["memory"]["avail_commit_mib"], audit["memory"]["avail_ram_mib"])
        else:
            self.assertGreaterEqual(audit["squeeze_score"], 20)
            self.assertLessEqual(audit["squeeze_score"], 100)
        self.assertGreater(audit["memory"]["total_ram_mib"], 1024)

        t0 = time.perf_counter()
        fast = probe_fast_telemetry()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertIn("vram_free_mib", fast)
        self.assertIn("safe_pagelocked_pool_mib", fast)
        self.assertLess(elapsed_ms, 1500.0)

        # Tier boundary classification checks
        self.assertEqual(classify_hardware_tier(12288, 32768, True)["tier_id"], "tier_1_plus")
        self.assertEqual(classify_hardware_tier(8188, 32768, True)["tier_id"], "tier_1")
        self.assertEqual(classify_hardware_tier(6144, 16384, True)["tier_id"], "tier_2")
        self.assertEqual(classify_hardware_tier(4096, 16384, False)["tier_id"], "tier_3")

    def test_02_safe_igpu_registry_apply_and_restore_sandbox(self) -> None:
        if os.name != "nt":
            self.skipTest("Windows registry test only runs on Windows")

        import winreg

        sandbox_key = r"Software\LowSpecLLM_UnitTest_Sandbox\UserGpuPreferences"
        try:
            with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, sandbox_key, 0, winreg.KEY_SET_VALUE) as k:
                winreg.SetValueEx(k, r"C:\Existing\App.exe", 0, winreg.REG_SZ, "GpuPreference=2;")

            with tempfile.TemporaryDirectory() as td:
                bdir = Path(td)
                res_apply = apply_igpu_preferences(
                    [r"C:\Existing\App.exe", r"C:\NewBrowser\edge.exe"],
                    backup_dir=bdir,
                    reg_subkey=sandbox_key,
                )
                self.assertEqual(res_apply["applied_count"], 2)
                after_apply = read_windows_gpu_preferences(reg_subkey=sandbox_key)
                self.assertEqual(after_apply[r"C:\Existing\App.exe"], "GpuPreference=1;")
                self.assertEqual(after_apply[r"C:\NewBrowser\edge.exe"], "GpuPreference=1;")

                res_restore = restore_igpu_preferences(backup_dir=bdir, reg_subkey=sandbox_key)
                self.assertEqual(res_restore["restored_values"], 1)
                self.assertEqual(res_restore["removed_added_values"], 1)

                after_restore = read_windows_gpu_preferences(reg_subkey=sandbox_key)
                self.assertEqual(after_restore.get(r"C:\Existing\App.exe"), "GpuPreference=2;")
                self.assertNotIn(r"C:\NewBrowser\edge.exe", after_restore)
        finally:
            try:
                winreg.DeleteKey(winreg.HKEY_CURRENT_USER, sandbox_key)
                winreg.DeleteKey(winreg.HKEY_CURRENT_USER, r"Software\LowSpecLLM_UnitTest_Sandbox")
            except OSError:
                pass

    def test_03_gguf_tensor_directory_exact_moe_and_hybrid_layers(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shard1 = root / "qwen4-test-00001-of-00002.gguf"
            shard2 = root / "qwen4-test-00002-of-00002.gguf"
            mmproj = root / "mmproj-qwen4-bf16.gguf"
            _write_synthetic_moe_gguf_with_tensors(shard1)
            _write_synthetic_moe_gguf_with_tensors(shard2)
            mmproj.write_bytes(b"\x00" * (3 * 1024 * 1024))

            info = inspect_gguf_file(shard1)
            self.assertEqual(info["sizing_source"], "exact_tensor_directory")
            self.assertEqual(info["dominant_quant"], "IQ4_XS")
            self.assertTrue(info["is_moe"])
            self.assertEqual(info["block_count"], 4)
            # Only blk.3 had attn_k while blk.0..2 were GDN/SSM!
            self.assertEqual(info["full_attention_layers"], 1)
            self.assertEqual(info["total_weight_mib"], 20)
            self.assertGreater(info["routed_experts_mib"], info["trunk_vram_mib"])
            self.assertEqual(info["companion_mmproj_mib"], 3)

            # Directory scanner should return ONLY primary shard1 (skipping shard2 & mmproj)
            scanned = scan_directory_for_ggufs(root)
            self.assertEqual(len(scanned), 1)
            self.assertEqual(Path(scanned[0]["path"]).name, shard1.name)

    def test_04_gguf_corrupt_and_invalid_magic_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bad_magic = Path(td) / "bad.gguf"
            bad_magic.write_bytes(b"NOTG\x00\x00\x00\x00")
            with self.assertRaises(ValueError):
                inspect_gguf_file(bad_magic)

            bad_ver = Path(td) / "ver99.gguf"
            bad_ver.write_bytes(b"GGUF" + struct.pack("<IQQ", 99, 0, 0))
            with self.assertRaises(ValueError):
                inspect_gguf_file(bad_ver)

            truncated = Path(td) / "trunc.gguf"
            truncated.write_bytes(b"GGUF\x03\x00\x00\x00\x01")
            with self.assertRaises(EOFError):
                inspect_gguf_file(truncated)

            with self.assertRaises(FileNotFoundError):
                inspect_gguf_file(Path(td) / "missing.gguf")

    def test_05_3_tier_memory_state_machine_and_vram_reserve_scaling(self) -> None:
        moe = build_preset_model_profile("qwen4-35b-a3b-iq4xs")

        # 8GB VRAM (5800 free < 6000 -> reserve bumps to 768!) + 32GB RAM -> RESIDENT
        hw_res = {
            "gpu": {"primary_dgpu": {"vram_total_mib": 8188, "vram_free_mib": 5800}},
            "memory": {
                "total_ram_mib": 32768,
                "avail_ram_mib": 14000,
                "avail_commit_mib": 22000,
                "wddm_shared_ceiling_mib": 16000,
            },
        }
        sim_res = simulate_memory_budget(moe, hw_res, context_tokens=262144, kv_quant="q4_0")
        self.assertEqual(sim_res["tier_mode"], "resident")
        self.assertEqual(sim_res["vram_budget"]["safety_reserve_mib"], 768)

        # Very tight VRAM (3800 free < 4500 -> reserve bumps to 896 and flags overflow for 35B trunk)
        hw_over = {
            "gpu": {"primary_dgpu": {"vram_total_mib": 4096, "vram_free_mib": 3800}},
            "memory": {"avail_ram_mib": 12000, "avail_commit_mib": 16000, "wddm_shared_ceiling_mib": 8192},
        }
        sim_over = simulate_memory_budget(moe, hw_over, context_tokens=32768)
        self.assertEqual(sim_over["status"], "vram_overflow")
        self.assertEqual(sim_over["vram_budget"]["safety_reserve_mib"], 896)

        # Dense 14B on 6GB VRAM + 16GB RAM -> partial GPU layer split
        dense14 = build_preset_model_profile("dense-14b-q4km")
        hw_6g = {
            "gpu": {"primary_dgpu": {"vram_total_mib": 6144, "vram_free_mib": 5200}},
            "memory": {"avail_ram_mib": 11000, "avail_commit_mib": 18000, "wddm_shared_ceiling_mib": 8192},
        }
        sim_d = simulate_memory_budget(dense14, hw_6g, context_tokens=32768)
        self.assertTrue(sim_d["tier_mode"].startswith("partial_gpu_"))

    def test_06_pareto_autotune_matrix_and_launch_compilers(self) -> None:
        moe = build_preset_model_profile("qwen4-35b-a3b-iq4xs")
        hw = {
            "cpu": {"physical_cores": 16},
            "gpu": {"primary_dgpu": {"vram_total_mib": 8188, "vram_free_mib": 7100}},
            "memory": {"avail_ram_mib": 16000, "avail_commit_mib": 26000, "wddm_shared_ceiling_mib": 16000},
        }
        mat = run_pareto_autotune_matrix(moe, hw, engine="strata")
        self.assertGreaterEqual(len(mat["candidates"]), 9)
        rec = mat["recommendations"]["balanced_productivity"]
        self.assertTrue(rec["feasible"])
        self.assertEqual(rec["tier_mode"], "resident")

        plan_l = compile_launch_plan(moe, hw, engine="llama.cpp", context_tokens=131072)
        self.assertIn("--cpu-moe", plan_l["argv"])

    def test_07_backend_supervisor_process_lifecycle(self) -> None:
        sup = BackendSupervisor()
        dummy_code = (
            "import http.server, time\n"
            "class H(http.server.BaseHTTPRequestHandler):\n"
            "  def do_GET(self):\n"
            "    self.send_response(200); self.end_headers(); self.wfile.write(b'ok')\n"
            "  def log_message(self, *a): pass\n"
            "print('DUMMY_ENGINE_READY', flush=True)\n"
            "s = http.server.HTTPServer(('127.0.0.1', 0), H)\n"
            "time.sleep(15)\n"
        )
        res = sup.start({"argv": [sys.executable, "-c", dummy_code], "tier_mode": "resident", "env": {}})
        try:
            self.assertTrue(res["started"])
            time.sleep(0.4)
            st = sup.status("http://127.0.0.1:9")
            self.assertTrue(st["managed_process_running"])
            self.assertTrue(any("DUMMY_ENGINE_READY" in ln for ln in st["log_tail"]))
        finally:
            stop_res = sup.stop()
            self.assertTrue(stop_res["stopped"])

    def test_08_config_store_atomic_persistence_and_recent_ggufs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg_file = Path(td) / "settings.json"
            cs1 = ConfigStore(cfg_file)
            cs1.update({"gguf_path": r"D:\m1.gguf", "quant_armor": {"slim_tool_threshold": 12}})
            cs1.update({"gguf_path": r"D:\m2.gguf"})
            cs1.update({"gguf_path": r"D:\m1.gguf"})  # Should move m1 back to index 0 without duplicates

            cs2 = ConfigStore(cfg_file)
            loaded = cs2.get_all()
            self.assertEqual(loaded["recent_ggufs"], [r"D:\m1.gguf", r"D:\m2.gguf"])
            self.assertEqual(loaded["quant_armor"]["slim_tool_threshold"], 12)
            self.assertTrue(loaded["quant_armor"]["enabled"])

    def test_09_quant_armor_think_block_immunity_batch_and_1byte_stream(self) -> None:
        tricky_output = (
            "<think>Wait, should I output <tool_call>{\"name\": \"dangerous_delete\", \"arguments\": {}}</tool_call>? "
            "No, the user only asked to query status.</think>\n"
            "Checking status right now!\n"
            "<tool_call>{\"name\": \"query_status\", \"arguments\": {\"verbose\": \"true\",}}</tool_call>"
        )
        schemas = {"query_status": {"properties": {"verbose": {"type": "boolean"}}}}

        # 1. Batch extraction test
        clean_b, rescued_b = extract_and_strip_inline_tool_calls(tricky_output, schemas, protect_think_blocks=True)
        self.assertIn("<think>", clean_b)
        self.assertIn("Checking status right now!", clean_b)
        self.assertEqual(len(rescued_b), 1)
        self.assertEqual(rescued_b[0]["function"]["name"], "query_status")
        self.assertEqual(json.loads(rescued_b[0]["function"]["arguments"]), {"verbose": True})

        # 2. Extreme 1-character-at-a-time streaming SSE test!
        sf = ToolTagStreamFilter(protect_think_blocks=True)
        emitted_chars = [sf.feed(ch) for ch in tricky_output]
        emitted_chars.append(sf.flush())
        visible_stream = "".join(emitted_chars)

        # The <think> block (including its internal mention of <tool_call>) passes through intact,
        # while the real outer <tool_call> is stripped from visible text and captured!
        self.assertIn("<think>", visible_stream)
        self.assertIn("Checking status right now!", visible_stream)
        self.assertFalse(visible_stream.rstrip().endswith("</tool_call>"))
        self.assertEqual(len(sf.captured_tag_blocks), 1)
        _, stream_rescued = extract_and_strip_inline_tool_calls(
            sf.captured_tag_blocks[0], schemas, protect_think_blocks=False
        )
        self.assertEqual(len(stream_rescued), 1)
        self.assertEqual(stream_rescued[0]["function"]["name"], "query_status")

    def test_10_quant_armor_unclosed_eof_and_parallel_multi_tool_calls(self) -> None:
        # Python literal dict + markdown fences
        healed_py, ok = heal_fuzzy_json_arguments("```json\n{'flag': True, 'empty': None, 'n': '7'}\n```", {
            "properties": {"n": {"type": "integer"}}
        })
        self.assertTrue(ok)
        self.assertEqual(json.loads(healed_py), {"flag": True, "empty": None, "n": 7})

        # Two parallel tool calls + unclosed EOF tag
        multi_txt = (
            "Running two checks:\n"
            "<tool_call>{\"name\": \"t_one\", \"arguments\": {\"a\": 1}}</tool_call>\n"
            "<tool_call>{\"name\": \"t_two\", \"arguments\": {\"b\": 2}}"
        )
        clean_m, calls_m = extract_and_strip_inline_tool_calls(multi_txt)
        self.assertEqual(clean_m, "Running two checks:")
        self.assertEqual([c["function"]["name"] for c in calls_m], ["t_one", "t_two"])

    def test_11_streaming_tool_call_assembler_meta_unwrap(self) -> None:
        asm = StreamingToolCallAssembler()
        fragments = [
            [{"index": 0, "id": "call_99", "function": {"name": META_CALL_TOOL_NAME, "arguments": ""}}],
            [{"index": 0, "function": {"arguments": '{"tool_name": "calc_tax", '}}],
            [{"index": 0, "function": {"arguments": '"arguments": {"amount": "250.5", "exempt": "false",}}'}}],
        ]
        for frag in fragments:
            asm.feed_delta_tool_calls(frag)

        stats = QuantArmorStats()
        smap = {"calc_tax": {"properties": {"amount": {"type": "number"}, "exempt": {"type": "boolean"}}}}
        final_calls = asm.finalize(smap, stats=stats)
        self.assertEqual(len(final_calls), 1)
        self.assertEqual(final_calls[0]["function"]["name"], "calc_tax")
        self.assertEqual(json.loads(final_calls[0]["function"]["arguments"]), {"amount": 250.5, "exempt": False})
        self.assertEqual(stats.snapshot()["unwrapped_stream_meta_calls"], 1)

    def test_12_oversized_spillover_cache_and_oscillation_loop_breaker(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            spill_dir = Path(td)
            stats = QuantArmorStats()
            msgs = [
                {"role": "user", "content": "Read log"},
                {"role": "assistant", "content": "Old dirty <tool_call>{\"name\":\"x\"}</tool_call> text"},
                {"role": "tool", "tool_call_id": "1", "content": "X" * 16000},
            ]
            prepare_armored_request(
                {"messages": msgs},
                spill_dir=spill_dir,
                max_tool_output_chars=3000,
                stats=stats,
            )
            cache_info = list_spill_cache(spill_dir)
            self.assertEqual(cache_info["count"], 1)
            self.assertEqual(stats.snapshot()["sanitized_history_messages"], 1)
            removed = clear_spill_cache(spill_dir)
            self.assertEqual(removed, 1)
            self.assertEqual(list_spill_cache(spill_dir)["count"], 0)

    def test_13_playground_safe_tools_and_ast_injection_block(self) -> None:
        ok_res = json.loads(execute_playground_tool("evaluate_math_formula", '{"expression": "sqrt(144) + 2**3"}'))
        self.assertEqual(ok_res["result"], 20.0)

        # Malicious code injection attempt must fail safely
        blocked = json.loads(
            execute_playground_tool("evaluate_math_formula", '{"expression": "__import__(\'os\').system(\'echo pwn\')"}')
        )
        self.assertIn("error", blocked)

        hw_res = json.loads(execute_playground_tool("get_live_hardware_telemetry", "{}"))
        self.assertIn("ram_total_mib", hw_res)

    def test_14_csrf_dns_rebinding_protection_and_full_e2e_suite(self) -> None:
        """Full live integration test covering CSRF rejection, native delta streaming unwrap,
        playground multi-step ReAct loop, and 3-stage ProductivityBench pass!
        """

        class SmartMockUpstreamHandler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: object) -> None:
                return

            def do_GET(self) -> None:
                if self.path == "/health":
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(b'{"status":"ok"}')

            def do_POST(self) -> None:
                ln = int(self.headers.get("Content-Length") or 0)
                req_obj = json.loads(self.rfile.read(ln).decode("utf-8"))
                msgs = req_obj.get("messages") or []
                last_txt = str(msgs[-1].get("content") or "")
                is_stream = bool(req_obj.get("stream", False))

                # 1. Streaming SSE native meta-tool delta test
                if is_stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.end_headers()
                    pkts = [
                        {"choices": [{"index": 0, "delta": {"content": "<think>Planning <tool_call>fake</tool_call></think>Working... "}}]},
                        {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "c_stream", "function": {"name": META_CALL_TOOL_NAME, "arguments": '{"tool_name":"t_02",'}}]}}]},
                        {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": '"arguments":{"limit":"15",}}'}}]}}]},
                    ]
                    for p in pkts:
                        self.wfile.write(f"data: {json.dumps(p)}\n\n".encode("utf-8"))
                    self.wfile.write(b"data: [DONE]\n\n")
                    return

                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.end_headers()

                # 2. ProductivityBench Needle-in-Haystack prompt detection
                m_needle = re.search(r"(LOWSPEC-\d{4}-OK)", last_txt)
                if m_needle:
                    ans = {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": m_needle.group(1)}}]}
                    self.wfile.write(json.dumps(ans).encode("utf-8"))
                    return

                # 3. ProductivityBench Tool Compliance prompt detection (with deliberately broken Q4 XML!)
                if "configure_vram_guard" in last_txt:
                    broken_xml = (
                        '<tool_call>{"name": "configure_vram_guard", '
                        '"arguments": {"reserve_mib": "768", "cpu_vision": "true", "profile_name": "hybrid-8g",}}</tool_call>'
                    )
                    ans = {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": broken_xml}}]}
                    self.wfile.write(json.dumps(ans).encode("utf-8"))
                    return

                # 4. Playground multi-turn ReAct chat test
                if msgs[-1].get("role") == "tool":
                    ans = {
                        "usage": {"completion_tokens": 18},
                        "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": f"Result received: {last_txt}"}}],
                    }
                else:
                    ans = {
                        "usage": {"completion_tokens": 12},
                        "choices": [
                            {
                                "finish_reason": "stop",
                                "message": {
                                    "role": "assistant",
                                    "content": '<tool_call>{"name":"evaluate_math_formula","arguments":{"expression":"64 * 8"}}</tool_call>',
                                },
                            }
                        ],
                    }
                self.wfile.write(json.dumps(ans).encode("utf-8"))

        up_srv = ThreadingHTTPServer(("127.0.0.1", 0), SmartMockUpstreamHandler)
        up_port = up_srv.server_address[1]
        threading.Thread(target=up_srv.serve_forever, daemon=True).start()

        project_root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as td:
            state = AppState(project_root=Path(td), upstream_url=f"http://127.0.0.1:{up_port}")
            state.workspace_dir = Path(td)
            state.spill_dir = state.workspace_dir / "spills"
            state.igpu_dir = state.workspace_dir / "igpu"
            gw_srv = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(state))
            gw_port = gw_srv.server_address[1]
            threading.Thread(target=gw_srv.serve_forever, daemon=True).start()
            gw_url = f"http://127.0.0.1:{gw_port}"

            try:
                # A. Verify CSRF / DNS-Rebinding blocks malicious Origin
                evil_req = urllib.request.Request(
                    f"{gw_url}/api/backend/stop",
                    data=b"{}",
                    headers={"Content-Type": "application/json", "Origin": "https://evil-attacker.example"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx_err:
                    urllib.request.urlopen(evil_req, timeout=5)
                ctx_err.exception.close()
                self.assertEqual(ctx_err.exception.code, 403)

                # B. Verify SSE Stream Meta-Tool Unwrap + <think> preservation with >8 tools
                twelve_tools = [
                    {
                        "type": "function",
                        "function": {
                            "name": f"t_{i:02d}",
                            "parameters": {"type": "object", "properties": {"limit": {"type": "integer"}}},
                        },
                    }
                    for i in range(12)
                ]
                sse_req = urllib.request.Request(
                    f"{gw_url}/v1/chat/completions",
                    data=json.dumps(
                        {"model": "q4", "stream": True, "messages": [{"role": "user", "content": "hi"}], "tools": twelve_tools}
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                vis_chunks = []
                got_tcs = []
                with urllib.request.urlopen(sse_req, timeout=8) as resp:
                    for raw_ln in resp:
                        ln_s = raw_ln.decode("utf-8").strip()
                        if ln_s.startswith("data:") and ln_s[5:].strip() != "[DONE]":
                            obj = json.loads(ln_s[5:].strip())
                            d = obj["choices"][0]["delta"]
                            if d.get("content"):
                                vis_chunks.append(d["content"])
                            if d.get("tool_calls"):
                                got_tcs.extend(d["tool_calls"])

                self.assertIn("<think>Planning <tool_call>fake</tool_call></think>", "".join(vis_chunks))
                self.assertEqual(len(got_tcs), 1)
                self.assertEqual(got_tcs[0]["function"]["name"], "t_02")
                self.assertEqual(json.loads(got_tcs[0]["function"]["arguments"]), {"limit": 15})

                # C. Verify Graphical Playground multi-step ReAct loop
                pg_req = urllib.request.Request(
                    f"{gw_url}/api/playground/chat",
                    data=json.dumps({"messages": [{"role": "user", "content": "What is 64 * 8?"}]}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(pg_req, timeout=8) as pg_resp:
                    pg_data = json.loads(pg_resp.read().decode("utf-8"))
                self.assertEqual(len(pg_data["trace_steps"]), 1)
                self.assertIn("512.0", pg_data["assistant_message"]["content"])

                # D. Verify Full 3-Stage Productivity Benchmark passes through Quant-Armor gateway!
                bench_res = run_productivity_benchmark(endpoint_url=gw_url, needle_tokens=2048)
                self.assertTrue(bench_res["functional_passed"], msg=json.dumps(bench_res))
                self.assertEqual(bench_res["all_passed"], bench_res["hardware_margin"]["passed"])
            finally:
                gw_srv.shutdown()
                gw_srv.server_close()
                up_srv.shutdown()
                up_srv.server_close()

    def test_15_desktop_wpf_launcher_compiled(self) -> None:
        if os.name != "nt":
            self.skipTest("Windows PE check only runs on Windows")
        exe_path = Path(__file__).resolve().parent.parent / "LowSpecLLM-Desktop.exe"
        self.assertTrue(exe_path.is_file(), "LowSpecLLM-Desktop.exe should be compiled")
        self.assertEqual(exe_path.read_bytes()[:2], b"MZ")

    def test_16_wizard_auto_discovery_and_scenario_presets(self) -> None:
        from lowspecllm.discovery import (
            auto_discover_local_assets,
            compile_scenario_plan,
            evaluate_model_fit_badge,
        )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mfile = root / "demo-model.gguf"
            _write_synthetic_moe_gguf_with_tensors(mfile)
            FakeExe = root / "llama-server.exe"
            FakeExe.write_bytes(b"MZ_FAKE")

            disc = auto_discover_local_assets(extra_roots=[root], time_budget_sec=0.8)
            found_paths = [Path(m["path"]).name for m in disc["models"]]
            found_exes = [Path(e["path"]).name for e in disc["engines"]]
            self.assertIn("demo-model.gguf", found_paths)
            self.assertIn("llama-server.exe", found_exes)

            hw = {
                "cpu": {"physical_cores": 16},
                "gpu": {"primary_dgpu": {"vram_total_mib": 8188, "vram_free_mib": 7000}},
                "memory": {"avail_ram_mib": 16000, "avail_commit_mib": 24000, "wddm_shared_ceiling_mib": 16000},
            }
            model_obj = build_preset_model_profile("qwen4-35b-a3b-iq4xs")
            badge = evaluate_model_fit_badge(model_obj, hw)
            self.assertEqual(badge["level"], "great")

            plan_fast = compile_scenario_plan("fast", model_obj, hw, engine="strata")
            plan_prod = compile_scenario_plan("productivity", model_obj, hw, engine="strata")
            plan_eco = compile_scenario_plan("eco", model_obj, hw, engine="strata")
            self.assertGreaterEqual(plan_prod["simulation"]["context_tokens"], plan_fast["simulation"]["context_tokens"])
            self.assertEqual(plan_eco["simulation"]["context_tokens"], 32768)
            self.assertFalse(plan_eco["simulation"]["speculative_mtp"])

        # Test /api/wizard/bootstrap and /api/wizard/quick-start preview over HTTP
        project_root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as td2:
            state = AppState(project_root=Path(td2))
            state.workspace_dir = Path(td2)
            srv = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(state))
            port = srv.server_address[1]
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/wizard/bootstrap", timeout=10) as r_boot:
                    boot_data = json.loads(r_boot.read().decode("utf-8"))
                self.assertIn("audit", boot_data)
                self.assertIn("discovered", boot_data)
                self.assertEqual(len(boot_data["scenarios"]), 3)

                q_req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/wizard/quick-start",
                    data=json.dumps({"preview_only": True, "scenario_id": "productivity"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(q_req, timeout=8) as r_qs:
                    qs_data = json.loads(r_qs.read().decode("utf-8"))
                self.assertIn("plan", qs_data)
            finally:
                srv.shutdown()
                srv.server_close()


if __name__ == "__main__":
    unittest.main()
