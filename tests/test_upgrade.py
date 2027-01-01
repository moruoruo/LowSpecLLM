"""Regression tests for the 0.4 Windows pilot. No downloaded models or services required."""
import hashlib
from http.server import ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import socket
import tempfile
import threading
import unittest
from unittest.mock import patch
import urllib.error
import urllib.request
import zipfile

from lowspecllm.bench import export_shareable_recipe
from lowspecllm.config_store import ConfigStore
from lowspecllm.discovery import compile_scenario_plan
from lowspecllm.gguf_inspector import (build_preset_model_profile, inspect_gguf_file, run_pareto_autotune_matrix,
                                      simulate_memory_budget)
from lowspecllm.hardware import apply_igpu_preferences, restore_igpu_preferences
from lowspecllm.protocols import to_chat, from_chat
from lowspecllm.quant_armor import (armor_non_streaming_response, heal_fuzzy_json_arguments,
                                  prepare_armored_request, unwrap_meta_tool_calls)
from lowspecllm.retrieval import document_question, search
from lowspecllm.runtime import PressureGuard, local_url, check_port, local_open
from lowspecllm.server import AppState, _make_handler
from lowspecllm.strata import prepare_strata
from lowspecllm.starter import Asset, download, unpack_engine
from test_lowspecllm import _write_synthetic_moe_gguf_with_tensors


def resources():
    return {"cpu": {"physical_cores": 8},
            "memory": {"avail_ram_mib": 14000, "avail_commit_mib": 23000, "wddm_shared_ceiling_mib": 15500},
            "gpu": {"primary_dgpu": {"vram_total_mib": 8192, "vram_free_mib": 7000}}}


class TempCase(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)


class Planning(TempCase):
    def test_zero_does_not_become_a_default(self):
        model = build_preset_model_profile("qwen4-35b-a3b-iq4xs")
        for section, key in (("gpu", "vram_free_mib"), ("memory", "avail_ram_mib"), ("memory", "avail_commit_mib")):
            hw = resources()
            (hw["gpu"]["primary_dgpu"] if section == "gpu" else hw["memory"])[key] = 0
            self.assertEqual(simulate_memory_budget(model, hw)["tier_mode"], "overflow")
            self.assertFalse(run_pareto_autotune_matrix(model, hw)["recommendations"])

    def test_small_native_context_and_flags(self):
        model = build_preset_model_profile("dense-8b-q4km")
        model.update(native_context_length=4096, companion_mmproj="C:/本地 模型/mmproj.gguf")
        for mode in ("fast", "eco", "productivity"):
            p = compile_scenario_plan(mode, model, resources(), "llama.cpp")
            self.assertLessEqual(p["simulation"]["context_tokens"], 4096)
            self.assertIn("--no-mmproj-offload", p["argv"])
            self.assertNotIn("--draft-max", p["argv"])
            self.assertNotIn("--no-mmap", p["argv"])
            self.assertEqual(p["simulation"]["kv_quant"], p["resolved_kv_quant"])

    def test_corrupt_secondary_shard_and_mixed_sets(self):
        path = self.root / "模型[1]-00001-of-00002.gguf"
        _write_synthetic_moe_gguf_with_tensors(path)
        (self.root / "模型[1]-00002-of-00003.gguf").write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "缺少分片"):
            inspect_gguf_file(path)
        (self.root / "模型[1]-00002-of-00002.gguf").write_bytes(b"bad!")
        with self.assertRaisesRegex(ValueError, "GGUF"):
            inspect_gguf_file(path)

    def test_truncated_tensor_directory(self):
        path = self.root / "bad.gguf"
        _write_synthetic_moe_gguf_with_tensors(path)
        path.write_bytes(path.read_bytes()[:350])
        with self.assertRaises(EOFError):
            inspect_gguf_file(path)

    def test_strata_user_wizard_cap_and_private_profile(self):
        model = build_preset_model_profile("qwen4-35b-a3b-iq4xs")
        model.update(sizing_source="strata_converted_estimate", control=str(self.root / "control"),
                     path=str(self.root / "one.gguf"), converted=str(self.root), shards=["one.gguf", "two.gguf"])
        hw = resources()
        hw["memory"].update(avail_ram_mib=19900, total_ram_mib=31959, avail_commit_mib=31000)
        plan = compile_scenario_plan("productivity", model, hw, "strata")
        self.assertEqual(plan["tier_mode"], "resident")
        self.assertEqual(plan["simulation"]["context_tokens"], 131072)
        (self.root / "expert-profile.bin").write_bytes(b"profile")
        prepare_strata(plan, model, str(self.root / "strata.exe"), self.root / "tmp")
        self.assertIn("serve.server", plan["argv"])
        conf = json.loads((self.root / "tmp/strata-runtime.json").read_text("utf-8"))
        self.assertIn("--resident-experts", conf["args"])
        path = Path(conf["args"][conf["args"].index("--expert-profile")+1])
        self.assertEqual(path.parent, self.root / "tmp")
        self.assertEqual(path.read_bytes(), b"profile")
        hw["memory"].update(avail_commit_mib=8000)
        self.assertEqual(compile_scenario_plan("productivity", model, hw)["tier_mode"], "overflow")

    def test_config_save_failure(self):
        store = ConfigStore(self.root / "settings.json")
        with patch.object(store, "_save_unlocked", side_effect=OSError("disk full")), self.assertRaises(OSError):
            store.update({"backend_port": 9000})
        self.assertEqual(store.get_all()["backend_port"], 8180)

    def test_port_conflict(self):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            sock.listen()
            with self.assertRaises(ValueError):
                check_port(sock.getsockname()[1])

    def test_guard_hysteresis_and_existing_stream(self):
        guard = PressureGuard()
        sample = dict(ram_avail_mib=5000, commit_avail_mib=0, vram_source="unknown", vram_free_mib=0)
        self.assertTrue(guard.enter())
        guard.observe(sample)
        self.assertEqual(guard.snapshot()["level"], "warning")
        guard.observe(sample)
        self.assertFalse(guard.enter())
        self.assertEqual(guard.snapshot()["in_flight"], 1)
        guard.leave()
        for _ in range(2):
            guard.observe(dict(sample, commit_avail_mib=4000))
        self.assertFalse(guard.enter())
        guard.observe(dict(sample, commit_avail_mib=4000))
        self.assertTrue(guard.enter())
        guard.leave()

    @unittest.skipUnless(os.name == "nt", "Windows only")
    def test_preference_rollback_keeps_unrelated_and_later_user_changes(self):
        import winreg
        sub = "Software\\LowSpecLLMTest_" + self.root.name
        try:
            apply_igpu_preferences([r"C:\Test.exe"], self.root, sub)
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, sub, 0, winreg.KEY_SET_VALUE) as key:
                for path in (r"C:\Test.exe", r"C:\Later.exe"):
                    winreg.SetValueEx(key, path, 0, winreg.REG_SZ, "GpuPreference=2;")
            self.assertEqual(restore_igpu_preferences(self.root, sub)["skipped"], 1)
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, sub) as key:
                for path in (r"C:\Test.exe", r"C:\Later.exe"):
                    self.assertEqual(winreg.QueryValueEx(key, path)[0], "GpuPreference=2;")
        finally:
            winreg.DeleteKey(winreg.HKEY_CURRENT_USER, sub)


class Starter(TempCase):
    def _get(self, status, blob, content_range=None):
        asset = Asset("test", 6, hashlib.sha256(b"abcdef").hexdigest(), "https://example.org/test")
        def opener(req, timeout):
            self.assertEqual(req.get_header("Range"), "bytes=3-")
            response = io.BytesIO(blob)
            response.status = status
            response.headers = {"Content-Range": content_range}
            return response
        (self.root/"test.part").write_bytes(b"abc")
        return download(asset, self.root, opener=opener)

    def test_resume(self):
        self.assertEqual(self._get(206, b"def", "bytes 3-5/6").read_bytes(), b"abcdef")

    def test_range_ignored(self):
        self.assertEqual(self._get(200, b"abcdef").read_bytes(), b"abcdef")

    def test_bad_range_and_digest(self):
        with self.assertRaises(ValueError):
            self._get(206, b"def", "bytes 0-2/6")
        with self.assertRaises(ValueError):
            self._get(200, b"123456")
        self.assertFalse((self.root/"test").exists())

    def test_unpack_rejects_subdirectories(self):
        path = self.root/"engine.zip"
        with zipfile.ZipFile(path, "w") as z:
            z.writestr("nested/file", b"test")
        with self.assertRaises(ValueError):
            unpack_engine(path, self.root)


class Tools(TempCase):
    def test_text_and_spill_find_middle(self):
        doc = ("无关普通文本\n" * 3000) + "星桥计划 验收代号 GREEN-207" + ("更多不相关内容\n" * 2000)
        messages, sources = document_question(doc, "星桥计划的验收代号是什么？")
        self.assertIn("GREEN-207", messages[-1]["content"])
        self.assertEqual(sources[0]["text"], doc[sources[0]["start"]-1:sources[0]["end"]])
        self.assertLessEqual(sum(len(s["text"]) for s in sources), 3000)
        payload = {"messages": [{"role": "user", "content": "星桥计划"}, {"role": "tool", "content": doc}]}
        req, _ = prepare_armored_request(payload, self.root, max_tool_output_chars=2400)
        self.assertIn("GREEN-207", req["messages"][1]["content"])
        self.assertLessEqual(len(req["messages"][1]["content"]), 2400)
        self.assertFalse(search(doc, "xy_z12"))

    def test_json_literals_survive_repair(self):
        result, fixed = heal_fuzzy_json_arguments('{"a":"False,None,}","b":True,}')
        self.assertTrue(fixed)
        self.assertEqual(json.loads(result), {"a": "False,None,}", "b": True})

    def test_undeclared_and_unclosed_thinking(self):
        call = {"function": {"name": "other", "arguments": "{}"}}
        self.assertEqual(unwrap_meta_tool_calls([call], {"allowed": {}}), [])
        text = '<think><tool_call>{"name":"allowed"}</tool_call>'
        answer = {"choices": [{"message": {"content": text}}]}
        self.assertEqual(armor_non_streaming_response(answer, {"allowed": {}}), answer)
        answer["choices"][0]["message"]["content"] = text[7:]
        self.assertEqual(armor_non_streaming_response(answer, {}), answer)

    def test_loop_is_scoped_to_current_user_turn(self):
        msgs = [{"role": "assistant", "tool_calls": [{"function": {"name": "foo", "arguments": a}}]}
                for a in ('{"a":1}', '{ "a" : 1 }', '{"a":1}')]
        tools = [{"function": {"name": "foo"}}]
        req, _ = prepare_armored_request({"messages": msgs, "tools": tools}, self.root)
        self.assertNotIn("tools", req)
        req, _ = prepare_armored_request({"messages": msgs + [{"role": "user", "content": "again"}],
                                         "tools": tools}, self.root)
        self.assertIn("tools", req)

    def test_recipe_removes_all_conversation_and_paths(self):
        secret = "private-directory"
        bench = {"endpoint_url": secret, "tests": {"needle_recall": {"reply_preview": secret, "passed": True}}}
        card = export_shareable_recipe(resources(), {"argv": [secret], "env": {"X": secret}}, bench)
        self.assertNotIn(secret, json.dumps(card))
        self.assertTrue(card["verified_benchmark"]["needle_recall"]["passed"])

    def test_ocr_pages_and_invalid_inputs(self):
        from lowspecllm.retrieval import recognize
        with self.assertRaises(ValueError):
            recognize("bm90LWEtaW1hZ2U=", self.root)
        page = "[Page 1]\n" + "abc " * 352 + "\n[Page 2]\n" + "abc " * 100 + "needle"
        hits = search(page, "needle")
        self.assertEqual(hits[0]["end_page"], 2)

    def test_tool_protocol_roundtrip(self):
        body = {"model": "test", "max_tokens": 30, "messages": [{"role": "assistant", "content": [
            {"type": "tool_use", "name": "demo", "input": {"num": 1}, "id": "abc"}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "abc", "content": "good"}]}]}
        chat = to_chat("/v1/messages", body)
        self.assertEqual(chat["messages"][-1]["tool_call_id"], "abc")
        answer = {"choices": [{"message": chat["messages"][0]}]}
        self.assertEqual(from_chat("/v1/messages", answer, "test")["content"][0]["input"], {"num": 1})
        self.assertEqual(from_chat("/v1/responses", answer, "test")["output"][0]["call_id"], "abc")
        with self.assertRaises(ValueError):
            to_chat("/v1/responses", dict(model="x", input="Hi", stream=True))


class HTTP(TempCase):
    def setUp(self):
        super().setUp()
        self.state = AppState(self.root)
        server = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(self.state))
        self.state.gateway_port = server.server_port
        self.base = f"http://127.0.0.1:{server.server_port}"
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()

    def post(self, path, data, headers=None):
        req = urllib.request.Request(self.base+path, data=json.dumps(data).encode(), headers=headers or {})
        with local_open(req, timeout=3) as res:
            return res.read()

    def test_guard_admission(self):
        for _ in range(2):
            self.state.guard.observe(dict(commit_avail_mib=1))
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self.post("/v1/chat/completions", {})
        ctx.exception.close()
        self.assertEqual(ctx.exception.code, 503)
        self.assertEqual(self.state.guard.snapshot()["in_flight"], 0)

    def test_preview_does_not_persist_or_replace_plan(self):
        self.state.last_audit = resources()
        result = json.loads(self.post("/api/wizard/quick-start", {"preview_only": True}))
        self.assertIn("plan", result)
        self.assertFalse((self.root/"workspace/settings.json").exists())
        self.assertIsNone(self.state.last_plan)

    def test_local_control_guards(self):
        for path, payload, headers, status in (
            ("/api/backend/start", {"plan": {}}, {}, 400),
            ("/api/backend/config", {"upstream_url": self.base}, {}, 400),
            ("/api/backend/stop", {}, {"Origin": "http://127.0.0.1:1"}, 403),
            ("/api/settings", [], {}, 400),
        ):
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                self.post(path, payload, headers)
            ctx.exception.close()
            self.assertEqual(ctx.exception.code, status)
        with self.assertRaises(ValueError):
            local_url("https://example.org:443")

    def test_sse_single_finish_precedes_usage(self):
        content = '<tool_call>{"name":"lookup","arguments":{}}</tool_call>'
        packets = [{"choices": [{"delta": {"content": content}}]},
                   {"choices": [{"delta": {}, "finish_reason": "stop"}]}, {"choices": [], "usage": {"total_tokens": 8}}]
        stream = "".join("data: "+json.dumps(p)+"\n\n" for p in packets) + "data: [DONE]\n\n"
        with patch("lowspecllm.server.local_open", return_value=io.BytesIO(stream.encode())):
            body = self.post("/v1/chat/completions", dict(messages=[dict(role="user", content="hi")],
                             tools=[{"type": "function", "function": {"name": "lookup"}}], stream=True))
        events = [json.loads(x[6:]) for x in body.splitlines() if x and b"[DONE]" not in x]
        self.assertEqual(len(events), 3)
        self.assertIn("tool_calls", events[0]["choices"][0]["delta"])
        self.assertEqual(events[1]["choices"][0]["finish_reason"], "tool_calls")
        self.assertIn("usage", events[-1])
        self.assertEqual(self.state.guard.snapshot()["in_flight"], 0)
