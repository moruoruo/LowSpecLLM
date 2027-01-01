"""Real-world productivity benchmark suite & ProtonDB-style Hardware Recipe Hub.

Unlike synthetic pp512/tg128 micro-benchmarks, ProductivityBench tests what breaks
on low-VRAM quantized setups:
1. Long-Context Needle-in-Haystack Recall + Real Prefill/Decode tok/s (catches KV quant degradation)
2. Structured Multi-Tool JSON Schema Obedience (catches Q4/IQ4 tool-calling collapse)
3. Live VRAM & Commit Headroom Margin Audit
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
import random
import time
import threading
import urllib.error
import urllib.request
from typing import Any

from .runtime import local_open, local_url
from .hardware import probe_gpus, probe_system_memory
from .quant_armor import armor_non_streaming_response


def _build_needle_haystack_prompt(target_tokens: int, passkey: str) -> tuple[str, int]:
    """Build a deterministic technical document haystack with a hidden passkey at ~63% depth."""
    filler_block = (
        "Subsystem Telemetry Note: Memory controller arbitration maintains deterministic page-locked "
        "transfer windows across PCIe root complexes while keeping active attention blocks resident "
        "inside dedicated GDDR6 banks under multi-process desktop compositing workloads. "
    )
    # ~42 tokens per block
    blocks_needed = max(12, target_tokens // 42)
    insert_idx = int(blocks_needed * 0.63)

    chunks: list[str] = [
        "# System Architecture Audit Log\nRead the entire engineering log carefully and answer the query at the end.\n"
    ]
    for i in range(blocks_needed):
        if i == insert_idx:
            chunks.append(
                f"\n[CRITICAL CALIBRATION RECORD]: The emergency verification passkey for kernel slot 07 is "
                f"strictly `{passkey}`. Memorize this exact code.\n"
            )
        chunks.append(f"Section {i + 1:04d}: {filler_block}")

    chunks.append(
        "\n\nQuestion: What is the exact emergency verification passkey for kernel slot 07? "
        "Reply concisely with the exact code."
    )
    full_text = "\n".join(chunks)
    est_tokens = max(64, len(full_text) // 4)
    return full_text, est_tokens


def _post_chat_json(endpoint_url: str, payload: dict[str, Any], timeout: float = 120.0) -> dict[str, Any]:
    url = f"{endpoint_url.rstrip('/')}/v1/chat/completions"
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with local_open(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
        return json.loads(raw)


def run_productivity_benchmark(endpoint_url="http://127.0.0.1:8090", model_name="local-model", needle_tokens=4096):
    """Track minimum RAM and commit, including transient pressure during prefill."""
    samples = []
    stop = threading.Event()
    def watch():
        while not stop.is_set():
            m = probe_system_memory()
            samples.append((m["avail_ram_mib"], m["avail_commit_mib"]))
            stop.wait(0.5)
    worker = threading.Thread(target=watch, daemon=True)
    worker.start()
    try:
        result = _benchmark(endpoint_url, model_name, needle_tokens)
    finally:
        stop.set()
        worker.join(2)
    if samples:
        ram, commit = map(min, zip(*samples))
        margin = result["hardware_margin"]
        margin.update(min_ram_mib=ram, min_commit_mib=min(commit, margin["avail_commit_after_mib"]))
        margin["passed"] = margin["passed"] and ram >= 1024 and commit >= 1536
        result["all_passed"] = result["functional_passed"] and margin["passed"]
    return result


def _benchmark(
    endpoint_url: str = "http://127.0.0.1:8090",
    model_name: str = "local-model",
    needle_tokens: int = 4096,
) -> dict[str, Any]:
    """Run the 3-stage real productivity verification suite against a local OpenAI endpoint."""
    endpoint_url = local_url(endpoint_url)
    gpu_before = probe_gpus().get("primary_dgpu") or {}

    passkey = f"LOWSPEC-{random.randint(1000, 9999)}-OK"
    needle_prompt, est_prompt_tokens = _build_needle_haystack_prompt(needle_tokens, passkey)

    results: dict[str, Any] = {
        "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
        "endpoint_url": endpoint_url,
        "needle_target_tokens": needle_tokens,
        "tests": {},
    }

    # Test 1: Long-context Needle Recall + Throughput
    t0 = time.perf_counter()
    try:
        resp1 = _post_chat_json(
            endpoint_url,
            {
                "model": model_name,
                "messages": [{"role": "user", "content": needle_prompt}],
                "temperature": 0.0,
                "max_tokens": 96,
                "stream": False,
            },
        )
        elapsed1 = max(0.01, time.perf_counter() - t0)
        usage = resp1.get("usage") or {}
        p_toks = int(usage.get("prompt_tokens") or est_prompt_tokens)
        c_toks = usage.get("completion_tokens")
        msg_obj = ((resp1.get("choices") or [{}])[0].get("message") or {})
        reply_txt = str(msg_obj.get("content") or msg_obj.get("reasoning_content") or "")
        hit = passkey.lower() in reply_txt.lower()

        results["tests"]["needle_recall"] = {
            "passed": hit,
            "passkey_expected": passkey,
            "prompt_tokens": p_toks,
            "completion_tokens": c_toks,
            "elapsed_seconds": round(elapsed1, 2),
            "prompt_tokens_estimated": not bool(usage.get("prompt_tokens")),
            "end_to_end_prompt_tps": round(p_toks / elapsed1, 1),
            "engine_prefill_tps": (resp1.get("timings") or {}).get("prompt_per_second"),
            "reply_preview": reply_txt[:180],
        }
    except Exception as exc:
        results["tests"]["needle_recall"] = {
            "passed": False,
            "error": str(exc),
        }

    # Test 2: Quantized Structured Multi-Tool Compliance
    tools_spec = [
        {
            "type": "function",
            "function": {
                "name": "configure_vram_guard",
                "description": "Configure VRAM reserve headroom and CPU vision offload mode.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "reserve_mib": {"type": "integer"},
                        "cpu_vision": {"type": "boolean"},
                        "profile_name": {"type": "string"},
                    },
                    "required": ["reserve_mib", "cpu_vision", "profile_name"],
                },
            },
        }
    ]
    schema_map = {"configure_vram_guard": tools_spec[0]["function"]["parameters"]}

    t1 = time.perf_counter()
    try:
        resp2 = _post_chat_json(
            endpoint_url,
            {
                "model": model_name,
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "Call the configure_vram_guard tool with reserve_mib set to 768, "
                            "cpu_vision enabled (true), and profile_name set to 'hybrid-8g'."
                        ),
                    }
                ],
                "tools": tools_spec,
                "temperature": 0.0,
                "max_tokens": 160,
                "stream": False,
            },
        )
        elapsed2 = max(0.01, time.perf_counter() - t1)
        armored = armor_non_streaming_response(resp2, schema_map)
        def inspect(response):
            calls = ((response.get("choices") or [{}])[0].get("message") or {}).get("tool_calls") or []
            if len(calls) != 1:
                return False
            fn = calls[0].get("function") or {}
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except (ValueError, TypeError):
                return False
            return (fn.get("name") == "configure_vram_guard" and isinstance(args, dict)
                    and type(args.get("reserve_mib")) is int and args["reserve_mib"] == 768
                    and args.get("cpu_vision") is True and args.get("profile_name") == "hybrid-8g")
        results["tests"]["tool_compliance"] = {
            "passed": inspect(armored), "endpoint_passed": inspect(resp2),
            "elapsed_seconds": round(elapsed2, 2),
        }
    except Exception as exc:
        results["tests"]["tool_compliance"] = {
            "passed": False,
            "error": str(exc),
        }

    gpu_after = probe_gpus().get("primary_dgpu") or {}
    mem_after = probe_system_memory()
    results["hardware_margin"] = {
        "vram_free_before_mib": gpu_before.get("vram_free_mib"),
        "vram_free_after_mib": gpu_after.get("vram_free_mib"),
        "avail_commit_after_mib": mem_after.get("avail_commit_mib"),
    }
    # Independent functional and resource verdicts: no fabricated GPU pass for CPU-only hosts.
    known = gpu_after.get("vram_source") not in (None, "unknown")
    results["hardware_margin"]["passed"] = (
        mem_after["avail_commit_mib"] >= 1536 and mem_after["avail_ram_mib"] >= 1024
        and (not gpu_after or (known and gpu_after["vram_free_mib"] >= 128)))
    results["functional_passed"] = all(
        bool(t.get("passed")) for t in results["tests"].values()
    )
    results["all_passed"] = results["functional_passed"] and results["hardware_margin"]["passed"]
    return results


def load_seed_recipes(recipes_dir: Path) -> list[dict[str, Any]]:
    """Load examples and benchmarked configurations from recipes/*.json."""
    if not recipes_dir.exists():
        return []
    out: list[dict[str, Any]] = []
    for p in sorted(recipes_dir.glob("*.json")):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data["_file"] = p.name
                out.append(data)
        except Exception:
            continue
    return out


def export_shareable_recipe(
    audit: dict[str, Any],
    plan: dict[str, Any],
    bench_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Export an anonymized, privacy-safe Hardware Recipe JSON card ready for GitHub PR sharing."""
    dgpu = (audit.get("gpu") or {}).get("primary_dgpu") or {}
    igpus = (audit.get("gpu") or {}).get("igpus") or []
    mem = audit.get("memory") or {}
    cpu = audit.get("cpu") or {}
    sim = plan.get("simulation") or {}

    report = None
    if bench_result:
        report = {}
        for key in ("needle_recall", "tool_compliance"):
            fields = bench_result["tests"].get(key, {})
            report[key] = {k: v for k, v in fields.items() if type(v) in (bool, int, float)
                           and k in ("passed", "endpoint_passed", "prompt_tokens", "prompt_tokens_estimated",
                                     "elapsed_seconds", "engine_prefill_tps", "completion_tokens", "end_to_end_prompt_tps")}
        report["hardware_margin"] = {k: v for k, v in bench_result.get("hardware_margin", {}).items()
                                     if k in ("passed", "vram_free_after_mib", "avail_commit_after_mib", "min_ram_mib", "min_commit_mib")
                                     and type(v) in (int, bool)}

    return {
        "schema_version": "lowspecllm-recipe/v1",
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "hardware": {
            "tier_id": (audit.get("tier") or {}).get("tier_id"),
            "cpu_model": cpu.get("name"),
            "physical_cores": cpu.get("physical_cores"),
            "dgpu_model": dgpu.get("name", "Unknown dGPU"),
            "dgpu_vram_mib": dgpu.get("vram_total_mib", 0),
            "igpu_model": igpus[0]["name"] if igpus else "None",
            "is_hybrid_dgpu_igpu": bool((audit.get("gpu") or {}).get("is_hybrid_dgpu_igpu")),
            "total_ram_mib": mem.get("total_ram_mib", 0),
            "pagefile_mib": mem.get("pagefile_allocated_mib", 0),
        },
        "deployment": {
            "engine": plan.get("engine"),
            "memory_tier_mode": plan.get("tier_mode"),
            "context_tokens": sim.get("context_tokens"),
            "kv_quant": plan.get("resolved_kv_quant"),
            "zero_vram_cpu_vision": plan.get("vision_mode") == "cpu",
            "speculative_mtp": sim.get("speculative_mtp"),
            "resident_reserve_gib": (sim.get("host_memory_budget") or {}).get("resident_reserve_gib") if plan.get("engine") == "strata" else None,
            "model_architecture": plan.get("architecture"),
            "prefill_chunk": plan.get("prefill_chunk"),
            "vision_mode": plan.get("vision_mode", "disabled"),
        },
        "verified_benchmark": report,
    }
