"""CLI entrypoint for LowSpecLLM (`python -m lowspecllm`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .autopilot import compile_launch_plan
from .gguf_inspector import build_preset_model_profile, inspect_gguf_file
from .hardware import export_igpu_offload_scripts, run_squeeze_audit
from .server import run_server


def main(argv: list[str] | None = None) -> int:
    # Ensure UTF-8 stdout on Windows consoles
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    parser = argparse.ArgumentParser(
        prog="lowspecllm",
        description="LowSpecLLM: Productivity-grade local LLM deployment suite for 4GB-12GB VRAM Windows PCs.",
    )
    sub = parser.add_subparsers(dest="cmd")

    p_serve = sub.add_parser("serve", help="Start the Bilingual Web Console & Quant-Armor OpenAI Gateway")
    p_serve.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p_serve.add_argument("--port", type=int, default=8090, help="Listen port (default: 8090)")
    p_serve.add_argument("--upstream", default=None, help="Upstream llama-server/Strata URL")
    p_serve.add_argument("--no-browser", action="store_true", help="Do not auto-open browser tab")

    p_audit = sub.add_parser("audit", help="Inspect local Windows or macOS hardware")
    p_audit.add_argument("--json", action="store_true", help="Output raw JSON")
    p_audit.add_argument("--export-igpu", metavar="DIR", help="Export safe iGPU offload PowerShell & backup scripts")

    p_plan = sub.add_parser("plan", help="Simulate memory topology & compile optimal launch command")
    p_plan.add_argument("--gguf", help="Path to local .gguf model file")
    p_plan.add_argument("--preset", default="qwen4-35b-a3b-iq4xs", help="Built-in preset ID")
    p_plan.add_argument("--engine", choices=["strata", "llama.cpp"], default="strata")
    p_plan.add_argument("--ctx", type=int, default=262144, help="Target context window tokens")
    p_plan.add_argument("--kv", default="auto", help="KV cache quant (auto, q4_0, k8v4, q8_0, f16)")

    args = parser.parse_args(argv)

    if args.cmd == "audit":
        audit = run_squeeze_audit()
        if args.export_igpu:
            audit["exported_scripts"] = export_igpu_offload_scripts(Path(args.export_igpu))
        if args.json:
            print(json.dumps(audit, indent=2, ensure_ascii=False))
        else:
            dgpu = (audit["gpu"].get("primary_dgpu") or {})
            mem = audit["memory"]
            if mem.get("commit_source") == "ram_estimate":
                print(audit["tier"]["tier_name_zh"], audit["cpu"]["name"])
                print(f"预计可用内存 {mem['avail_ram_mib']} / {mem['total_ram_mib']} MiB")
                print(audit.get("engine_error") or audit["findings"][0]["action_zh"])
                return
            print(f"=== LowSpecLLM Squeeze Audit (Score: {audit['squeeze_score']}/100) ===")
            print(f"Tier     : {audit['tier']['tier_name_zh']}")
            print(f"CPU      : {audit['cpu']['name']} ({audit['cpu']['physical_cores']}C/{audit['cpu']['logical_threads']}T)")
            print(f"dGPU     : {dgpu.get('name', 'None')} | Free {dgpu.get('vram_free_mib', 0)} / {dgpu.get('vram_total_mib', 0)} MiB")
            igpus = [i["name"] for i in audit["gpu"].get("igpus", [])]
            print(f"iGPU     : {', '.join(igpus) if igpus else 'None detected'} (Hybrid={audit['gpu']['is_hybrid_dgpu_igpu']})")
            print(
                f"Memory   : Free RAM {round(mem['avail_ram_mib']/1024, 1)}/{round(mem['total_ram_mib']/1024, 1)} GiB | "
                f"Free Commit {round(mem['avail_commit_mib']/1024, 1)}/{round(mem['commit_limit_mib']/1024, 1)} GiB | "
                f"Safe Page-Locked Pool {round(mem['safe_pagelocked_pool_mib']/1024, 2)} GiB"
            )
            print("\nFindings:")
            for f in audit["findings"]:
                print(f"  [{f['severity'].upper()}] {f['title_zh']}\n         -> {f['action_zh']}")
        return 0

    if args.cmd == "plan":
        audit = run_squeeze_audit()
        model = inspect_gguf_file(args.gguf) if args.gguf else build_preset_model_profile(args.preset)
        plan = compile_launch_plan(
            model=model,
            hardware=audit,
            engine=args.engine,
            context_tokens=args.ctx,
            kv_quant=args.kv,
            model_path=args.gguf or "",
        )
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return 0

    # Default command: launch Web Console & Quant-Armor Gateway
    host = getattr(args, "host", "127.0.0.1")
    port = getattr(args, "port", 8090)
    upstream = getattr(args, "upstream", None)
    no_browser = getattr(args, "no_browser", False)
    run_server(host=host, port=port, upstream_url=upstream, open_browser=not no_browser)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
