"""Explicit adapter for converted Strata 0.1.94 Qwen4 packs."""
import json
import hashlib
import shutil
from pathlib import Path

from .gguf_inspector import inspect_gguf_file


def prepared_model(model, exe_path):
    exe = Path(exe_path)
    if (exe.parent.name != "strata-0.1.94" or model.get("architecture") != "qwen4exp"
            or len(model.get("shards", [])) != 2):
        raise ValueError("Strata 直启仅支持 0.1.94 控制层及已转换的 Qwen4 双分片，请接入已有服务或选择 llama-server。")
    weights = Path(model["path"])
    control = exe.parent.parent / "strata-control-0.1.94"
    converted = weights.parent.with_name("strata-" + weights.parent.name)
    pack = converted / "pack-trunk40"
    trunk = converted / "qwen4-trunk40.gguf"
    for required in (control / "python/python.exe", control / "serve/server.py",
                     trunk, pack / "index.txt", pack / "tokenizer"):
        if not required.exists():
            raise ValueError(f"Strata 转换文件或控制层不完整，缺少 {required.name}，可改用外部服务。")
    # Count the converted trunk, not the separately mmap'ed PLE shard.
    profile = inspect_gguf_file(trunk)
    extra = sum(f.stat().st_size for f in pack.rglob("*") if f.is_file()) >> 20
    profile["trunk_vram_mib"] += extra
    profile["total_weight_mib"] += extra
    return {**model, **{key: profile[key] for key in ("total_weight_mib", "trunk_vram_mib", "routed_experts_mib",
            "block_count", "full_attention_layers")}, "sizing_source": "strata_converted_estimate",
            "control": str(control), "converted": str(converted)}


def prepare_strata(plan, model, exe_path, workspace):
    exe = Path(exe_path)
    weights = Path(model["path"])
    control = Path(model["control"])
    converted = Path(model["converted"])
    pack, trunk = converted / "pack-trunk40", converted / "qwen4-trunk40.gguf"
    workspace.mkdir(exist_ok=True, parents=True)
    ctx = plan["simulation"]["context_tokens"]
    reserve = plan["simulation"]["vram_budget"]["safety_reserve_mib"]
    # Cap simultaneous prompt scratch on 32 GiB systems.
    prefill = "1024" if plan["simulation"]["host_memory_budget"]["resident_reserve_gib"] >= 8 else "auto"
    plan["prefill_chunk"] = prefill
    flags = ["--pack", str(pack), "--native", str(trunk), "--native-dense-gguf", str(trunk),
             "--ple-gguf", str(weights.with_name(model["shards"][1])), "--expert-cache", "auto",
             "--ple-io", "mmap", "--gpu", "0", "--kv", plan["resolved_kv_quant"], "--max-context",
             str(ctx), "--vram-reserve-mib", str(reserve), "--prefill", prefill]
    flags.extend(["--kv-grow"] if ctx <= 131072 else ["--kv-resident", "20480"])
    source = converted / "expert-profile.bin"
    slug = hashlib.sha256(str(converted).encode()).hexdigest()[:16]
    profile = workspace / f"expert-{slug}.bin"
    if source.is_file() and not profile.exists():
        shutil.copyfile(source, profile)
    if profile.is_file():
        flags.extend(["--expert-profile", str(profile)])
    flags.extend(["--expert-profile-save", str(profile)])
    mtp = converted / "mtp-rt-iq4nl"
    if plan["simulation"]["speculative_mtp"] and (mtp / "experts.bin").is_file():
        flags.extend(["--mtp", str(mtp), "--spec", "2"])
    else:
        plan["simulation"]["speculative_mtp"] = False
    config = dict(arch="qwen4exp_q4_lite", backend="cuda", model_name="qwen4", aliases=["local-model"],
                  exe=str(exe), cwd=str(exe.parent), lib_dirs=[str(exe.parent)], gpu=[0],
                  log=str(workspace / "strata-engine.log"), tokenizer=str(pack / "tokenizer"),
                  sampling=dict(temperature=1, top_p=0.95, top_k=20, min_p=0), args=flags)
    if plan["tier_mode"] != "arena":
        resident = plan["tier_mode"] == "resident"
        if resident and not profile.is_file():
            resident = False
            plan["tier_mode"] = plan["simulation"]["tier_mode"] = "warm_mmap"
            plan["simulation"]["warnings"].append("首次运行尚无专家配置，使用 mmap 并在工作区建立配置。")
        flags.extend(["--resident-experts" if resident else "--mmap-experts", "--prompt-cache", "2",
                      "--conversation-cache-mib", "0"])
        if resident:
            reserve_gib = str(plan["simulation"]["host_memory_budget"]["resident_reserve_gib"])
            config["env"] = {"STRATA_RESIDENT_HEADROOM_GIB": reserve_gib, "STRATA_RAM_KEEP_GIB": reserve_gib}
    if model.get("companion_mmproj") and (exe.parent / "strata-vision.exe").is_file() and plan["simulation"]["offload_vision_to_cpu"]:
        flags.append("--vision")
        config["vision"] = dict(exe=str(exe.parent / "strata-vision.exe"), model=str(trunk),
                                mmproj=model["companion_mmproj"], gpu=False, threads=plan["optimal_threads"])
        plan["vision_mode"] = "cpu"
    target = workspace / "strata-runtime.json"
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
    tmp.replace(target)
    plan["env"] = {"PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    plan["cwd"] = str(control)
    plan["argv"] = [str(control / "python/python.exe"), "-m", "serve.server", "--engine", "strata",
                    "--config", str(target), "--host", "127.0.0.1", "--port", str(plan["backend_port"]), "--no-api-key"]
