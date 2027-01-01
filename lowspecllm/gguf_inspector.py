"""Pure-Python binary GGUF v2/v3 header & tensor-directory inspector,
heterogeneous memory topology simulator, and Pareto Auto-Tune matrix solver.

Directory sizes and runtime allocation are estimates. Unknown types are marked.
"""

from __future__ import annotations

import math
from pathlib import Path
import re
import struct
from typing import Any, BinaryIO

_GGUF_TYPE_UINT8 = 0
_GGUF_TYPE_INT8 = 1
_GGUF_TYPE_UINT16 = 2
_GGUF_TYPE_INT16 = 3
_GGUF_TYPE_UINT32 = 4
_GGUF_TYPE_INT32 = 5
_GGUF_TYPE_FLOAT32 = 6
_GGUF_TYPE_BOOL = 7
_GGUF_TYPE_STRING = 8
_GGUF_TYPE_ARRAY = 9
_GGUF_TYPE_UINT64 = 10
_GGUF_TYPE_INT64 = 11
_GGUF_TYPE_FLOAT64 = 12

_SCALAR_FORMATS: dict[int, tuple[str, int]] = {
    _GGUF_TYPE_UINT8: ("<B", 1),
    _GGUF_TYPE_INT8: ("<b", 1),
    _GGUF_TYPE_UINT16: ("<H", 2),
    _GGUF_TYPE_INT16: ("<h", 2),
    _GGUF_TYPE_UINT32: ("<I", 4),
    _GGUF_TYPE_INT32: ("<i", 4),
    _GGUF_TYPE_FLOAT32: ("<f", 4),
    _GGUF_TYPE_BOOL: ("<?", 1),
    _GGUF_TYPE_UINT64: ("<Q", 8),
    _GGUF_TYPE_INT64: ("<q", 8),
    _GGUF_TYPE_FLOAT64: ("<d", 8),
}

# GGML tensor type -> (type_name, block_elements, block_bytes)
_GGML_TYPE_SPECS: dict[int, tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
}

KV_QUANT_BYTES_PER_ELEM: dict[str, float] = {
    "f16": 2.0,
    "bf16": 2.0,
    "q8_0": 1.0625,
    "int8": 1.0625,
    "k8v4": 0.8125,
    "q4_0": 0.5625,
    "iq4_nl": 0.5625,
}


def _read_exact(fp: BinaryIO, n: int) -> bytes:
    data = fp.read(n)
    if len(data) != n:
        raise EOFError("Unexpected EOF while reading GGUF binary header")
    return data


def _read_gguf_string(fp: BinaryIO) -> str:
    (length,) = struct.unpack("<Q", _read_exact(fp, 8))
    if length > 16 * 1024 * 1024:
        raise ValueError(f"Unreasonable GGUF string length: {length}")
    raw = _read_exact(fp, length)
    return raw.decode("utf-8", errors="replace")


def _read_gguf_value(fp: BinaryIO, vtype: int, skip_large_arrays: bool = True) -> Any:
    if vtype in _SCALAR_FORMATS:
        fmt, size = _SCALAR_FORMATS[vtype]
        (val,) = struct.unpack(fmt, _read_exact(fp, size))
        return val
    if vtype == _GGUF_TYPE_STRING:
        return _read_gguf_string(fp)
    if vtype == _GGUF_TYPE_ARRAY:
        elem_type, count = struct.unpack("<IQ", _read_exact(fp, 12))
        if count > 10_000_000:
            raise ValueError(f"Unreasonable GGUF array length: {count}")
        if skip_large_arrays and count > 64:
            if elem_type in _SCALAR_FORMATS:
                _, elem_size = _SCALAR_FORMATS[elem_type]
                fp.seek(elem_size * count, 1)
                return f"<array[{count}]>"
            if elem_type == _GGUF_TYPE_STRING:
                for _ in range(count):
                    (slen,) = struct.unpack("<Q", _read_exact(fp, 8))
                    if slen > 16 * 1024 * 1024:
                        raise ValueError("Oversized GGUF array string")
                    fp.seek(slen, 1)
                return f"<string_array[{count}]>"
        return [_read_gguf_value(fp, elem_type, skip_large_arrays) for _ in range(count)]
    raise ValueError(f"Unsupported GGUF metadata type id: {vtype}")


def _estimate_tensor_bytes(dims: list[int], ggml_type: int) -> tuple[str, int]:
    elems = 1
    for d in dims:
        elems *= max(1, int(d))
    tname, blk_elems, blk_bytes = _GGML_TYPE_SPECS.get(ggml_type, (f"TYPE_{ggml_type}", 32, 18))
    blocks = (elems + blk_elems - 1) // blk_elems
    return tname, blocks * blk_bytes


def _parse_single_gguf_header_and_tensors(path: Path) -> dict[str, Any]:
    """Parse KV metadata AND tensor info directory of a single GGUF file."""
    meta: dict[str, Any] = {}
    routed_expert_bytes = 0
    trunk_bytes = 0
    quant_hist: dict[str, int] = {}
    attn_layer_indices: set[int] = set()
    recurrent_layer_indices: set[int] = set()
    parsed_tensors = 0

    with path.open("rb") as fp:
        magic = _read_exact(fp, 4)
        if magic != b"GGUF":
            raise ValueError(f"Not a valid GGUF file (magic={magic!r}): {path}")
        (version,) = struct.unpack("<I", _read_exact(fp, 4))
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {version}: {path}")
        tensor_count, kv_count = struct.unpack("<QQ", _read_exact(fp, 16))
        if kv_count > 100_000 or tensor_count > 500_000:
            raise ValueError(f"Suspicious GGUF counts kv={kv_count}, tensors={tensor_count}")

        for _ in range(kv_count):
            key = _read_gguf_string(fp)
            (vtype,) = struct.unpack("<I", _read_exact(fp, 4))
            meta[key] = _read_gguf_value(fp, vtype, skip_large_arrays=True)

        # Parse Tensor Info Directory if present
        for _ in range(tensor_count):
            try:
                tname = _read_gguf_string(fp)
                (n_dims,) = struct.unpack("<I", _read_exact(fp, 4))
                if not 1 <= n_dims <= 4:
                    raise ValueError("Invalid GGUF tensor dimensions")
                dims = [struct.unpack("<Q", _read_exact(fp, 8))[0] for _ in range(n_dims)]
                ggml_type, _offset = struct.unpack("<IQ", _read_exact(fp, 12))
            except EOFError as exc:
                raise EOFError(f"Truncated tensor directory: {path.name}") from exc

            parsed_tensors += 1
            qname, tbytes = _estimate_tensor_bytes(dims, ggml_type)
            quant_hist[qname] = quant_hist.get(qname, 0) + tbytes

            lname = tname.lower()
            if "_exps" in lname or ".experts." in lname:
                routed_expert_bytes += tbytes
            else:
                trunk_bytes += tbytes

            m_blk = re.match(r"^blk\.(\d+)\.(.+)$", lname)
            if m_blk:
                bidx = int(m_blk.group(1))
                rest = m_blk.group(2)
                if rest.startswith(("ssm_", "gdn_", "mamba_", "rwkv_")):
                    recurrent_layer_indices.add(bidx)
                elif rest.startswith(("attn_k", "attn_qkv", "attn_v")):
                    attn_layer_indices.add(bidx)

    return {
        "version": version,
        "tensor_count": tensor_count,
        "parsed_tensors": parsed_tensors,
        "meta": meta,
        "routed_expert_bytes": routed_expert_bytes,
        "trunk_bytes": trunk_bytes,
        "quant_hist": quant_hist,
        "attn_layer_indices": attn_layer_indices,
        "recurrent_layer_indices": recurrent_layer_indices,
    }


def inspect_gguf_file(path: str | Path) -> dict[str, Any]:
    """Read GGUF header + tensor directory across single or multi-shard files."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"GGUF file not found: {p}")

    primary = _parse_single_gguf_header_and_tensors(p)
    meta = primary["meta"]
    version = primary["version"]

    shard_files = [p]
    m = re.fullmatch(r"(.+)-(\d{5})-of-(\d{5})\.gguf", p.name, flags=re.IGNORECASE)
    if m:
        count = int(m[3])
        if not 1 <= count <= 1024 or int(m[2]) != 1:
            raise ValueError("请选择第一分片，分片总数应在 1 到 1024 之间。")
        shard_files = [p.with_name(f"{m[1]}-{i:05d}-of-{count:05d}{p.suffix}") for i in range(1, count + 1)]
        for part in shard_files:
            if not part.is_file():
                raise ValueError(f"缺少分片 {part.name}")
    if int(meta.get("split.count", 1)) != len(shard_files):
        if "split.count" in meta:
            raise ValueError("GGUF split.count 与文件名不符")

    shard_total_bytes = sum(s.stat().st_size for s in shard_files)
    total_tensor_count = primary["tensor_count"]
    routed_expert_bytes = primary["routed_expert_bytes"]
    trunk_bytes = primary["trunk_bytes"]
    quant_hist = dict(primary["quant_hist"])
    attn_indices = set(primary["attn_layer_indices"])
    rec_indices = set(primary["recurrent_layer_indices"])

    for sib in shard_files:
        if sib == p:
            continue
        sub = _parse_single_gguf_header_and_tensors(sib)
        if int(sub["meta"].get("split.no", shard_files.index(sib))) != shard_files.index(sib):
            raise ValueError(f"分片编号不符 {sib.name}")
        total_tensor_count += sub["tensor_count"]
        routed_expert_bytes += sub["routed_expert_bytes"]
        trunk_bytes += sub["trunk_bytes"]
        attn_indices |= sub["attn_layer_indices"]
        rec_indices |= sub["recurrent_layer_indices"]
        for qk, qv in sub["quant_hist"].items():
            quant_hist[qk] = quant_hist.get(qk, 0) + qv


    arch = str(meta.get("general.architecture") or "llama")

    def _arch_val(suffix: str, default: Any = None) -> Any:
        if f"{arch}.{suffix}" in meta:
            return meta[f"{arch}.{suffix}"]
        for k, v in meta.items():
            if k.endswith(f".{suffix}"):
                return v
        return default

    block_count = int(_arch_val("block_count", 32) or 32)
    ctx_train = int(_arch_val("context_length", 32768) or 32768)
    embd = int(_arch_val("embedding_length", 4096) or 4096)
    head_count = int(_arch_val("attention.head_count", 32) or 32)
    head_count_kv = int(_arch_val("attention.head_count_kv", head_count) or head_count)
    key_len = int(_arch_val("attention.key_length", max(64, embd // max(1, head_count))) or 128)
    val_len = int(_arch_val("attention.value_length", key_len) or key_len)
    expert_count = int(_arch_val("expert_count", 0) or 0)
    expert_used = int(_arch_val("expert_used_count", 0) or 0)

    # Determine exact full-attention layer count (from tensor directory if parsed, else metadata heuristics)
    if attn_indices or rec_indices:
        pure_full_attn = attn_indices - rec_indices
        full_attn_layers = len(pure_full_attn) if pure_full_attn else max(1, block_count - len(rec_indices))
    elif "qwen4" in arch.lower() or "hybrid" in arch.lower():
        qsa_hint = _arch_val("attention.full_layer_count", None)
        full_attn_layers = int(qsa_hint) if isinstance(qsa_hint, int) and qsa_hint > 0 else max(8, block_count // 4)
    elif isinstance(_arch_val("ssm.conv_kernel", None), int) and _arch_val("ssm.conv_kernel", 0) > 0:
        full_attn_layers = max(6, block_count // 4)
    else:
        full_attn_layers = block_count

    mmproj_siblings = sorted(p.parent.glob("*mmproj*.gguf"))
    mmproj_bytes = mmproj_siblings[0].stat().st_size if mmproj_siblings else 0

    is_moe = expert_count > 1 or routed_expert_bytes > 0 or "moe" in arch.lower() or "qwen4" in arch.lower()
    total_weight_mib = int(shard_total_bytes // (1024 * 1024))

    # Use exact tensor-level byte split if tensor directory was present; otherwise fallback to active_ratio math
    measured_total = routed_expert_bytes + trunk_bytes
    if is_moe and measured_total > 0 and routed_expert_bytes > 0:
        exact_trunk_ratio = trunk_bytes / measured_total
        trunk_vram_mib = int(round(total_weight_mib * exact_trunk_ratio))
        routed_experts_mib = max(0, total_weight_mib - trunk_vram_mib)
        sizing_source = "exact_tensor_directory"
    elif is_moe:
        active_ratio = (
            min(0.35, max(0.14, (expert_used / max(1, expert_count)) * 2.2))
            if expert_count >= 8 and expert_used > 0
            else 0.20
        )
        trunk_vram_mib = int(total_weight_mib * active_ratio)
        routed_experts_mib = max(0, total_weight_mib - trunk_vram_mib)
        sizing_source = "metadata_heuristic"
    else:
        trunk_vram_mib = total_weight_mib
        routed_experts_mib = 0
        sizing_source = "dense_full"

    if any(key.startswith("TYPE_") for key in quant_hist):
        sizing_source = "unknown_quant_estimate"
    dominant_quant = (
        max(quant_hist.items(), key=lambda kv: kv[1])[0]
        if quant_hist
        else "UNKNOWN"
    )

    return {
        "path": str(p),
        "name": str(meta.get("general.name") or p.stem),
        "architecture": arch,
        "gguf_version": version,
        "tensor_count": total_tensor_count,
        "dominant_quant": dominant_quant,
        "sizing_source": sizing_source,
        "is_moe": is_moe,
        "block_count": block_count,
        "full_attention_layers": full_attn_layers,
        "native_context_length": ctx_train,
        "embedding_length": embd,
        "head_count": head_count,
        "head_count_kv": head_count_kv,
        "key_length": key_len,
        "value_length": val_len,
        "expert_count": expert_count,
        "expert_used_count": expert_used,
        "total_weight_mib": total_weight_mib,
        "trunk_vram_mib": trunk_vram_mib,
        "routed_experts_mib": routed_experts_mib,
        "shards": [s.name for s in shard_files],
        "companion_mmproj": str(mmproj_siblings[0]) if mmproj_siblings else None,
        "companion_mmproj_mib": int(mmproj_bytes // (1024 * 1024)),
    }


def build_preset_model_profile(preset_id: str) -> dict[str, Any]:
    """Built-in reference model profiles for instant pre-download memory simulation."""
    presets: dict[str, dict[str, Any]] = {
        "qwen4-35b-a3b-iq4xs": {
            "name": "Qwen4-35B-A3B (UD-IQ4_XS + Hybrid GDN/QSA)",
            "architecture": "qwen4exp",
            "dominant_quant": "IQ4_XS",
            "sizing_source": "verified_reference",
            "is_moe": True,
            "block_count": 40,
            "full_attention_layers": 10,
            "native_context_length": 1048576,
            "embedding_length": 2048,
            "head_count": 16,
            "head_count_kv": 2,
            "key_length": 256,
            "value_length": 256,
            "expert_count": 64,
            "expert_used_count": 4,
            "total_weight_mib": 19800,
            "trunk_vram_mib": 3950,
            "routed_experts_mib": 15850,
            "companion_mmproj_mib": 860,
        },
        "qwen3-30b-a3b-q4km": {
            "name": "Qwen3/3.5-30B-A3B (Q4_K_M Sparse MoE)",
            "architecture": "qwen3moe",
            "dominant_quant": "Q4_K",
            "sizing_source": "verified_reference",
            "is_moe": True,
            "block_count": 48,
            "full_attention_layers": 48,
            "native_context_length": 131072,
            "embedding_length": 2048,
            "head_count": 32,
            "head_count_kv": 4,
            "key_length": 128,
            "value_length": 128,
            "expert_count": 128,
            "expert_used_count": 8,
            "total_weight_mib": 17900,
            "trunk_vram_mib": 3400,
            "routed_experts_mib": 14500,
            "companion_mmproj_mib": 720,
        },
        "dense-14b-q4km": {
            "name": "Qwen / Gemma / Phi 14B Dense (Q4_K_M)",
            "architecture": "qwen2",
            "dominant_quant": "Q4_K",
            "sizing_source": "verified_reference",
            "is_moe": False,
            "block_count": 48,
            "full_attention_layers": 48,
            "native_context_length": 131072,
            "embedding_length": 5120,
            "head_count": 40,
            "head_count_kv": 8,
            "key_length": 128,
            "value_length": 128,
            "expert_count": 0,
            "expert_used_count": 0,
            "total_weight_mib": 8600,
            "trunk_vram_mib": 8600,
            "routed_experts_mib": 0,
            "companion_mmproj_mib": 650,
        },
        "dense-8b-q4km": {
            "name": "Qwen / Llama 8B-9B Dense (Q4_K_M Entry)",
            "architecture": "llama",
            "dominant_quant": "Q4_K",
            "sizing_source": "verified_reference",
            "is_moe": False,
            "block_count": 32,
            "full_attention_layers": 32,
            "native_context_length": 131072,
            "embedding_length": 4096,
            "head_count": 32,
            "head_count_kv": 8,
            "key_length": 128,
            "value_length": 128,
            "expert_count": 0,
            "expert_used_count": 0,
            "total_weight_mib": 4950,
            "trunk_vram_mib": 4950,
            "routed_experts_mib": 0,
            "companion_mmproj_mib": 580,
        },
    }
    if preset_id not in presets:
        raise KeyError(f"Unknown model preset: {preset_id}")
    out = dict(presets[preset_id])
    out["preset_id"] = preset_id
    return out


def scan_directory_for_ggufs(directory: str | Path, max_depth: int = 3) -> list[dict[str, Any]]:
    """Scan a folder for primary .gguf models (skipping secondary shards & mmproj files)."""
    root = Path(directory)
    if not root.exists():
        return []
    results: list[dict[str, Any]] = []
    for path in sorted(root.rglob("*.gguf")):
        try:
            rel_parts = path.relative_to(root).parts
            if len(rel_parts) > max_depth:
                continue
        except ValueError:
            continue
        lname = path.name.lower()
        if "mmproj" in lname:
            continue
        m = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", lname)
        if m and m.group(1) != "00001":
            continue
        try:
            results.append(inspect_gguf_file(path))
        except Exception:
            continue
    return results


def calculate_kv_cache_mib(model: dict[str, Any], context_tokens: int, kv_quant: str = "q4_0") -> int:
    """Calculate exact KV cache footprint in MiB for the given architecture & context window."""
    if context_tokens < 1 or kv_quant.lower() not in KV_QUANT_BYTES_PER_ELEM:
        raise ValueError("Invalid context or KV type")
    bpe = KV_QUANT_BYTES_PER_ELEM[kv_quant.lower()]
    attn_layers = int(model.get("full_attention_layers") or model.get("block_count") or 32)
    kv_heads = int(model.get("head_count_kv") or 8)
    k_dim = int(model.get("key_length") or 128)
    v_dim = int(model.get("value_length") or k_dim)

    per_head = k_dim * 1.0625 + v_dim * 0.5625 if kv_quant.lower() == "k8v4" else (k_dim + v_dim) * bpe
    total_bytes = context_tokens * attn_layers * kv_heads * per_head
    hybrid_state_mib = 96 if attn_layers < int(model.get("block_count") or attn_layers) else 0
    return int(math.ceil(total_bytes / (1024 * 1024))) + hybrid_state_mib


def simulate_memory_budget(
    model: dict[str, Any],
    hardware: dict[str, Any],
    context_tokens: int = 131072,
    kv_quant: str = "q4_0",
    offload_vision_to_cpu: bool = True,
    speculative_mtp: bool = True,
    engine: str = "strata",
) -> dict[str, Any]:
    """Estimate VRAM, system RAM and commit before loading."""
    dgpu = (hardware.get("gpu") or {}).get("primary_dgpu") or {}
    mem = hardware.get("memory") or {}

    vram_total = max(0, int(dgpu.get("vram_total_mib") or 0))
    vram_free = max(0, min(vram_total, int(dgpu.get("vram_free_mib") or 0)))
    if dgpu.get("integrated") or dgpu.get("vram_source") == "unknown":
        vram_total = vram_free = 0
    avail_ram = max(0, int(mem.get("avail_ram_mib") or 0))
    avail_commit = max(0, int(mem.get("avail_commit_mib") or 0))
    wddm_cap = max(0, int(mem.get("wddm_shared_ceiling_mib") or 0))

    converted = engine == "strata" and model.get("sizing_source") == "strata_converted_estimate"
    # Leave room for mapped PLE, tokenizer, prompt processing and concurrent desktop apps.
    resident_reserve_gib = 10 if converted and mem.get("total_ram_mib", 0) <= 34000 else 4
    if vram_free < 4500:
        vram_reserve_mib = 896
    elif vram_free < 6000:
        vram_reserve_mib = 768
    else:
        vram_reserve_mib = 640

    usable_vram_budget = max(0, vram_free - vram_reserve_mib)

    kv_total_mib = calculate_kv_cache_mib(model, context_tokens, kv_quant)
    compute_and_mtp_mib = 580 if speculative_mtp else 340
    vision_vram_mib = 0 if offload_vision_to_cpu else int(model.get("companion_mmproj_mib") or 0)
    vision_cpu_ram_mib = int(model.get("companion_mmproj_mib") or 0) if offload_vision_to_cpu else 0

    is_moe = bool(model.get("is_moe"))
    warnings: list[str] = []

    if not vram_total or dgpu.get("vram_source") == "unknown":
        warnings.append("没有可信的独显余量，按 CPU 估算。")
    # llama.cpp can keep the entire MoE on the CPU. Strata still needs the GPU trunk.
    cpu_moe = (is_moe and engine == "llama.cpp"
               and usable_vram_budget < model["trunk_vram_mib"] + compute_and_mtp_mib + vision_vram_mib + 384)
    cpu_scratch = 0
    if is_moe and not cpu_moe:
        trunk_mib = int(model["trunk_vram_mib"])
        experts_total_mib = int(model["routed_experts_mib"])

        base_vram_need = trunk_mib + compute_and_mtp_mib + vision_vram_mib
        remaining_for_kv_and_hot_experts = usable_vram_budget - base_vram_need

        if remaining_for_kv_and_hot_experts < 384:
            status = "vram_overflow"
            tier_mode = "overflow"
            kv_vram_mib = max(0, remaining_for_kv_and_hot_experts)
            kv_ram_offload_mib = max(0, kv_total_mib - kv_vram_mib)
            hot_expert_vram_mib = 0
            est_decode_tps = "< 4 tok/s (VRAM Spillover)"
            warnings.append(
                f"dGPU free VRAM ({vram_free} MiB) is too tight for MoE trunk + reserve ({base_vram_need + vram_reserve_mib} MiB). Reclaim desktop VRAM via iGPU offload first."
            )
        else:
            if engine == "llama.cpp":
                kv_vram_mib = kv_total_mib if kv_total_mib <= remaining_for_kv_and_hot_experts else 0
            else:
                kv_vram_mib = min(kv_total_mib, int(remaining_for_kv_and_hot_experts * 0.72))
            kv_ram_offload_mib = max(0, kv_total_mib - kv_vram_mib)
            hot_expert_vram_mib = max(0, min(experts_total_mib, remaining_for_kv_and_hot_experts - kv_vram_mib))
            if engine == "llama.cpp":
                hot_expert_vram_mib = 0  # --cpu-moe without an explicit expert cache
            status = "optimal"

        cold_experts_mib = max(0, experts_total_mib - hot_expert_vram_mib)

        if status == "vram_overflow":
            pagelocked_ram_mib = 0
            mmap_stream_mib = cold_experts_mib
        elif ((not converted or (avail_ram >= 28672 and avail_commit >= 28672))
              and avail_ram >= cold_experts_mib + kv_ram_offload_mib + vision_cpu_ram_mib + 5120
              and avail_commit >= cold_experts_mib + kv_ram_offload_mib + vision_cpu_ram_mib + 6144
              and wddm_cap >= cold_experts_mib):
            tier_mode = "arena"
            pagelocked_ram_mib = cold_experts_mib
            mmap_stream_mib = 0
            est_decode_tps = "32 ~ 48 tok/s"
        elif avail_commit >= 12288 and avail_ram >= 8704:
            tier_mode = "resident"
            headroom_commit = resident_reserve_gib * 1024 + 256
            pagelocked_ram_mib = min(
                cold_experts_mib,
                max(0, min(wddm_cap, avail_commit - headroom_commit - kv_ram_offload_mib - vision_cpu_ram_mib,
                           avail_ram - headroom_commit - kv_ram_offload_mib - vision_cpu_ram_mib)),
            )
            mmap_stream_mib = max(0, cold_experts_mib - pagelocked_ram_mib)
            est_decode_tps = "24 ~ 31 tok/s"
            if avail_ram < cold_experts_mib + 2048:
                warnings.append(
                    "Full Arena expert preload disabled on <=32GB RAM to prevent 4.9 tok/s uncached SSD thrashing; using WDDM Page-Locked Resident pool instead."
                )
        else:
            tier_mode = "warm_mmap"
            pagelocked_ram_mib = 0
            mmap_stream_mib = cold_experts_mib
            est_decode_tps = "11 ~ 17 tok/s"
            if status == "optimal":
                status = "commit_constrained"
            warnings.append(
                f"Available Commit ({round(avail_commit/1024, 1)} GiB) or Free RAM ({round(avail_ram/1024, 1)} GiB) is below Resident threshold; falling back to Warm Mmap safety tier."
            )

        vram_allocated_mib = trunk_mib + compute_and_mtp_mib + vision_vram_mib + kv_vram_mib + hot_expert_vram_mib
        ram_allocated_mib = pagelocked_ram_mib + kv_ram_offload_mib + vision_cpu_ram_mib
    else:
        total_w = int(model["total_weight_mib"])
        blocks = max(1, int(model["block_count"]))
        mib_per_layer = total_w / blocks

        # llama.cpp assigns each layer's KV to the same device as its weights.
        vram_for_weights = max(0, usable_vram_budget - compute_and_mtp_mib - vision_vram_mib)
        if engine == "llama.cpp":
            mib_per_layer += kv_total_mib / blocks
        else:
            vram_for_weights = max(0, vram_for_weights - min(kv_total_mib, 1536))
        gpu_layers = 0 if cpu_moe else max(0, min(blocks, int(vram_for_weights // max(1.0, mib_per_layer))))
        gpu_weight_mib = int(round(gpu_layers * total_w / blocks))
        cpu_weight_mib = max(0, total_w - gpu_weight_mib)

        kv_vram_mib = min(kv_total_mib, max(0, usable_vram_budget - gpu_weight_mib - compute_and_mtp_mib - vision_vram_mib))
        if engine == "llama.cpp":
            kv_vram_mib = math.ceil(kv_total_mib * gpu_layers / blocks)
        if gpu_layers == 0:
            compute_and_mtp_mib = 0
            # CPU scratch is not a projector allocation.
            kv_vram_mib = 0
        kv_ram_offload_mib = max(0, kv_total_mib - kv_vram_mib)

        vram_allocated_mib = gpu_weight_mib + kv_vram_mib + compute_and_mtp_mib + vision_vram_mib
        pagelocked_ram_mib = cpu_weight_mib
        mmap_stream_mib = 0
        hot_expert_vram_mib = 0
        trunk_mib = gpu_weight_mib
        ram_allocated_mib = cpu_weight_mib + kv_ram_offload_mib + vision_cpu_ram_mib

        if engine == "llama.cpp":
            # Includes CPU runtime, staging buffers and memory-mapped embeddings.
            cpu_scratch = 320 if total_w <= 1024 and context_tokens <= 8192 else 640
        if gpu_layers == 0 and engine == "llama.cpp":
            tier_mode, status = "cpu", "partial_slowdown"
            est_decode_tps = "CPU 模式，速度待测"
        elif gpu_layers == blocks and kv_ram_offload_mib == 0:
            tier_mode = "full_gpu"
            status = "optimal"
            est_decode_tps = "35 ~ 65 tok/s"
        elif cpu_weight_mib + kv_ram_offload_mib <= avail_ram - 1536:
            tier_mode = f"partial_gpu_{gpu_layers}_of_{blocks}"
            status = "optimal" if gpu_layers >= blocks * 0.65 else "partial_slowdown"
            est_decode_tps = "14 ~ 26 tok/s" if gpu_layers >= blocks * 0.65 else "6 ~ 13 tok/s"
            warnings.append(
                f"Dense model exceeds free VRAM: offloading {gpu_layers}/{blocks} layers to dGPU and {blocks - gpu_layers} layers to System RAM."
            )
        else:
            tier_mode = "overflow"
            status = "ram_overflow"
            est_decode_tps = "< 3 tok/s (OOM Risk)"
            warnings.append("Model + KV exceeds both VRAM and safe available RAM. Switch to a sparse MoE or smaller quantization.")

    if not is_moe and not gpu_layers and engine != "llama.cpp":
        cpu_scratch = 512
    ram_allocated_mib += cpu_scratch
    ram_reserve = 1280 if engine == "llama.cpp" and mem.get("total_ram_mib", 0) <= 8192 else 1536
    if converted and (avail_ram < 16384 or avail_commit < 20480):
        status, tier_mode = "ram_overflow", "overflow"
        warnings.append("35B 转换模型的本机保护线为可用内存 16 GiB、可用提交余量 20 GiB，建议换小模型。")
    elif context_tokens > int(model.get("native_context_length") or context_tokens):
        status, tier_mode = "context_overflow", "overflow"
        warnings.append("超过模型原生上下文。")
    elif tier_mode != "overflow" and (ram_allocated_mib + ram_reserve > avail_ram or ram_allocated_mib + 1536 > avail_commit):
        status, tier_mode = "ram_overflow", "overflow"
        warnings.append("可用内存或系统提交余量不足，请减少上下文或选择更小的模型。")
    elif tier_mode != "overflow" and vram_allocated_mib > usable_vram_budget:
        status, tier_mode = "vram_overflow", "overflow"
        warnings.append("显存预算不足。")
    if tier_mode == "overflow":
        est_decode_tps = "不可启动"
    elif not vram_total or not vram_free:
        est_decode_tps = "CPU 模式，速度待测"
    return {
        "status": status,
        "tier_mode": tier_mode,
        "context_tokens": context_tokens,
        "kv_quant": kv_quant,
        "kv_total_mib": kv_total_mib,
        "offload_vision_to_cpu": offload_vision_to_cpu,
        "speculative_mtp": speculative_mtp,
        "estimated_decode_speed": est_decode_tps,
        "vram_budget": {
            "total_dgpu_mib": vram_total,
            "free_before_launch_mib": vram_free,
            "safety_reserve_mib": vram_reserve_mib,
            "trunk_or_gpu_layers_mib": trunk_mib,
            "hot_experts_vram_mib": hot_expert_vram_mib,
            "kv_cache_vram_mib": kv_vram_mib,
            "compute_and_spec_mib": compute_and_mtp_mib,
            "vision_vram_mib": vision_vram_mib,
            "allocated_total_mib": vram_allocated_mib,
            "headroom_remaining_mib": vram_free - vram_allocated_mib,
        },
        "host_memory_budget": {
            "resident_reserve_gib": resident_reserve_gib,
            "avail_ram_mib": avail_ram,
            "avail_commit_mib": avail_commit,
            "wddm_shared_ceiling_mib": wddm_cap,
            "pagelocked_resident_mib": pagelocked_ram_mib,
            "mmap_paged_mib": mmap_stream_mib,
            "kv_cache_ram_offload_mib": kv_ram_offload_mib,
            "vision_cpu_sidecar_mib": vision_cpu_ram_mib,
            "cpu_scratch_mib": cpu_scratch,
            "allocated_host_ram_mib": ram_allocated_mib,
        },
        "warnings": warnings,
    }


def run_pareto_autotune_matrix(
    model: dict[str, Any],
    hardware: dict[str, Any],
    engine: str = "strata",
) -> dict[str, Any]:
    """Evaluate a full grid of (Context Window x KV Quant) candidates on this hardware
    and recommend Pareto-optimal profiles for Max Speed, Balanced Productivity, and Max Context.
    """
    native_max = int(model.get("native_context_length") or 131072)
    ctx_candidates = sorted({min(native_max, c) for c in (4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288)})
    kv_candidates = ["q8_0", "k8v4", "q4_0"] if engine.lower() == "strata" else ["f16", "q8_0", "q4_0"]

    quality_weight = {"f16": 1.0, "q8_0": 0.97, "int8": 0.97, "k8v4": 0.95, "q4_0": 0.91}
    rows: list[dict[str, Any]] = []

    for ctx in ctx_candidates:
        for kv in kv_candidates:
            sim = simulate_memory_budget(
                model=model,
                hardware=hardware,
                context_tokens=ctx,
                kv_quant=kv,
                offload_vision_to_cpu=True,
                speculative_mtp=True,
                engine=engine,
            )
            vb = sim["vram_budget"]
            hb = sim["host_memory_budget"]
            feasible = sim["status"] == "optimal"
            # Prefer high VRAM KV residency ratio (less host KV spill) + higher context + higher KV precision
            kv_res_ratio = vb["kv_cache_vram_mib"] / max(1, sim["kv_total_mib"])
            score = (
                (45.0 if feasible else -50.0)
                + (kv_res_ratio * 30.0)
                + (math.log2(ctx / 16384) * 6.0)
                + (quality_weight.get(kv, 0.9) * 18.0)
            )
            rows.append(
                {
                    "context_tokens": ctx,
                    "context_label": f"{ctx // 1024}K",
                    "kv_quant": kv,
                    "status": sim["status"],
                    "feasible": feasible,
                    "tier_mode": sim["tier_mode"],
                    "vram_allocated_mib": vb["allocated_total_mib"],
                    "vram_headroom_mib": vb["headroom_remaining_mib"],
                    "kv_vram_residency_pct": int(round(kv_res_ratio * 100)),
                    "host_ram_mib": hb["allocated_host_ram_mib"],
                    "estimated_decode_speed": sim["estimated_decode_speed"],
                    "pareto_score": round(score, 1),
                }
            )

    feasible_rows = [r for r in rows if r["feasible"]]
    pool = feasible_rows
    if not pool:
        return {"engine": engine, "model_name": model.get("name"), "candidates": rows, "recommendations": {}}

    best_balanced = max(pool, key=lambda r: r["pareto_score"])
    best_max_ctx = max(pool, key=lambda r: (r["context_tokens"], r["kv_vram_residency_pct"], r["pareto_score"]))
    best_fast = max(pool, key=lambda r: (r["kv_vram_residency_pct"], -r["context_tokens"], r["pareto_score"]))

    return {
        "engine": engine,
        "model_name": model.get("name"),
        "candidates": rows,
        "recommendations": {
            "balanced_productivity": best_balanced,
            "max_safe_context": best_max_ctx,
            "fastest_response": best_fast,
        },
    }
