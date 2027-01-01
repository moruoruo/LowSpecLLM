"""Synthetic planning matrix. No drivers, network requests, downloads or device benchmarks."""
import argparse
from collections import Counter
import csv
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lowspecllm.profiles import recommend

# Display label, system memory in GiB, physical cores, dedicated VRAM in GiB.
# These are capacity examples, not claims about the exact specs of retail machines.
WINDOWS = [
    ("CPU only", 4, 2, 0), ("Intel UHD 620", 8, 4, 0), ("Intel Iris Xe", 16, 8, 0),
    ("Intel Arc 140V", 16, 8, 0), ("Intel Arc B390", 32, 16, 0),
    ("AMD Vega 8", 8, 4, 0), ("AMD Radeon 780M", 16, 8, 0),
    ("AMD Radeon 890M", 32, 12, 0), ("AMD Radeon 8060S", 128, 16, 0),
    ("GTX 1050", 8, 4, 2), ("GTX 1650", 8, 4, 4), ("GTX 1660", 16, 6, 6),
    ("RTX 2060", 16, 6, 6), ("RTX 3050 Laptop", 8, 6, 4), ("RTX 3060", 16, 6, 12),
    ("RTX 3080", 32, 8, 10), ("RTX 4060 Laptop", 32, 16, 8), ("RTX 4070", 32, 12, 12),
    ("RTX 4090", 64, 16, 24), ("RTX 5060", 16, 8, 8), ("RTX 5090", 96, 16, 32),
    ("AMD RX 580", 8, 4, 8), ("AMD RX 6600", 16, 6, 8), ("AMD RX 7800 XT", 32, 8, 16),
    ("AMD RX 9070 XT", 32, 12, 16), ("Intel Arc A380", 16, 6, 6),
    ("Intel Arc A770", 32, 8, 16), ("Intel Arc B580", 32, 12, 12),
]
SAMPLES = [("Windows 11" if i >= 10 else "Windows 10", "AMD64", "cpu", *row)
           for i, row in enumerate(WINDOWS)]
SAMPLES += [("Windows 11", "ARM64", "win-arm64", "Adreno / ARM64", gb, 8, 0)
            for gb in (8, 16, 32, 64)]
SAMPLES += [("macOS 15", "x86_64", "mac-x64", "Intel Mac AVX2 + FMA", gb, 4, 0)
            for gb in (8, 16, 32, 64)]
SAMPLES += [("macOS 26", "arm64", "mac-arm64", label, gb, cores, 0) for label, gb, cores in [
    ("M1", 8, 8), ("M1 Pro", 16, 10), ("M1 Max", 32, 10), ("M1 Ultra", 128, 20),
    ("M2", 24, 8), ("M2 Pro", 32, 12), ("M2 Max", 96, 12), ("M2 Ultra", 192, 24),
    ("M3", 8, 8), ("M3 Pro", 18, 11), ("M3 Max", 36, 14), ("M3 Ultra", 512, 32),
    ("M4", 16, 10), ("M4 Pro", 24, 12), ("M4 Max", 48, 16),
    ("M5", 16, 10), ("M5", 32, 10), ("Apple Silicon", 64, 16)]]
HEADER = ["系统", "架构", "模拟配置", "内存GiB", "核心", "独显GiB", "可用内存MiB", "可用显存MiB",
          "磁盘可用GiB", "策略", "限制", "推荐", "引擎", "运行包", "上下文", "可用方案数", "说明"]


def evaluate():
    # Use real disk budgeting, substitute only the volume, available bytes and empty file inventory.
    volume = SimpleNamespace(free=0)
    with patch("lowspecllm.starter._volume", lambda folder: (1, folder)), \
         patch("lowspecllm.starter.shutil.disk_usage", lambda _: volume), \
         patch.object(Path, "is_file", return_value=False):
        for system, arch, native, label, ram, cores, vram in SAMPLES:
            for situation, pct, vpct, disk in [
                ("正常", 75, 90, 64), ("后台负载", 42, 35, 64), ("内存紧张", 0, 70, 64),
                ("磁盘不足", 75, 90, 0), ("小容量磁盘", 75, 90, 2), ("无法读取内存", -1, 90, 64),
                ("图形接口不可用", 75, 0, 64), ("提交不足或内存耗尽", 75, 90, 64)]:
                volume.free = disk << 30
                free = ram * 1024 * pct // 100 if pct > 0 else (700 if pct == 0 else 0)
                commit = free if native.startswith("mac") else free + 2048
                if situation.startswith("提交"):
                    commit = 800
                    if native.startswith("mac"):
                        free = commit
                avail = vram * 1024 * vpct // 100
                card = dict(name=label, integrated=False, vram_total_mib=vram * 1024, vram_free_mib=avail,
                            vram_source="dxgi+pdh" if vpct else "unknown")
                gpu = dict(primary_dgpu=card if vram else None, metal_available=bool(vpct),
                           unified_memory=native == "mac-arm64",
                           igpus=[] if label == "CPU only" else [dict(name="集显" if vram else label)])
                audit = dict(os=system, cpu=dict(architecture=arch, physical_cores=cores), gpu=gpu,
                             memory=dict(total_ram_mib=ram*1024, avail_ram_mib=free, avail_commit_mib=commit))
                for mode, limit in (("auto", 0), ("cpu", 2048)):
                    plans = recommend(audit, Path("empty"), dict(engine_preference=mode, context_limit=limit))
                    valid = [p for p in plans if p["available"]]
                    chosen = [p for p in plans if p["recommended"]]
                    assert len(plans) == 5 and chosen == valid[:1], (label, situation)
                    if min(free, commit) < 1024 or disk == 0:
                        assert not valid, (label, situation, valid[0])
                    if situation == "正常":
                        assert valid, label
                    for p in plans:
                        gpu_allowed = mode == "auto" and p["id"] != "qwen05" and vpct
                        engine = ("metal" if gpu_allowed and native == "mac-arm64" else
                                  "vulkan" if gpu_allowed and native == "cpu" and avail >= 2048 else "cpu")
                        assert p["engine"] == engine and p["benefit"] and p["tradeoff"], p
                        assert p["runtime_profile"] == ("vulkan" if engine == "vulkan" else native), p
                        assert not limit or p["context_tokens"] <= limit
                        if p["available"]:
                            assert p["required_bytes"] <= volume.free
                    p = plans[0]
                    yield [system, arch, label, ram, cores, vram, free, avail, disk, mode, situation,
                           p["id"] if valid else "无", p["engine"] if valid else "", p["runtime_profile"],
                           p["context_tokens"] if valid else 0, len(valid), p["reason"]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    rows = list(evaluate())
    print("Synthetic profiles", len(SAMPLES), "cases", len(rows), "plans", len(rows)*5,
          "outcomes", dict(Counter(r[12] or "blocked" for r in rows)))
    if args.csv:
        with args.csv.open("w", newline="", encoding="utf-8-sig") as f:
            csv.writer(f).writerows([HEADER, *rows])
