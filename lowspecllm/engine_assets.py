"""Pinned native llama.cpp binaries and layout shared by the installer and planner."""
from __future__ import annotations

from pathlib import Path
import platform

from .catalog import Asset


# Official releases only. Intel builds were removed upstream in ggml-org/llama.cpp#34402.
# Both Mac releases target macOS 13.3. Intel uses AVX2 + FMA, Apple Silicon supports Metal.
# The Windows ARM64 CPU build uses cmake/arm64-windows-llvm.cmake (-march=armv8.7-a).
def _release(name: str, size: int, sha: str) -> Asset:
    tag = name.split("-")[1]
    return Asset(name, size, sha, f"https://github.com/ggml-org/llama.cpp/releases/download/{tag}/{name}")


ENGINES = {
    "cpu": _release("llama-b13689-bin-win-cpu-x64.zip", 27771354,
                    "31a6fbf02585597785f319d1b2a2a28e23af658fb9e9bd67637d7ce36463ed03"),
    "vulkan": _release("llama-b13689-bin-win-vulkan-x64.zip", 31168276,
                       "3511cbf8e60bcaa85bc11d5ad52ac5f1524992f76ff96f260975c1d8215c00f5"),
    "win-arm64": _release("llama-b13689-bin-win-cpu-arm64.zip", 15595958,
                          "d9795ff6873deb4ae2cfdbe63ce0e276a05ee8873f62f625c5a6d2e3c8a5eb38"),
    "mac-arm64": _release("llama-b13689-bin-macos-arm64.tar.gz", 17910559,
                          "f32c2a356a543af62a5b0ac607fed704271279d1dba05ce4650268f40adb0a19"),
    "mac-x64": _release("llama-b13074-bin-macos-x64.tar.gz", 12817587,
                        "b50c676649b6111d562fe105818d654164584ebd518d6b86c48287cb06730106"),
}

# Upper bound on unpacked bytes, then SHA-256 of sorted name + NUL + binary SHA-256 records.
# The upper bound includes every dylib alias for volumes without hardlink support.
TREES = {
    "cpu": (72817437, "2004961ce82706932b5b3ceab4063ccedffc4eaaf6f8706d127c0f7ab37facf9"),
    "vulkan": (81343261, "440c2263f6324879400651a87ac4005f3f4217271a18116433bc3d47e16f2ddf"),
    "win-arm64": (35583261, "f0a2e44e63eabe1202afe329e9a060691b4be6c5cdb2b82b6d5d011597c61b38"),
    "mac-arm64": (96184054, "94fe2400bd3b23d0d9ac43c07b90dbcbdb0e4559a45a3cfb575e9bc707c31d15"),
    "mac-x64": (68922766, "041fbaf5f878bd3aff0a8ccf763a585581499a921c2cf9f884efb3d3a4a249b7"),
}


def platform_engine(os_name: str, arch: str) -> str:
    system = os_name.strip().casefold()
    machine = arch.strip().casefold()
    arm = machine in ("arm64", "aarch64")
    if not arm and machine not in ("x86_64", "amd64", "x64"):
        return ""
    if system.startswith("windows"):
        return "win-arm64" if arm else "cpu"
    if system.startswith(("macos", "darwin", "mac os x")):
        return "mac-arm64" if arm else "mac-x64"
    return ""


def native_engine() -> str:
    from .hardware import native_arch  # Includes Rosetta and Windows ARM64 emulation checks.
    return platform_engine(platform.system(), native_arch())


def engine_layout(archive_name: str) -> tuple[str, str]:
    if archive_name.endswith(".tar.gz"):
        return archive_name.removesuffix(".tar.gz"), "llama-server"
    return Path(archive_name).stem, "llama-server.exe"
