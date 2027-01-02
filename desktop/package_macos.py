"""Build on the target Mac. Bundle CPython and the launcher, never weights or local settings."""
import argparse
import hashlib
from pathlib import Path
import platform
import plistlib
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lowspecllm import __version__

PYTHON = {
    "arm64": ("aarch64", "d48c41b0e03bb060c3a87e18b00e4b1947671fb0286fa6c9066e1637f40c82c8"),
    "x86_64": ("x86_64", "f42a1c210e73a27dcbecb5bafc0ef6733b5d9f2606c73fc714ecef3e3428cfc0"),
}


def run(*args):
    subprocess.run(list(map(str, args)), check=True)


def build(dest, arch):
    arch = arch or platform.machine()
    if sys.platform != "darwin" or arch not in PYTHON:
        raise SystemExit("Build on a native Apple Silicon or Intel Mac")
    target, checksum = PYTHON[arch]
    app = dest / "LowSpecLLM.app"
    contents = app / "Contents"
    resources = contents / "Resources"
    resources.mkdir(parents=True)
    (contents / "MacOS").mkdir()
    with tempfile.TemporaryDirectory() as folder:
        archive = Path(folder) / "python.tar.gz"
        url = ("https://github.com/astral-sh/python-build-standalone/releases/download/20261215/"
               f"cpython-3.13.18%2B20261215-{target}-apple-darwin-install_only_stripped.tar.gz")
        run("/usr/bin/curl", "--fail", "--silent", "--show-error", "--location", "--retry", "3",
            "--proto", "=https", "--output", archive, url)
        if hashlib.sha256(archive.read_bytes()).hexdigest() != checksum:
            raise ValueError("CPython bundle checksum mismatch")
        run("/usr/bin/tar", "-xzf", archive, "-C", resources)
    for pattern in ("lowspecllm/*.py", "lowspecllm/static/*.html", "recipes/*.json",
                    "docs/licenses/*", "docs/COMPATIBILITY.md", "LICENSE", "README.md"):
        for source in ROOT.glob(pattern):
            path = resources / source.relative_to(ROOT)
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, path)
    shutil.copyfile(ROOT / "desktop/mac_entry.py", resources / "mac_entry.py")
    info = dict(CFBundleName="LowSpecLLM", CFBundleExecutable="LowSpecLLM",
                CFBundleIdentifier="io.github.moruoruo.LowSpecLLM", CFBundlePackageType="APPL",
                CFBundleVersion=__version__, CFBundleShortVersionString=__version__,
                NSHighResolutionCapable=True, LSMinimumSystemVersion="13.3",
                NSAppleEventsUsageDescription="选择本机模型和下载目录")
    (contents / "Info.plist").write_bytes(plistlib.dumps(info))
    run("xcrun", "swiftc", "-swift-version", "5", "-O", "-target", arch + "-apple-macosx13.3",
        ROOT / "desktop/MacLauncher.swift", "-o", contents / "MacOS/LowSpecLLM")
    run("/usr/bin/codesign", "--force", "--sign", "-", app)
    run("/usr/bin/codesign", "--verify", app)
    for executable in (contents / "MacOS/LowSpecLLM", resources / "python/bin/python3.13"):
        run("xcrun", "lipo", executable, "-verify_arch", arch)
    if arch == platform.machine():
        run(contents / "MacOS/LowSpecLLM", "--self-test")
    else:
        print("Cross-compiled build. Architecture and signatures only, no native inference test.")
    suffix = "arm64" if arch == "arm64" else "x64"
    run("ditto", "-c", "-k", "--keepParent", app, dest / f"LowSpecLLM-macos-{suffix}.zip")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dest", type=Path, required=True)
    parser.add_argument("--arch", choices=tuple(PYTHON))
    args = parser.parse_args()
    build(args.dest.resolve(), args.arch)
