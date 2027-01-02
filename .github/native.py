"""Build and run the actual CI payloads, without repository write permissions."""
import hashlib
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import zipfile

from version import stamp

OUT = Path("dist")
PY = sys.executable


def run(*args):
    subprocess.run([str(a) for a in args], check=True)


def unpack_and_test(archive, folder, profile, offline=False):
    with zipfile.ZipFile(archive) as z:
        z.extractall(folder)
    root = folder / "LowSpecLLM"
    run(root / "python/python.exe", "-X", "utf8", "-B", "tools/native_smoke.py",
        root, profile, *(["--offline"] if offline else []))


def windows(profile):
    run("pwsh", "-NoProfile", "-File", "desktop/build_desktop.ps1")
    if profile == "win-arm64":
        file = OUT / "LowSpecLLM-win-arm64.zip"
        run(PY, "-B", "desktop/package.py", "--dest", "build/arm", "--arm64", "--zip", file)
        unpack_and_test(file, Path("arm test"), profile)
        return
    file = OUT / "LowSpecLLM-Lite-x64.zip"
    run(PY, "-B", "desktop/package.py", "--dest", "build/lite", "--zip", file)
    unpack_and_test(file, Path("lite test"), profile)
    run(PY, "-B", "tools/compat_matrix.py", "--csv", OUT / "hardware-matrix.csv")
    file = OUT / "LowSpecLLM-Offline-x64.zip"
    run(PY, "-B", "desktop/package.py", "--dest", "build/offline", "--offline", "--zip", file)
    unpack_and_test(file, Path("offline test"), profile, True)
    compiler = Path(os.environ["ProgramFiles(x86)"]) / "NSIS/makensis.exe"
    if not compiler.exists() and not shutil.which("makensis.exe"):
        run("choco", "install", "nsis", "-y", "--no-progress")
    installer = OUT / "LowSpecLLM-Setup-x64.exe"
    run(PY, "-B", "desktop/package.py", "--dest", "build/installer", "--setup", installer,
        "--makensis", compiler if compiler.exists() else "makensis.exe")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "installed"
        run(installer.resolve(), "/S", "/PORTABLE", "/D=" + str(root))
        manifest = Path("build/installer/SHA256SUMS.txt")
        if (root / manifest.name).read_bytes() != manifest.read_bytes():
            raise ValueError("Installer manifest mismatch")
        for line in manifest.read_text(encoding="utf8").splitlines():
            checksum, name = line.split("  ", 1)
            if hashlib.sha256((root / name).read_bytes()).hexdigest() != checksum:
                raise ValueError("Installer payload mismatch: " + name)
        run(root / "python/python.exe", "-X", "utf8", "-B", "tools/native_smoke.py", root, "cpu")


def mac(profile, major):
    if platform.mac_ver()[0].split(".")[0] != major:
        raise ValueError("Wrong macOS image")
    run(PY, "-B", "desktop/package_macos.py", "--dest", OUT)
    archive = OUT / ("LowSpecLLM-macos-" + ("arm64" if profile == "mac-arm64" else "x64") + ".zip")
    run("ditto", "-x", "-k", archive, "unpacked")
    app = Path("unpacked/LowSpecLLM.app")
    run("codesign", "--verify", app)
    run(app / "Contents/MacOS/LowSpecLLM", "--self-test")
    res = app / "Contents/Resources"
    os.environ["SSL_CERT_FILE"] = "/etc/ssl/cert.pem"
    run(res / "python/bin/python3.13", "-I", "-B", "tools/native_smoke.py", res, profile)


def main(profile, major, sha):
    expected = {"cpu": ("Windows", "amd64"), "win-arm64": ("Windows", "arm64"),
                "mac-x64": ("Darwin", "x86_64"), "mac-arm64": ("Darwin", "arm64")}
    if (platform.system(), platform.machine().lower()) != expected[profile]:
        raise ValueError("Unexpected native host or interpreter")
    stamp(sha)
    OUT.mkdir()
    run(PY, "-X", "utf8", "-B", "-m", "unittest", "discover", "-s", "tests")
    if platform.system() == "Windows":
        windows(profile)
    else:
        mac(profile, major)


if __name__ == "__main__":
    main(*sys.argv[1:])
