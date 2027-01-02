"""Check tested binaries and assemble the only files allowed into a stable release."""
import hashlib
import json
import os
from pathlib import Path
import plistlib
import shutil
import struct
import zipfile

from circle import ARCHIVE, require
from version import stamp, version

LITE = "LowSpecLLM-Lite-x64.zip"
OFFLINE = "LowSpecLLM-Offline-x64.zip"
SETUP = "LowSpecLLM-Setup-x64.exe"
WIN_ARM = "LowSpecLLM-win-arm64.zip"
INTEL = "LowSpecLLM-macos-x64.zip"
MATRIX = "hardware-matrix.csv"
NAMES = {LITE, OFFLINE, SETUP, WIN_ARM, INTEL, ARCHIVE, MATRIX}
SUMS = "SHA256SUMS.txt"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_package(path, value):
    mac = path.name in (ARCHIVE, INTEL)
    app = "LowSpecLLM.app/Contents/"
    root = app + "Resources/" if mac else "LowSpecLLM/"
    with zipfile.ZipFile(path) as z:
        require(len(z.namelist()) == len(set(z.namelist())) and z.testzip() is None, "Damaged ZIP")
        for name in z.namelist():
            require(not name.startswith("/") and ".." not in name.split("/") and "\\" not in name,
                    "Unexpected archive path")
        sources = [*Path("lowspecllm").glob("*.py"), *Path("lowspecllm/static").glob("*.html"),
                   *Path("recipes").glob("*.json")]
        for src in sources:
            require(z.read(root + src.as_posix()).replace(b"\r\n", b"\n") ==
                    src.read_bytes().replace(b"\r\n", b"\n"), "Source mismatch " + str(src))
        if mac:
            require(z.read(root + "mac_entry.py").splitlines() == Path("desktop/mac_entry.py").read_bytes().splitlines(), "Mac entry")
            require(plistlib.loads(z.read(app + "Info.plist"))["CFBundleShortVersionString"] == value,
                    "Mac version mismatch")
            arch = 0x0100000c if path.name == ARCHIVE else 0x01000007
            for exe in [app + "MacOS/LowSpecLLM", root + "python/bin/python3.13"]:
                require(struct.unpack("<II", z.read(exe)[:8]) == (0xfeedfacf, arch)
                        and z.getinfo(exe).external_attr >> 16 & 0o111, "Mac architecture mismatch")
        else:
            exe = z.read(root + "python/python.exe")
            offset = struct.unpack_from("<I", exe, 60)[0]
            require(exe[offset:offset+4] == b"PE\0\0" and struct.unpack_from("<H", exe, offset+4)[0]
                    == (0xaa64 if path.name == WIN_ARM else 0x8664), "Windows architecture mismatch")
            require(any(s.endswith(".gguf") for s in z.namelist()) == (path.name == OFFLINE), "Weights")
            for line in z.read(root + SUMS).decode().splitlines():
                expected, member = line.split("  ", 1)
                with z.open(root + member) as f:
                    require(hashlib.file_digest(f, "sha256").hexdigest() == expected, "Bad file " + member)


def main():
    sha = os.environ["GITHUB_SHA"]
    stamp(sha)
    value = version()
    incoming = Path("incoming")
    apple = incoming / "tested-apple"
    info = json.loads((apple / "evidence.json").read_text())
    require(info["sha"] == sha and info["15"] and info["26"], "Wrong Apple proof")
    x64 = incoming / "tested-windows-2025"
    sources = [x64 / n for n in [LITE, OFFLINE, MATRIX, SETUP]] + [
        incoming / "tested-windows-11-arm" / WIN_ARM,
        incoming / "tested-macos-15-intel" / INTEL, apple / "15" / ARCHIVE]
    out = Path("release")
    out.mkdir()
    for p in sources + [incoming / "tested-macos-26-intel" / INTEL, apple / "26" / ARCHIVE]:
        require(p.is_file() and p.stat().st_size > 0, str(p))
        if p.suffix == ".zip":
            check_package(p, value)
    require({p.name for p in sources} == NAMES, "Missing platform")
    for p in sources:
        shutil.copyfile(p, out / p.name)
    (out / SUMS).write_bytes("".join(f"{digest(out / n)}  {n}\n" for n in sorted(NAMES)).encode())
    url = f"{os.environ['GITHUB_SERVER_URL']}/{os.environ['GITHUB_REPOSITORY']}/actions/runs/{os.environ['GITHUB_RUN_ID']}"
    notes = f"""## LowSpecLLM {value}

首次使用建议选择「即刻体验」。启动器会识别硬件，按所选方案下载并校验引擎与权重。

| 系统 | 下载文件 |
|---|---|
| Windows x64 安装版 | {SETUP} |
| Windows x64 轻量便携版 | {LITE} |
| Windows x64 离线版（含 0.5B 模型） | {OFFLINE} |
| Windows 11 ARM64 | {WIN_ARM} |
| Mac 苹果芯片 | {ARCHIVE} |
| Mac Intel（需 AVX2 和 FMA） | {INTEL} |

Windows 程序未签名，Mac 程序使用临时签名，未经过 Apple 公证。请核对 {SUMS}，保留系统安全设置。

[Windows 与 Intel Mac 原生测试]({url}) · [Apple Silicon 原生测试]({info['url']})

- {info['15']}
- {info['26']}

云端虚拟机用于功能测试，不能代表实体设备速度。{MATRIX} 记录模拟配置下的推荐结果。
"""
    Path("notes.md").write_text(notes, encoding="utf8")
    with open(os.environ["GITHUB_OUTPUT"], "a") as f:
        print("tag=v" + value, file=f)
        print("checksum=" + digest(out / SUMS), file=f)
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf8") as f:
        print(notes, file=f)
    print((out / SUMS).read_text())


if __name__ == "__main__":
    main()
