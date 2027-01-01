"""Build a portable x64 tree with pinned assets and no developer configuration."""
import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lowspecllm import __version__
from lowspecllm.starter import Asset, ENGINES, MODEL, download, unpack_engine, digest

PYTHON = Asset("python-3.14.5-embed-amd64.zip", 12048447,
               "ba6bd811c4eedb19195cf275770ef127e893d63701e24152606e2cb76f6d876a",
               "https://www.python.org/ftp/python/3.14.5/python-3.14.5-embed-amd64.zip")


def build(dest, cache, offline, include_cpu=False):
    if not (ROOT / 'LowSpecLLM-Desktop.exe').is_file():
        raise ValueError('Build the WPF launcher first.')
    dest.mkdir(parents=True, exist_ok=False)
    for pattern in ("README.md", "LICENSE", "pyproject.toml", "Start-LowSpecLLM.bat",
                    "LowSpecLLM-Desktop.exe", "desktop/*.ps1", "desktop/*.cs", "desktop/*.nsi", "desktop/*.py",
                    "lowspecllm/*.py", "lowspecllm/*.ps1", "lowspecllm/static/*.html",
                    "recipes/*.json", "tests/*.py", "docs/BUILD.md", "docs/TESTING.md", "docs/launcher.png", "docs/licenses/*"):
        for src in ROOT.glob(pattern):
            to = dest / src.relative_to(ROOT)
            to.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, to)
    with zipfile.ZipFile(download(PYTHON, cache)) as z:
        z.extractall(dest / "python")
    (dest / "python/python314._pth").write_text("python314.zip\n.\n..\n", encoding="ascii")
    for name, engine in ENGINES.items():
        if offline or (name == "cpu" and include_cpu):
            unpack_engine(download(engine, cache), dest / "runtime")
    if offline:
        folder = dest / "models/starter"
        folder.mkdir(parents=True)
        shutil.copyfile(download(MODEL, cache), folder / MODEL.name)
    manifest = "".join(f"{digest(f)}  {f.relative_to(dest).as_posix()}\n"
                       for f in sorted(dest.rglob("*")) if f.is_file())
    (dest / "SHA256SUMS.txt").write_text(manifest, encoding="utf-8")


def archive(source, target):
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=4) as z:
        for path in sorted(source.rglob("*")):
            if path.is_file() and not {"workspace","__pycache__"}.intersection(path.relative_to(source).parts):
                method = zipfile.ZIP_STORED if path.suffix in (".gguf", ".zip") else zipfile.ZIP_DEFLATED
                z.write(path, Path("LowSpecLLM") / path.relative_to(source), compress_type=method)


def setup(source, target, compiler):
    """Only include a freshly built tree. The uninstaller removes individual shipped files."""
    with tempfile.TemporaryDirectory() as temp:
        script = Path(temp) / "remove.nsh"
        files = [p.relative_to(source) for p in source.rglob("*") if p.is_file()]
        if any(set(p.parts) & {"models", "workspace", "__pycache__"} for p in files):
            raise ValueError("Setup requires a fresh build without user files or models")
        dirs = {parent for p in files for parent in p.parents if parent != Path(".")}
        lines = [f'Delete "$INSTDIR\\{p}"' for p in sorted(files)]
        lines.extend(f'RMDir "$INSTDIR\\{p}"' for p in sorted(dirs, reverse=True))
        script.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
        subprocess.run([compiler, "/V2", f"/DVERSION={__version__}", f"/DPAYLOAD={source.resolve()}",
                        f"/DOUTPUT={target.resolve()}", f"/DREMOVE_LIST={script}",
                        str(ROOT / "desktop/setup.nsi")], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dest", required=True, type=Path)
    parser.add_argument("--cache", default=ROOT / "workspace/downloads", type=Path)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--zip", type=Path)
    parser.add_argument("--setup", type=Path, help="Build an installer with the CPU runtime")
    parser.add_argument("--makensis", default="makensis.exe")
    args = parser.parse_args()
    if args.offline and args.setup:
        parser.error("Use a separate output tree for the offline ZIP.")
    build(args.dest, args.cache, args.offline, bool(args.setup))
    if args.setup:
        setup(args.dest, args.setup, args.makensis)
    if args.zip:
        archive(args.dest, args.zip)
