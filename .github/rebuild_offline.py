"""Reproduce an already-tested offline ZIP on a release runner with a faster uplink.

The recipe contains ZIP header metadata only. File content must come from the
verified Lite release and the original pinned upstream assets. Abort unless
both input and output hashes match the maintainer's local release.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lowspecllm.starter import ENGINES, MODEL, digest, download, unpack_engine

LITE = Path("LowSpecLLM-Lite-x64.zip")
OFFLINE = Path("LowSpecLLM-Offline-x64.zip")


def describe():
    with zipfile.ZipFile(OFFLINE) as z:
        meta = [[m.filename, list(m.date_time), m.external_attr, m.compress_type] for m in z.infolist()]
    return {"lite": digest(LITE), "offline": digest(OFFLINE), "members": meta}


def assemble(recipe, cache):
    if digest(LITE) != recipe["lite"]:
        raise ValueError("Lite release digest mismatch")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        app = root / "LowSpecLLM"
        with zipfile.ZipFile(LITE) as source:
            source.extractall(root)
        for asset in (ENGINES["cpu"], ENGINES["vulkan"]):
            unpack_engine(download(asset, cache), app / "runtime")
        model = download(MODEL, cache)
        files = {f.relative_to(root).as_posix(): f for f in app.rglob("*") if f.is_file()}
        files["LowSpecLLM/models/starter/" + model.name] = model
        manifest = "LowSpecLLM/SHA256SUMS.txt"
        order = [name for name, *_ in recipe["members"]]
        if len(order) != len(files) or set(order) != set(files):
            raise ValueError("Unexpected payload file list")
        lines = [digest(files[n]) + "  " + n.removeprefix("LowSpecLLM/") for n in order if n != manifest]
        files[manifest].write_bytes(("\r\n".join(lines)+"\r\n").encode())
        with zipfile.ZipFile(OFFLINE, "x") as z:
            for name, date, attr, method in recipe["members"]:
                info = zipfile.ZipInfo(name, tuple(date))
                info.create_system = 0
                info.external_attr = attr
                z.writestr(info, files[name].read_bytes(), compress_type=method, compresslevel=4)
    if digest(OFFLINE) != recipe["offline"]:
        raise ValueError("Rebuilt archive does not match the original. Do not publish.")
    print("Matched original offline ZIP", recipe["offline"])


if __name__ == "__main__":
    if "--describe" in sys.argv:
        print(json.dumps(describe(), separators=(",", ":")))
    else:
        assemble(json.loads(os.environ["ZIP_RECIPE"]), Path(os.environ.get("ASSET_CACHE", "cache")))
