"""Pinned Windows x64 installer. Callers supply only a profile and a model ID."""
from __future__ import annotations

import hashlib
import http.client
import os
from pathlib import Path
import platform
import re
import shutil
import tempfile
import threading
import time
import urllib.error
import urllib.request
import zipfile

from .catalog import Asset, MODELS

MODEL = MODELS["qwen05"]  # Compatibility with the offline packager and legacy API.
_GH = "https://github.com/ggml-org/llama.cpp/releases/download/b13689/"
ENGINES = {}
for _name, _size, _digest in (
    ("cpu", 27771354, "31a6fbf02585597785f319d1b2a2a28e23af658fb9e9bd67637d7ce36463ed03"),
    ("vulkan", 31168276, "3511cbf8e60bcaa85bc11d5ad52ac5f1524992f76ff96f260975c1d8215c00f5"),
):
    _file = f"llama-b13689-bin-win-{_name}-x64.zip"
    ENGINES[_name] = Asset(_file, _size, _digest, _GH + _file)

# Unpacked size and digest of the sorted (name + NUL + binary SHA-256) records
# from the pinned releases. Portable installs need no ZIP or network to verify.
_TREES = {
    "cpu": (72817437, "2004961ce82706932b5b3ceab4063ccedffc4eaaf6f8706d127c0f7ab37facf9"),
    "vulkan": (81343261, "440c2263f6324879400651a87ac4005f3f4217271a18116433bc3d47e16f2ddf"),
}
_RESERVE = 256 << 20


class Cancelled(Exception):
    pass


def _check(cancel):
    if cancel is not None and cancel.is_set():
        raise Cancelled()


def digest(path, cancel=None):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            _check(cancel)
            h.update(chunk)
    return h.hexdigest()


def _remaining(path, size):
    if path.is_file() and path.stat().st_size == size:
        return 0
    part = path.with_name(path.name + ".part")
    saved = part.stat().st_size if part.is_file() else 0
    return size - saved if saved <= size else size


def _validate(profile, model_id):
    if not isinstance(profile, str) or profile not in ENGINES:
        raise ValueError("请选择 CPU 或 Vulkan 运行方式。")
    if not isinstance(model_id, str) or model_id not in MODELS:
        raise ValueError("请选择列表中的模型。")


def _volume(folder):
    """Find the actual target volume, including folders not created yet and junctions."""
    while True:
        try:
            device = folder.stat().st_dev
        except FileNotFoundError:
            if folder.parent == folder:
                raise
            folder = folder.parent
            continue
        if not folder.is_dir():
            raise NotADirectoryError(str(folder))
        return device or folder.resolve().anchor.casefold(), folder


def _require_space(folder, need, label="安装盘"):
    if not need:
        return
    free = shutil.disk_usage(folder).free
    if free < need:
        drive = folder.drive
        raise ValueError(f"{label}{' ' + drive if drive else ''} 空间不足，还需腾出 "
                         f"{(need - free + 1048575) // 1048576} MiB。")


def _space(root, model_dir, engine_bytes, model_bytes):
    """Reserve free space once per volume, not once per file."""
    try:
        label = "安装盘"
        root_vol, app = _volume(root)
        label = "模型盘"
        model_vol, models = _volume(model_dir)
    except OSError:
        return engine_bytes + model_bytes + _RESERVE, f"无法读取{label}目录，请检查路径、权限和磁盘连接。"

    if root_vol == model_vol:
        budgets = [(app, engine_bytes + model_bytes, "安装盘")]
    else:
        budgets = [(app, engine_bytes, "安装盘"), (models, model_bytes, "模型盘")]
    required = 0
    errors = []
    for folder, size, label in budgets:
        if not size:
            continue
        required += size + _RESERVE
        try:
            _require_space(folder, size + _RESERVE, label)
        except ValueError as exc:
            errors.append(str(exc))
        except OSError:
            errors.append(f"无法读取{label}空间，请检查目录权限。")
    return required, "".join(errors)


def install_info(root, profile="cpu", model_id="qwen05", model_dir=None):
    """Fast estimate for the UI. Installation rechecks all existing bytes."""
    _validate(profile, model_id)
    root = Path(root)
    model, engine = MODELS[model_id], ENGINES[profile]
    folder = root / "models" / "starter" if model_dir is None else Path(model_dir)
    path = folder / model.name
    exe = root / "runtime" / Path(engine.name).stem / "llama-server.exe"
    archive = root / "workspace" / "downloads" / engine.name
    unpacked = exe.is_file()
    model_present = path.is_file() and path.stat().st_size == model.size
    model_bytes = _remaining(path, model.size)
    archive_bytes = 0 if unpacked else _remaining(archive, engine.size)
    engine_bytes = archive_bytes + (0 if unpacked else _TREES[profile][0])
    required, error = _space(root, folder, engine_bytes, model_bytes)
    return dict(download_bytes=model_bytes + archive_bytes, required_bytes=required,
                installed=unpacked and model_present, model_present=model_present, space_error=error,
                gguf_path=str(path), engine_binary_path=str(exe))


class SecureRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not newurl.startswith("https://"):
            raise ValueError("只允许 HTTPS 下载。")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class _Retryable(Exception):
    """Transport failures only. Never retry local disk write failures."""


def _transfer(asset, url, part, offset, opener, notify, cancel):
    if not url.startswith("https://"):
        raise ValueError("只允许 HTTPS 下载。")
    req = urllib.request.Request(url, headers={"Accept-Encoding": "identity"})
    if offset:
        req.add_header("Range", f"bytes={offset}-")
    try:
        response = opener(req, timeout=12)
    except urllib.error.HTTPError as exc:
        exc.close()
        raise _Retryable(f"HTTP {exc.code}") from exc
    except (OSError, http.client.HTTPException) as exc:
        raise _Retryable("连接失败或超时") from exc
    with response:
        _check(cancel)
        if response.status == 206:
            if response.headers.get("Content-Range") != f"bytes {offset}-{asset.size-1}/{asset.size}":
                raise _Retryable("服务器续传区间不匹配")
        elif response.status == 200:
            offset = 0  # Range ignored. Restart instead of appending a duplicate.
        else:
            raise _Retryable(f"HTTP {response.status}")
        length = response.headers.get("Content-Length")
        if length is not None and length != str(asset.size - offset):
            raise _Retryable("服务器返回的文件大小不符")
        if response.headers.get("Content-Type", "").lower().startswith("text/html"):
            raise _Retryable("下载地址返回了网页")
        with part.open("ab" if offset else "wb") as f:
            read = getattr(response, "read1", response.read)
            while True:
                _check(cancel)
                try:
                    chunk = read(256 << 10)
                except (OSError, http.client.HTTPException) as exc:
                    raise _Retryable("下载中断") from exc
                if not chunk:
                    break
                offset += len(chunk)
                if offset > asset.size:
                    raise _Retryable("下载长度异常")
                f.write(chunk)
                notify(asset.name, offset, asset.size)
        if offset != asset.size:
            raise _Retryable("下载尚未完成")


def download(asset, folder, notify=lambda *a: None, opener=None, *, cancel=None,
             stage=lambda *a: None, attempts=3):
    """Download or resume an immutable file. The .part file survives cancellation."""
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / asset.name
    part = target.with_name(asset.name + ".part")
    _check(cancel)
    if target.exists():
        stage("verify", asset.name)
        if target.stat().st_size != asset.size or digest(target, cancel) != asset.sha:
            raise ValueError(f"现有 {asset.name} 校验失败，未覆盖。请移动该文件后重试。")
        return target
    if part.is_symlink():
        raise ValueError("请先移走下载目录中的 .part 快捷链接。")
    if part.is_file() and part.stat().st_size > asset.size:
        part.unlink()
    opener = opener or urllib.request.build_opener(SecureRedirect()).open
    cancel = cancel or threading.Event()
    sources = (asset.url, *asset.mirrors)
    for attempt in range(attempts):
        _check(cancel)
        offset = part.stat().st_size if part.is_file() else 0
        url = sources[attempt % len(sources)]
        try:
            if offset < asset.size:
                _require_space(folder, asset.size - offset + _RESERVE,
                               "模型盘" if asset.name.endswith(".gguf") else "安装盘")
                stage("download", url.split("/")[2])
                _transfer(asset, url, part, offset, opener, notify, cancel)
            break
        except _Retryable as exc:
            if attempt + 1 == attempts:
                raise ValueError(f"{asset.name} 下载失败（{exc}）。请检查网络后重试，可断点续传。") from exc
            stage("retry", str(exc))
            cancel.wait(0.5 * (attempt + 1))
    _check(cancel)
    stage("verify", asset.name)
    if digest(part, cancel) != asset.sha:
        part.unlink()
        raise ValueError(f"{asset.name} SHA-256 校验失败，已移除损坏的临时文件。请重试。")
    _check(cancel)
    part.replace(target)
    return target


def unpack_engine(archive, folder, cancel=None):
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / archive.stem
    with zipfile.ZipFile(archive) as z, tempfile.TemporaryDirectory(dir=folder) as scratch:
        members = z.infolist()
        if len(members) > 256 or sum(m.file_size for m in members) > 256 << 20:
            raise ValueError("推理引擎归档超出限制。")
        stage = Path(scratch) / "engine"
        stage.mkdir()
        for m in members:
            _check(cancel)
            if not re.fullmatch(r"[a-zA-Z0-9_-][a-zA-Z0-9_.-]*", m.filename):
                raise ValueError("无效的归档文件名。")
            with z.open(m) as source, (stage / m.filename).open("xb") as dest:
                shutil.copyfileobj(source, dest)
        if not (stage / "llama-server.exe").is_file():
            raise ValueError("缺少 llama-server.exe。")
        _check(cancel)
        if target.exists():
            if ({f.name for f in stage.iterdir()} != {f.name for f in target.iterdir()}
                    or any(digest(f, cancel) != digest(target / f.name, cancel) for f in stage.iterdir())):
                raise ValueError("引擎目录校验失败，请先移走旧目录。")
        else:
            stage.rename(target)
    return target / "llama-server.exe"


def _verify_engine(folder, profile, cancel):
    manifest = hashlib.sha256()
    for path in sorted(folder.iterdir(), key=lambda p: p.name):
        if path.is_symlink() or not path.is_file():
            raise ValueError("引擎目录有额外内容，请先移走旧目录。")
        manifest.update((path.name + "\0").encode() + bytes.fromhex(digest(path, cancel)))
    if manifest.hexdigest() != _TREES[profile][1]:
        raise ValueError(f"引擎校验失败，请先移走 runtime 下的 {folder.name} 目录再试。")


class Installer:
    def __init__(self, root, model_dir=None):
        self.root = Path(root)
        self.model_dir = Path(model_dir) if model_dir is not None else None
        self.lock = threading.Lock()
        self._cancel = threading.Event()
        self.status = {"phase": "idle"}

    def begin(self, profile="cpu", model_id="qwen05"):
        _validate(profile, model_id)
        if os.name != "nt" or platform.machine().lower() not in ("amd64", "x86_64"):
            raise ValueError("自动部署需要 Windows x64。")
        with self.lock:
            if self.status["phase"] == "running":
                return self.status
            self._cancel = threading.Event()
            self.status = dict(phase="running", profile=profile, model_id=model_id, file="检查本机文件",
                               percent=0, downloaded=0, total=MODELS[model_id].size + ENGINES[profile].size,
                               speed_bps=0)
            threading.Thread(target=self._install, args=(profile, model_id), daemon=True).start()
            return self.status

    def cancel(self):
        with self.lock:
            if self.status["phase"] == "running":
                self._cancel.set()
                self.status = dict(self.status, file="正在暂停，保留下载进度…", speed_bps=0)
            return self.status

    def _install(self, profile, model_id):
        cancel = self._cancel
        engine, model = ENGINES[profile], MODELS[model_id]
        total = engine.size + model.size
        last_time = time.monotonic()
        last_size = 0
        source = ""

        def report(label, current, speed=0):
            with self.lock:
                _check(cancel)
                self.status = dict(self.status, file=label, downloaded=current,
                                   percent=round(100 * current / total, 1), speed_bps=speed)

        def fetch(asset, folder, base):
            nonlocal last_time, last_size
            before = base + asset.size - _remaining(folder / asset.name, asset.size)
            last_time, last_size = time.monotonic(), before

            def progress(name, current, size):
                nonlocal last_time, last_size
                now, done = time.monotonic(), base + current
                if now - last_time >= 0.25 or current == size:
                    speed = int(max(0, done - last_size) / max(0.01, now - last_time))
                    last_time, last_size = now, done
                    report(f"正在下载 {name} · {source}", done, speed)

            def stage(phase, detail):
                nonlocal source
                if phase == "download":
                    source = detail
                    report(f"正在连接 {source}", max(before, self.status["downloaded"]))
                elif phase == "retry":
                    report(f"{detail}，正在重试…", self.status["downloaded"])
                elif phase == "verify":
                    report(f"正在校验 {detail}", base + asset.size)

            return download(asset, folder, progress, cancel=cancel, stage=stage)

        try:
            info = install_info(self.root, profile, model_id, self.model_dir)
            if info["space_error"]:
                raise ValueError(info["space_error"])
            exe, path = Path(info["engine_binary_path"]), Path(info["gguf_path"])
            if not exe.is_file():
                archive = fetch(engine, self.root / "workspace" / "downloads", 0)
                report("正在解压推理引擎", engine.size)
                unpack_engine(archive, self.root / "runtime", cancel)
            report("正在检查运行环境", engine.size)
            _verify_engine(exe.parent, profile, cancel)
            fetch(model, path.parent, engine.size)
            result = dict(phase="ready", file="下载和校验完成", gguf_path=str(path),
                          engine_binary_path=str(exe), downloaded=total, percent=100)
        except Cancelled:
            result = dict(phase="cancelled")
        except Exception as exc:
            if isinstance(exc, PermissionError):
                error = "目录不可写，请检查程序和模型目录的写入权限后重试。"
            else:
                error = str(exc).split("?")[0][:230]
            result = dict(phase="failed", error=error)
        with self.lock:
            if cancel.is_set():
                result = dict(phase="cancelled", file="已暂停，重新选择同一方案即可续传。")
            self.status = dict(self.status, **result, speed_bps=0)
