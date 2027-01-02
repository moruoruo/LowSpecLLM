"""Pinned native engine installer. Callers supply only a profile and a model ID."""
from __future__ import annotations

import hashlib
import http.client
import os
from pathlib import Path
import re
import shutil
import stat
import tarfile
import tempfile
import threading
import time
import urllib.error
import urllib.request
import zipfile

from .catalog import Asset, MODELS
from .engine_assets import ENGINES, TREES as _TREES, engine_layout, native_engine

MODEL = MODELS["qwen05"]  # Compatibility with the offline packager and legacy API.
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
        raise ValueError("请选择当前系统支持的运行方式。")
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
    directory, binary = engine_layout(engine.name)
    exe = root / "runtime" / directory / binary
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


_ARCHIVE_LIMIT = 256 << 20


def _safe_name(name):
    if (not re.fullmatch(r"[a-zA-Z0-9_-][a-zA-Z0-9_.-]{0,179}", name)
            or name.endswith(".")
            or name.split(".")[0].upper() in {"CON", "PRN", "AUX", "NUL",
                                             *(f"COM{i}" for i in range(1, 10)),
                                             *(f"LPT{i}" for i in range(1, 10))}):
        raise ValueError("无效的归档文件名。")


def _unpack_zip(archive, stage, cancel):
    with zipfile.ZipFile(archive) as z:
        members = z.infolist()
        if len(members) > 256 or sum(m.file_size for m in members) > _ARCHIVE_LIMIT:
            raise ValueError("推理引擎归档超出限制。")
        seen = set()
        for m in members:
            _check(cancel)
            _safe_name(m.filename)
            if (m.filename.casefold() in seen or m.orig_filename != m.filename
                    or stat.S_IFMT(m.external_attr >> 16) not in (0, stat.S_IFREG)):
                raise ValueError("引擎归档含重复文件或特殊条目。")
            seen.add(m.filename.casefold())
            with z.open(m) as source, (stage / m.filename).open("xb") as dest:
                shutil.copyfileobj(source, dest)


def _unpack_mac(archive, stage, cancel):
    # Official bundles have one directory. Mach-O binaries use @loader_path, so
    # retain all adjacent libraries and aliases, without installing symlinks.
    top = archive.name.split("-bin-")[0]
    if not re.fullmatch(r"llama-b[0-9]+", top):
        raise ValueError("无效的 macOS 引擎包名。")
    aliases, sizes, seen = {}, {}, set()
    total = 0
    with tarfile.open(archive, "r|gz") as tar:
        for index, m in enumerate(tar):
            _check(cancel)
            total += m.size
            if index >= 256 or total > _ARCHIVE_LIMIT or m.size < 0:
                raise ValueError("推理引擎归档超出限制。")
            if m.isdir() and m.name == top:
                continue
            parent, _, name = m.name.partition("/")
            _safe_name(name)
            if parent != top or name.casefold() in seen:
                raise ValueError("引擎归档目录无效或文件名重复。")
            seen.add(name.casefold())
            if m.issym():
                _safe_name(m.linkname)
                if not name.endswith(".dylib") or not m.linkname.endswith(".dylib"):
                    raise ValueError("仅支持同一目录的动态库别名。")
                aliases[name] = m.linkname
            elif m.type in (tarfile.REGTYPE, tarfile.AREGTYPE) and not m.issparse():
                file = stage / name
                with tar.extractfile(m) as source, file.open("xb") as dest:
                    shutil.copyfileobj(source, dest)
                file.chmod(0o755 if name == "llama-server" or m.mode & 0o111 else 0o644)
                sizes[name] = m.size
            else:
                raise ValueError("不允许特殊文件或嵌套目录。")
    for name, target in aliases.items():
        _check(cancel)
        chain = set()
        while target in aliases:
            if target in chain:
                raise ValueError("动态库别名形成循环。")
            chain.add(target)
            target = aliases[target]
        if target not in sizes:
            raise ValueError("动态库别名缺少目标文件。")
        total += sizes[target]
        if total > _ARCHIVE_LIMIT:
            raise ValueError("推理引擎归档超出限制。")
        try:
            os.link(stage / target, stage / name)
        except OSError:  # E.g. external exFAT volumes.
            shutil.copy2(stage / target, stage / name)


def _manifest(folder, cancel):
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError("引擎目录无效。")
    manifest = hashlib.sha256()
    for path in sorted(folder.iterdir(), key=lambda p: p.name):
        if path.is_symlink() or not path.is_file():
            raise ValueError("引擎目录有额外内容，请先移走旧目录。")
        manifest.update((path.name + "\0").encode() + bytes.fromhex(digest(path, cancel)))
    return manifest.hexdigest()


def unpack_engine(archive, folder, cancel=None):
    folder.mkdir(parents=True, exist_ok=True)
    directory, binary = engine_layout(archive.name)
    target = folder / directory
    with tempfile.TemporaryDirectory(dir=folder) as scratch:
        stage = Path(scratch) / "engine"
        stage.mkdir()
        if archive.name.endswith(".tar.gz"):
            _unpack_mac(archive, stage, cancel)
        else:
            _unpack_zip(archive, stage, cancel)
        if not (stage / binary).is_file():
            raise ValueError(f"缺少 {binary}。")
        _check(cancel)
        if target.exists():
            if _manifest(stage, cancel) != _manifest(target, cancel):
                raise ValueError("引擎目录校验失败，请先移走旧目录。")
        else:
            stage.rename(target)
    return target / binary


def _verify_engine(folder, profile, cancel):
    if _manifest(folder, cancel) != _TREES[profile][1]:
        raise ValueError(f"引擎校验失败，请先移走 runtime 下的 {folder.name} 目录再试。")
    if profile.startswith("mac-") and os.name == "posix":
        server = folder / "llama-server"
        if not os.access(server, os.X_OK):
            raise ValueError("引擎没有执行权限，请将程序安装到允许执行的位置并保留文件权限。")


class Installer:
    def __init__(self, root, model_dir=None):
        self.root = Path(root)
        self.model_dir = Path(model_dir) if model_dir is not None else None
        self.lock = threading.Lock()
        self._cancel = threading.Event()
        self.status = {"phase": "idle"}

    def begin(self, profile="cpu", model_id="qwen05"):
        _validate(profile, model_id)
        native = native_engine()
        if profile != native and not (native == "cpu" and profile == "vulkan"):
            raise ValueError("所选引擎与本机系统或处理器不匹配，请重新检测。")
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
            if profile in ("win-arm64", "mac-x64", "mac-arm64") and not path.exists():
                # Test the verified binary before spending bandwidth on a multi-GB model.
                from .runtime import engine_help
                _check(cancel)
                engine_help(exe)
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
