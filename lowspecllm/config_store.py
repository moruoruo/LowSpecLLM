"""Atomic persistent configuration & recent model store for LowSpecLLM GUI."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import threading
from typing import Any

DEFAULT_SETTINGS: dict[str, Any] = {
    "language": "zh",
    "engine_preference": "auto",
    "context_limit": 0,
    "model_dir": "",
    "last_model_id": "",
    "upstream_url": "http://127.0.0.1:8180",
    "backend_port": 8180,
    "selected_preset": "qwen4-35b-a3b-iq4xs",
    "gguf_path": "",
    "models_scan_dir": "",
    "engine": "llama.cpp",
    "idle_seconds": 600,
    "engine_binary_path": "",
    "context_tokens": 262144,
    "kv_quant": "auto",
    "offload_vision_to_cpu": True,
    "speculative_mtp": True,
    "recent_ggufs": [],
    "quant_armor": {
        "enabled": True,
        "slim_tool_threshold": 8,
        "max_tool_output_chars": 12000,
        "max_identical_tool_loops": 3,
        "strip_think_tags_before_tool_rescue": True,
    },
}


class ConfigStore:
    """Thread-safe atomic JSON configuration persistence."""

    def __init__(self, config_path: Path) -> None:
        self._path = config_path
        self._lock = threading.Lock()
        self._data: dict[str, Any] = copy.deepcopy(DEFAULT_SETTINGS)
        self._load()

    def _load(self) -> None:
        if not self._path.is_file():
            return
        try:
            loaded = json.loads(self._path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                self._merge_inplace(self._data, loaded)
        except Exception:
            pass

    @staticmethod
    def _merge_inplace(target: dict[str, Any], patch: dict[str, Any]) -> None:
        for k, v in patch.items():
            if isinstance(v, dict) and isinstance(target.get(k), dict):
                ConfigStore._merge_inplace(target[k], v)
            else:
                target[k] = v

    def get_all(self) -> dict[str, Any]:
        with self._lock:
            return copy.deepcopy(self._data)

    def update(self, patch: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            previous = self._data
            self._data = copy.deepcopy(previous)
            self._merge_inplace(self._data, copy.deepcopy(patch))
            gguf = str(self._data.get("gguf_path") or "").strip()
            if gguf:
                recents = [p for p in self._data.get("recent_ggufs", []) if p != gguf]
                recents.insert(0, gguf)
                self._data["recent_ggufs"] = recents[:10]
            try:
                self._save_unlocked()
            except Exception:
                self._data = previous
                raise
            return copy.deepcopy(self._data)

    def _save_unlocked(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self._path.with_suffix(".tmp")
        tmp_path.write_text(
            json.dumps(self._data, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        tmp_path.replace(self._path)
