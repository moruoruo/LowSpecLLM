"""Quant-Armor v0.2: Hardened productivity compensation middleware for low-bit
quantized local models (IQ4_XS / IQ3_M / Q4_K_M) under tight VRAM & KV budgets.

New in v0.2:
- <think>...</think> Reasoning Block Immunity: Never misinterprets <tool_call>
  examples discussed inside <think>...</think> blocks, both in batch & 1-byte SSE streams.
- StreamingToolCallAssembler: Buffers incremental streamed delta.tool_calls chunks,
  unwraps lowspec_invoke_tool meta-calls, and heals/coerces JSON arguments cleanly.
- Configurable GUI Policy Controls & Spill Cache Inspector/Cleaner.
- Built-in Safe Demo Productivity Tools for the Graphical Chat & ReAct Playground.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import math
from pathlib import Path
import re
import threading
import tempfile
import time
from .retrieval import search
import uuid
from typing import Any

_THINK_BLOCK_RE = re.compile(r"<think>.*?(?:</think>|$)", flags=re.DOTALL | re.IGNORECASE)
_TOOL_CALL_BLOCK_RE = re.compile(
    r"<tool_call>\s*(\{.*?\})\s*(?:</tool_call>|$)",
    flags=re.DOTALL | re.IGNORECASE,
)
_STRAY_TOOL_TAGS_RE = re.compile(r"</?tool_call>", flags=re.IGNORECASE)

META_CALL_TOOL_NAME = "lowspec_invoke_tool"


class QuantArmorStats:
    """Thread-safe live telemetry for Quant-Armor interventions."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.counters: dict[str, int] = {
            "requests_proxied": 0,
            "slimmed_tool_requests": 0,
            "estimated_schema_tokens_saved": 0,
            "rescued_inline_tool_calls": 0,
            "unwrapped_stream_meta_calls": 0,
            "healed_json_arguments": 0,
            "spilled_oversized_tool_outputs": 0,
            "sanitized_history_messages": 0,
            "broken_oscillation_loops": 0,
        }

    def inc(self, key: str, amount: int = 1) -> None:
        with self._lock:
            self.counters[key] = self.counters.get(key, 0) + amount

    def reset(self) -> None:
        with self._lock:
            for k in self.counters:
                self.counters[k] = 0

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return dict(self.counters)


def _extract_balanced_json_dicts(raw: str) -> list[tuple[int, int, str]]:
    """Find balanced {...} JSON object spans inside raw text so nested dicts parse cleanly."""
    spans: list[tuple[int, int, str]] = []
    depth = 0
    start = -1
    in_str = False
    quote_ch = ""
    esc = False
    for idx, ch in enumerate(raw):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == quote_ch:
                in_str = False
            continue
        if ch in ('"', "'"):
            in_str = True
            quote_ch = ch
        elif ch == "{":
            if depth == 0:
                start = idx
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start != -1:
                    spans.append((start, idx + 1, raw[start : idx + 1]))
                    start = -1
    return spans


def heal_fuzzy_json_arguments(
    raw_args: str | dict[str, Any],
    param_schema: dict[str, Any] | None = None,
) -> tuple[str, bool]:
    """Repair common quantized-model JSON errors and coerce types against JSON Schema."""
    healed = False
    if isinstance(raw_args, dict):
        parsed = copy.deepcopy(raw_args)
    else:
        if not isinstance(raw_args, str):
            return json.dumps(raw_args), False
        txt = (raw_args or "").strip()
        if not txt:
            return "{}", False
        if txt.startswith("```"):
            txt = re.sub(r"^```(?:json)?\s*", "", txt)
            txt = re.sub(r"\s*```$", "", txt)
            healed = True
        try:
            parsed = json.loads(txt)
        except json.JSONDecodeError:
            # Only rewrite tokens outside double quoted strings.
            pattern = r'"(?:\\.|[^"\\])*"|,\s*(?=[}\]])|\b(?:True|False|None)\b'
            def fix(m):
                token = m.group()
                if token.startswith('"'):
                    return token
                return {"True": "true", "False": "false", "None": "null"}.get(token, "")
            cleaned_py = re.sub(pattern, fix, txt)
            try:
                parsed = json.loads(cleaned_py)
                healed = True
            except json.JSONDecodeError:
                try:
                    lit = ast.literal_eval(txt)
                    if isinstance(lit, dict):
                        parsed = lit
                        healed = True
                    else:
                        return txt, False
                except Exception:
                    return txt, False

    if not isinstance(parsed, dict):
        return json.dumps(parsed, ensure_ascii=False), healed

    props = (param_schema or {}).get("properties") if isinstance(param_schema, dict) else None
    if isinstance(props, dict):
        for k, val in list(parsed.items()):
            expected = (props.get(k) or {}).get("type")
            if expected == "integer" and isinstance(val, str) and re.fullmatch(r"-?\d+", val.strip()):
                parsed[k] = int(val.strip())
                healed = True
            elif expected == "number" and isinstance(val, str):
                try:
                    parsed[k] = float(val.strip())
                    healed = True
                except ValueError:
                    pass
            elif expected == "boolean" and isinstance(val, str) and val.strip().lower() in ("true", "false"):
                parsed[k] = val.strip().lower() == "true"
                healed = True

    return json.dumps(parsed, ensure_ascii=False), healed


def extract_and_strip_inline_tool_calls(
    text: str,
    tool_schemas: dict[str, dict[str, Any]] | None = None,
    stats: QuantArmorStats | None = None,
    protect_think_blocks: bool = True,
) -> tuple[str, list[dict[str, Any]]]:
    """Extract raw <tool_call>{...}</tool_call> outside <think>...</think> blocks."""
    if not text or "<tool_call" not in text.lower():
        return text, []

    think_Stash: list[str] = []
    working = text
    if protect_think_blocks and "<think>" in working.lower():
        def _stash_think(m: re.Match[str]) -> str:
            token = f"__LOWSPEC_THINK_BLOCK_{len(think_Stash)}__"
            think_Stash.append(m.group(0))
            return token

        working = _THINK_BLOCK_RE.sub(_stash_think, working)

    if "<tool_call" not in working.lower():
        # Any <tool_call> mention was purely inside <think>...</think>! Restore intact.
        for idx, blk in enumerate(think_Stash):
            working = working.replace(f"__LOWSPEC_THINK_BLOCK_{idx}__", blk)
        return working, []

    rescued: list[dict[str, Any]] = []
    schemas = tool_schemas or {}

    # Parse every <tool_call> ... (</tool_call> or EOF) region using balanced brace matching
    pattern = re.compile(r"<tool_call>(.*?)(?:</tool_call>|$)", flags=re.DOTALL | re.IGNORECASE)

    def _repl(match: re.Match[str]) -> str:
        inner = match.group(1).strip()
        spans = _extract_balanced_json_dicts(inner)
        payload_candidate = spans[0][2] if spans else inner
        healed_str, _ = heal_fuzzy_json_arguments(payload_candidate)
        try:
            obj = json.loads(healed_str)
        except json.JSONDecodeError:
            return match.group(0)
        if not isinstance(obj, dict) or not obj.get("name"):
            return match.group(0)

        tname = str(obj["name"])
        raw_arguments = obj.get("arguments", obj.get("parameters", {}))
        arg_str, was_healed = heal_fuzzy_json_arguments(raw_arguments, schemas.get(tname))
        if was_healed and stats:
            stats.inc("healed_json_arguments")

        rescued.append(
            {
                "id": f"call_{uuid.uuid4().hex[:12]}",
                "type": "function",
                "function": {
                    "name": tname,
                    "arguments": arg_str,
                },
            }
        )
        return ""

    cleaned = pattern.sub(_repl, working)
    cleaned = _STRAY_TOOL_TAGS_RE.sub("", cleaned).strip()

    for idx, blk in enumerate(think_Stash):
        cleaned = cleaned.replace(f"__LOWSPEC_THINK_BLOCK_{idx}__", blk)

    if rescued and stats:
        stats.inc("rescued_inline_tool_calls", len(rescued))
    return cleaned, rescued


class ToolTagStreamFilter:
    """Streaming state machine that:
    1. Passes <think>...</think> reasoning content straight through untouched (even if
       the model discusses <tool_call> syntax inside its chain of thought!).
    2. Intercepts real <tool_call>...</tool_call> tags outside <think>, holding them out
       of visible SSE delta.content and capturing them for structured rescue at turn end.
    """

    def __init__(self, protect_think_blocks: bool = True) -> None:
        self._protect_think = protect_think_blocks
        self._buf = ""
        self._mode = "normal"  # "normal" | "in_think" | "in_tool"
        self.captured_tag_blocks: list[str] = []
        self._current_capture = ""

    @staticmethod
    def _partial_suffix_hold(text_lower: str, targets: tuple[str, ...]) -> int:
        best = 0
        for tgt in targets:
            max_check = min(len(tgt) - 1, len(text_lower))
            for plen in range(max_check, 0, -1):
                if tgt.startswith(text_lower[-plen:]):
                    if plen > best:
                        best = plen
                    break
        return best

    def feed(self, chunk: str) -> str:
        if not chunk:
            return ""
        self._buf += chunk
        out: list[str] = []

        while self._buf:
            low = self._buf.lower()
            if self._mode == "normal":
                idx_tool = low.find("<tool_call>")
                idx_think = low.find("<think>") if self._protect_think else -1

                if idx_think != -1 and (idx_tool == -1 or idx_think < idx_tool):
                    emit_end = idx_think + len("<think>")
                    out.append(self._buf[:emit_end])
                    self._buf = self._buf[emit_end:]
                    self._mode = "in_think"
                elif idx_tool != -1:
                    out.append(self._buf[:idx_tool])
                    self._buf = self._buf[idx_tool + len("<tool_call>") :]
                    self._mode = "in_tool"
                    self._current_capture = "<tool_call>"
                else:
                    targets = ("<tool_call>", "<think>") if self._protect_think else ("<tool_call>",)
                    hold = self._partial_suffix_hold(low, targets)
                    emit_len = len(self._buf) - hold
                    if emit_len > 0:
                        out.append(self._buf[:emit_len])
                        self._buf = self._buf[emit_len:]
                    break

            elif self._mode == "in_think":
                end_think = low.find("</think>")
                if end_think != -1:
                    emit_end = end_think + len("</think>")
                    out.append(self._buf[:emit_end])
                    self._buf = self._buf[emit_end:]
                    self._mode = "normal"
                else:
                    hold = self._partial_suffix_hold(low, ("</think>",))
                    emit_len = len(self._buf) - hold
                    if emit_len > 0:
                        out.append(self._buf[:emit_len])
                        self._buf = self._buf[emit_len:]
                    break

            else:  # in_tool
                combined = self._current_capture + self._buf
                end_idx = combined.lower().find("</tool_call>", len("<tool_call>"))
                if end_idx != -1:
                    close_end = end_idx + len("</tool_call>")
                    self.captured_tag_blocks.append(combined[:close_end])
                    self._current_capture = ""
                    self._buf = combined[close_end:]
                    self._mode = "normal"
                else:
                    self._current_capture = combined
                    self._buf = ""
                    break

        return "".join(out)

    def flush(self) -> str:
        if self._mode == "in_tool" and self._current_capture:
            self.captured_tag_blocks.append(self._current_capture)
            self._current_capture = ""
            self._mode = "normal"
            self._buf = ""
            return ""
        rem = self._buf
        self._buf = ""
        if self._mode == "in_think":
            self._mode = "normal"
            return rem
        return _STRAY_TOOL_TAGS_RE.sub("", rem)


class StreamingToolCallAssembler:
    """Reassembles incremental SSE delta.tool_calls fragments so meta-tool calls
    (lowspec_invoke_tool) and fuzzy quantized JSON arguments are unwrapped & healed
    cleanly before emission.
    """

    def __init__(self) -> None:
        self._slots: dict[int, dict[str, str]] = {}

    def has_calls(self) -> bool:
        return bool(self._slots)

    def feed_delta_tool_calls(self, delta_tcs: list[dict[str, Any]]) -> None:
        for pos, dtc in enumerate(delta_tcs):
            idx = int(dtc.get("index", pos))
            slot = self._slots.setdefault(
                idx,
                {
                    "id": "",
                    "name": "",
                    "arguments": "",
                },
            )
            if dtc.get("id"):
                slot["id"] = str(dtc["id"])
            fn = dtc.get("function") or {}
            if fn.get("name"):
                slot["name"] += str(fn["name"])
            if fn.get("arguments"):
                slot["arguments"] += str(fn["arguments"])

    def finalize(
        self,
        schema_map: dict[str, dict[str, Any]],
        stats: QuantArmorStats | None = None,
    ) -> list[dict[str, Any]]:
        raw_calls: list[dict[str, Any]] = []
        for idx in sorted(self._slots.keys()):
            s = self._slots[idx]
            if not s["name"]:
                continue
            was_meta = s["name"] == META_CALL_TOOL_NAME
            raw_calls.append(
                {
                    "index": idx,
                    "id": s["id"] or f"call_{uuid.uuid4().hex[:12]}",
                    "type": "function",
                    "function": {
                        "name": s["name"],
                        "arguments": s["arguments"] or "{}",
                    },
                }
            )
            if was_meta and stats:
                stats.inc("unwrapped_stream_meta_calls")

        unwrapped = unwrap_meta_tool_calls(raw_calls, schema_map, stats=stats)
        for pos, tc in enumerate(unwrapped):
            tc["index"] = pos
        return unwrapped


def slim_tools_for_kv_cache(
    tools: list[dict[str, Any]],
    threshold: int = 8,
    stats: QuantArmorStats | None = None,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], bool]:
    """Compress >threshold tool schemas into a deterministic, KV-prefix-stable single meta-tool."""
    schema_map: dict[str, dict[str, Any]] = {}
    for t in tools:
        fn = t.get("function") or {}
        name = fn.get("name")
        if name:
            schema_map[str(name)] = fn.get("parameters") or {}

    if len(tools) <= threshold:
        return tools, schema_map, False

    raw_chars = len(json.dumps(tools, ensure_ascii=False))
    catalog_lines: list[str] = []
    for t in sorted(tools, key=lambda x: str((x.get("function") or {}).get("name") or "")):
        fn = t.get("function") or {}
        tname = str(fn.get("name") or "")
        lines = str(fn.get("description") or "").splitlines()
        desc = lines[0][:90] if lines else ""
        params = (fn.get("parameters") or {}).get("properties") or {}
        req = set((fn.get("parameters") or {}).get("required") or [])
        arg_sig = ", ".join(
            f"{pk}{'*' if pk in req else ''}:{str((pv or {}).get('type') or 'any')}"
            for pk, pv in list(params.items())[:8]
        )
        catalog_lines.append(f"- {tname}({arg_sig}): {desc}")

    meta_tool = [
        {
            "type": "function",
            "function": {
                "name": META_CALL_TOOL_NAME,
                "description": (
                    "Invoke any available tool from the compact catalog below (* denotes required parameter):\n"
                    + "\n".join(catalog_lines)
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "tool_name": {
                            "type": "string",
                            "description": "Exact tool name from the catalog.",
                        },
                        "arguments": {
                            "type": "object",
                            "description": "Key-value arguments object for the chosen tool.",
                        },
                    },
                    "required": ["tool_name", "arguments"],
                },
            },
        }
    ]
    slim_chars = len(json.dumps(meta_tool, ensure_ascii=False))
    saved_tokens = max(0, (raw_chars - slim_chars) // 4)
    if stats and saved_tokens > 0:
        stats.inc("slimmed_tool_requests")
        stats.inc("estimated_schema_tokens_saved", saved_tokens)

    return meta_tool, schema_map, True


def unwrap_meta_tool_calls(
    tool_calls: list[dict[str, Any]],
    schema_map: dict[str, dict[str, Any]],
    stats: QuantArmorStats | None = None,
) -> list[dict[str, Any]]:
    """Unwrap lowspec_invoke_tool calls back into standard client-expected tool_calls & heal JSON."""
    normalized: list[dict[str, Any]] = []
    for tc in tool_calls:
        tc_copy = copy.deepcopy(tc)
        fn = tc_copy.get("function") or {}
        name = str(fn.get("name") or "")
        raw_args = fn.get("arguments") or "{}"

        if name == META_CALL_TOOL_NAME:
            healed_wrapper, _ = heal_fuzzy_json_arguments(raw_args)
            try:
                wrapper_obj = json.loads(healed_wrapper)
                if isinstance(wrapper_obj, dict) and wrapper_obj.get("tool_name"):
                    real_name = str(wrapper_obj["tool_name"])
                    inner_args = wrapper_obj.get("arguments", {})
                    arg_json, was_healed = heal_fuzzy_json_arguments(inner_args, schema_map.get(real_name))
                    if was_healed and stats:
                        stats.inc("healed_json_arguments")
                    fn["name"] = real_name
                    fn["arguments"] = arg_json
                    if real_name in schema_map:
                        normalized.append(tc_copy)
                    continue
            except json.JSONDecodeError:
                pass

        arg_json, was_healed = heal_fuzzy_json_arguments(raw_args, schema_map.get(name))
        if was_healed and stats:
            stats.inc("healed_json_arguments")
        fn["arguments"] = arg_json
        if name in schema_map:
            normalized.append(tc_copy)

    return normalized


_SPILLS = threading.RLock()


def _spill(folder: Path, content: str) -> Path:
    data = content.encode("utf-8")
    target = folder / ("tool_spill_" + hashlib.sha256(data).hexdigest()[:24] + ".txt")
    with _SPILLS:
        if not target.exists():
            with tempfile.NamedTemporaryFile(dir=folder, delete=False) as tmp:
                tmp.write(data)
            Path(tmp.name).replace(target)
        target.touch()
        files = sorted(folder.glob("tool_spill_*.txt"), key=lambda f: f.stat().st_mtime, reverse=True)
        total = 0
        for i, file in enumerate(files):
            st = file.stat()
            total += st.st_size
            if i >= 100 or total > 64 << 20 or time.time() - st.st_mtime > 86400:
                file.unlink(missing_ok=True)
    return target


def prepare_armored_request(
    payload: dict[str, Any],
    spill_dir: Path,
    max_tool_output_chars: int = 12000,
    slim_tool_threshold: int = 8,
    max_identical_tool_loops: int = 3,
    stats: QuantArmorStats | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Sanitize history, spill oversized tool payloads, detect oscillation loops, and slim tools."""
    req = copy.deepcopy(payload)
    messages: list[dict[str, Any]] = req.get("messages") or []
    spill_dir.mkdir(parents=True, exist_ok=True)

    seen_tool_signatures: list[str] = []

    question = next((m.get("content") for m in reversed(messages) if m.get("role") == "user"
                     and isinstance(m.get("content"), str)), "")
    for msg in messages:
        role = msg.get("role")
        content = msg.get("content")
        if role == "user" or (role == "assistant" and not msg.get("tool_calls")):
            seen_tool_signatures.clear()

        if role == "assistant" and isinstance(content, str) and "<tool_call" in content.lower():
            cleaned, _ = extract_and_strip_inline_tool_calls(content, protect_think_blocks=True)
            msg["content"] = cleaned
            if stats:
                stats.inc("sanitized_history_messages")

        if role == "assistant" and isinstance(msg.get("tool_calls"), list):
            sig_parts = []
            for tc in msg["tool_calls"]:
                fn = tc.get("function") or {}
                args = fn.get("arguments")
                try:
                    args = json.dumps(json.loads(args), sort_keys=True)
                except (ValueError, TypeError):
                    pass
                sig_parts.append(f"{fn.get('name')}:{args}")
            if sig_parts:
                seen_tool_signatures.append("|".join(sig_parts))

        if role == "tool" and isinstance(content, str) and len(content) > max_tool_output_chars:
            spill_file = _spill(spill_dir, content)
            hits = search(content, question, max_tool_output_chars // 2) if question and len(content) <= 2000000 else []
            middle = "\n".join(f"[{row['start']}-{row['end']}] {row['text']}" for row in hits)
            note = f"\n[LowSpecLLM: excerpt from {spill_file.name}]\n"
            room = max(2, max_tool_output_chars - len(note) - len(middle) - 2)
            msg["content"] = (content[:room // 2] + note + middle + "\n" + content[-(room // 2):])[:max_tool_output_chars]
            if stats:
                stats.inc("spilled_oversized_tool_outputs")

    loop_broken = False
    if max_identical_tool_loops > 0 and len(seen_tool_signatures) >= max_identical_tool_loops:
        tail = seen_tool_signatures[-max_identical_tool_loops:]
        if len(set(tail)) == 1:
            loop_broken = True
            req.pop("tools", None)
            req.pop("tool_choice", None)
            sanitized_msgs: list[dict[str, Any]] = []
            for m in messages:
                if m.get("role") == "tool":
                    sanitized_msgs.append(
                        {
                            "role": "user",
                            "content": f"[Tool Observation]: {m.get('content', '')}",
                        }
                    )
                elif m.get("role") == "assistant" and m.get("tool_calls"):
                    if m.get("content"):
                        sanitized_msgs.append({"role": "assistant", "content": m["content"]})
                else:
                    sanitized_msgs.append(m)
            sanitized_msgs.append(
                {
                    "role": "user",
                    "content": (
                        "[System Notice: Repeated identical tool call loop stopped to protect context budget. "
                        "Provide your best direct summary and actionable answer using the observations collected so far without calling further tools.]"
                    ),
                }
            )
            req["messages"] = sanitized_msgs
            if stats:
                stats.inc("broken_oscillation_loops")

    schema_map: dict[str, dict[str, Any]] = {}
    if not loop_broken and isinstance(req.get("tools"), list) and req["tools"]:
        slimmed, schema_map, _ = slim_tools_for_kv_cache(
            req["tools"], threshold=slim_tool_threshold, stats=stats
        )
        choice = req.get("tool_choice")
        if choice == "none":
            schema_map = {}
        elif isinstance(choice, dict):
            forced = (choice.get("function") or {}).get("name")
            schema_map = {k: v for k, v in schema_map.items() if k == forced}
        else:
            req["tools"] = slimmed

    return req, schema_map


def armor_non_streaming_response(
    resp_obj: dict[str, Any],
    schema_map: dict[str, dict[str, Any]],
    stats: QuantArmorStats | None = None,
    protect_think_blocks: bool = True,
) -> dict[str, Any]:
    """Post-process a non-streaming OpenAI chat completion response."""
    out = copy.deepcopy(resp_obj)
    for choice in out.get("choices") or []:
        msg = choice.get("message") or {}
        existing_tcs = list(msg.get("tool_calls") or [])
        content = msg.get("content")
        if schema_map and isinstance(content, str):
            clean_txt, rescued = extract_and_strip_inline_tool_calls(
                content,
                schema_map,
                stats=stats,
                protect_think_blocks=protect_think_blocks,
            )
            msg["content"] = clean_txt if (clean_txt or not (existing_tcs or rescued)) else None
            existing_tcs.extend(rescued)

        if existing_tcs:
            msg["tool_calls"] = unwrap_meta_tool_calls(existing_tcs, schema_map, stats=stats)
            if not msg["tool_calls"]:
                msg.pop("tool_calls")
                choice["finish_reason"] = "stop"
                msg["content"] = msg.get("content") or "未执行未声明的工具调用。"
            elif choice.get("finish_reason") in (None, "stop"):
                choice["finish_reason"] = "tool_calls"
    return out


def list_spill_cache(spill_dir: Path) -> dict[str, Any]:
    with _SPILLS:
        return _list_spills(spill_dir)


def _list_spills(spill_dir):
    if not spill_dir.is_dir():
        return {"count": 0, "total_bytes": 0, "files": []}
    files = []
    total = 0
    for p in sorted(spill_dir.glob("tool_spill_*.txt"), key=lambda x: x.stat().st_mtime, reverse=True):
        sz = p.stat().st_size
        total += sz
        files.append({"name": p.name, "size_bytes": sz})
    return {"count": len(files), "total_bytes": total, "files": files[:30]}


def clear_spill_cache(spill_dir: Path) -> int:
    with _SPILLS:
        return _clear_spills(spill_dir)


def _clear_spills(spill_dir):
    if not spill_dir.is_dir():
        return 0
    removed = 0
    for p in spill_dir.glob("tool_spill_*.txt"):
        try:
            p.unlink()
            removed += 1
        except OSError:
            pass
    return removed


# Safe built-in productivity tools for the Graphical Chat & Tool Playground
PLAYGROUND_TOOLS_SPEC: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_live_hardware_telemetry",
            "description": "Query real-time Windows dGPU VRAM, System RAM, and WDDM Page-Locked Pool headroom.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "evaluate_math_formula",
            "description": "Safely evaluate a mathematical expression (supports +, -, *, /, **, sqrt, log2).",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "Math expression, e.g. '19800 / 1024'"},
                    "precision": {"type": "integer", "description": "Decimal rounding places (0-6)"},
                },
                "required": ["expression"],
            },
        },
    },
]


def execute_playground_tool(name: str, arguments_json: str) -> str:
    """Execute one of the built-in safe sandbox tools for the Graphical Playground."""
    try:
        args = json.loads(arguments_json or "{}")
    except json.JSONDecodeError:
        args = {}

    if name == "get_live_hardware_telemetry":
        from .hardware import probe_fast_telemetry

        return json.dumps(probe_fast_telemetry(), ensure_ascii=False)

    if name == "evaluate_math_formula":
        expr = str(args.get("expression") or "").strip()
        prec = max(0, min(6, int(args.get("precision") or 3)))
        # Safe AST evaluator (only numbers & basic arithmetic/math functions)
        allowed_funcs = {"sqrt": math.sqrt, "log2": math.log2, "ceil": math.ceil, "floor": math.floor, "abs": abs}
        try:
            if len(expr) > 256:
                raise ValueError("Expression too long")
            tree = ast.parse(expr, mode="eval")
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant):
                    if type(node.value) not in (int, float):
                        raise ValueError("Only numeric constants are supported")
                    node.value = float(node.value)
                if isinstance(
                    node,
                    (
                        ast.Expression,
                        ast.Constant,
                        ast.Load,
                        ast.BinOp,
                        ast.UnaryOp,
                        ast.Add,
                        ast.Sub,
                        ast.Mult,
                        ast.Div,
                        ast.FloorDiv,
                        ast.Mod,
                        ast.Pow,
                        ast.USub,
                        ast.UAdd,
                    ),
                ):
                    continue
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in allowed_funcs:
                    continue
                if isinstance(node, ast.Name) and node.id in allowed_funcs:
                    continue
                raise ValueError(f"Disallowed token in math expression: {type(node).__name__}")
            val = eval(compile(tree, "<math>", "eval"), {"__builtins__": {}}, allowed_funcs)  # noqa: S307
            return json.dumps({"expression": expr, "result": round(float(val), prec)})
        except Exception as exc:
            return json.dumps({"error": str(exc)})

    return json.dumps({"error": f"Unknown playground tool: {name}"})
