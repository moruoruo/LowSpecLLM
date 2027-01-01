"""Stateless text and function-call subset. Reject unsupported semantics explicitly."""
import json
import time
import uuid


def _text(content):
    if isinstance(content, str):
        return content
    if not isinstance(content, list) or any(not isinstance(b, dict) or b.get("type") not in
                                            ("input_text", "output_text", "text") for b in content):
        raise ValueError("仅支持文本内容块")
    return "\n".join(b["text"] for b in content)


def to_chat(route, body):
    messages = []
    claude = route == "/v1/messages"
    allowed = {"model", "temperature", "top_p", "stream", "tools"}
    allowed.update({"system", "max_tokens", "messages", "stop_sequences"} if claude else
                   {"instructions", "input", "max_output_tokens", "store"})
    if body.get("stream") or body.get("store") or set(body) - allowed:
        raise ValueError("当前协议适配仅支持无状态、非流式文本及函数调用。请检查请求字段。")
    if not body.get("model"):
        raise ValueError("需要 model")
    system = body.get("system" if claude else "instructions")
    if system:
        messages.append({"role": "system", "content": _text(system)})
    entries = body["messages" if claude else "input"]
    if isinstance(entries, str) and not claude:
        entries = [{"role": "user", "content": entries}]
    if not isinstance(entries, list) or not entries or not all(isinstance(x, dict) for x in entries):
        raise ValueError("需要有效的消息列表")
    for row in entries:
        role, content = row.get("role"), row.get("content")
        if not claude and row.get("type") == "function_call_output":
            messages.append(dict(role="tool", tool_call_id=row["call_id"], content=_text(row["output"])))
        elif not claude and row.get("type") == "function_call":
            call = dict(id=row["call_id"], type="function", function=dict(name=row["name"], arguments=row["arguments"]))
            if messages and messages[-1].get("tool_calls"):
                messages[-1]["tool_calls"].append(call)
            else:
                messages.append(dict(role="assistant", content=None, tool_calls=[call]))
        elif role not in ("user", "assistant", "system", "developer"):
            raise ValueError("不支持的消息类型")
        elif claude and isinstance(content, list):
            texts, calls = [], []
            for b in content:
                if not isinstance(b, dict):
                    raise ValueError("无效的消息块")
                if b.get("type") == "tool_use" and role == "assistant":
                    calls.append(dict(id=b["id"], type="function", function=dict(
                        name=b["name"], arguments=json.dumps(b["input"], ensure_ascii=False))))
                elif b.get("type") == "tool_result" and role == "user":
                    messages.append(dict(role="tool", tool_call_id=b["tool_use_id"], content=_text(b["content"])))
                else:
                    texts.append(_text([b]))
            if texts or calls:
                msg = dict(role=role, content="\n".join(texts))
                if calls:
                    msg["tool_calls"] = calls
                messages.append(msg)
        else:
            messages.append(dict(role="system" if role == "developer" else role, content=_text(content)))
    payload = {k: body[k] for k in ("model", "temperature", "top_p") if k in body}
    payload.update(messages=messages, stream=False)
    limit = body["max_tokens"] if claude else body.get("max_output_tokens", 1024)
    if type(limit) is not int or limit <= 0:
        raise ValueError("无效的输出长度")
    payload["max_tokens"] = limit
    if body.get("stop_sequences"):
        payload["stop"] = body["stop_sequences"]
    for tool in body.get("tools") or []:
        if not isinstance(tool, dict) or (not claude and tool.get("type") != "function"):
            raise ValueError("仅支持函数工具")
        spec = dict(name=tool["name"], description=tool.get("description", ""),
                    parameters=tool["input_schema" if claude else "parameters"])
        payload.setdefault("tools", []).append(dict(type="function", function=spec))
    return payload


def from_chat(route, answer, model):
    choice = answer["choices"][0]
    message = choice["message"]
    text = message.get("content") or ""
    calls = message.get("tool_calls") or []
    uid = uuid.uuid4().hex
    usage = answer.get("usage") or {}
    inp, out = usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)
    truncated = choice.get("finish_reason") == "length"
    if route == "/v1/messages":
        blocks = [{"type": "text", "text": text}] if text else []
        for tc in calls:
            fn = tc["function"]
            blocks.append(dict(type="tool_use", id=tc["id"], name=fn["name"], input=json.loads(fn["arguments"])))
        return dict(id="msg_"+uid, type="message", role="assistant", model=model, content=blocks,
                    stop_reason="max_tokens" if truncated else ("tool_use" if calls else "end_turn"),
                    stop_sequence=None, usage=dict(input_tokens=inp, output_tokens=out))
    status = "incomplete" if truncated else "completed"
    items = []
    if text:
        items.append(dict(type="message", id="msg_"+uid, role="assistant", status=status,
                          content=[dict(type="output_text", text=text, annotations=[])]))
    for tc in calls:
        fn = tc["function"]
        items.append(dict(type="function_call", id="fc_"+uuid.uuid4().hex, call_id=tc["id"],
                          name=fn["name"], arguments=fn["arguments"], status=status))
    return dict(id="resp_"+uid, object="response", created_at=int(time.time()), model=model,
                status=status, output=items, error=None,
                incomplete_details={"reason": "max_output_tokens"} if truncated else None,
                usage=dict(input_tokens=inp, output_tokens=out, total_tokens=inp + out))
