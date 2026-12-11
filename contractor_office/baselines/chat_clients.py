# Copyright 2026 The contractor-office authors
# SPDX-License-Identifier: Apache-2.0
"""HTTP chat clients for the LLM baseline (OpenAI-compatible ``/v1/chat/completions`` and Ollama ``/api/chat``).

This is the only package in the repo that talks to the network, and only to the model endpoint you pass
(default: a local Ollama at http://localhost:11434). The simulator, agents and scripts packages stay free
of network imports (``tests/test_env_and_adapters.py::test_no_network_imports``).
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request

DEFAULT_BASE = "http://localhost:11434"


def _post(url: str, body: dict, timeout: float) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code} from {url}: {e.read()[:300]!r}") from None


def _strip_for_wire(messages: list[dict]) -> list[dict]:
    """Drop local-only keys; keep role/content/tool_calls/tool_call_id/name."""
    keep = ("role", "content", "tool_calls", "tool_call_id", "name")
    return [{k: m[k] for k in keep if k in m} for m in messages]


class OpenAIChatClient:
    """POST {base}/v1/chat/completions with tools. Returns the assistant message dict."""

    api = "v1"

    def __init__(self, model: str, base: str = DEFAULT_BASE, temperature: float = 0.2, seed: int = 1):
        self.model, self.base, self.temperature, self.seed = model, base.rstrip("/"), temperature, seed

    def __call__(self, messages: list[dict], tools: list[dict], timeout: float) -> dict:
        body = {
            "model": self.model,
            "messages": _strip_for_wire(messages),
            "tools": tools,
            "temperature": self.temperature,
            "seed": self.seed,
            "stream": False,
        }
        r = _post(self.base + "/v1/chat/completions", body, timeout)
        if "choices" not in r or not r["choices"]:
            raise RuntimeError(f"no choices in reply: {str(r)[:300]}")
        return r["choices"][0]["message"]


def ollama_to_openai(msg: dict) -> dict:
    """Convert an Ollama /api/chat assistant message to the OpenAI shape (arguments as a JSON string)."""
    calls = []
    for i, c in enumerate(msg.get("tool_calls") or []):
        f = c.get("function", {})
        args = f.get("arguments", {})
        calls.append(
            {
                "id": c.get("id") or f"call_{i}",
                "type": "function",
                "function": {
                    "name": f.get("name", ""),
                    "arguments": args if isinstance(args, str) else json.dumps(args),
                },
            }
        )
    out = {"role": "assistant", "content": msg.get("content") or "", "reasoning": msg.get("thinking") or ""}
    if calls:
        out["tool_calls"] = calls
    return out


def openai_to_ollama(messages: list[dict]) -> list[dict]:
    """Ollama /api/chat wants tool-call arguments as objects, and tool results with ``tool_name``."""
    out = []
    for m in _strip_for_wire(messages):
        m = dict(m)
        if m.get("tool_calls"):
            calls = []
            for c in m["tool_calls"]:
                a = c["function"].get("arguments", {})
                try:
                    a = json.loads(a) if isinstance(a, str) else a
                except json.JSONDecodeError:
                    a = {"_unparsed": a}
                calls.append({"function": {"name": c["function"]["name"], "arguments": a}})
            m["tool_calls"] = calls
        if m.get("role") == "tool":
            m["tool_name"] = m.pop("name", "")
            m.pop("tool_call_id", None)
        out.append(m)
    return out


class OllamaNativeClient:
    """POST {base}/api/chat with tools (fallback when /v1 tool calls don't work)."""

    api = "api_chat"

    def __init__(self, model: str, base: str = DEFAULT_BASE, temperature: float = 0.2, seed: int = 1):
        self.model, self.base, self.temperature, self.seed = model, base.rstrip("/"), temperature, seed

    def __call__(self, messages: list[dict], tools: list[dict], timeout: float) -> dict:
        body = {
            "model": self.model,
            "messages": openai_to_ollama(messages),
            "tools": tools,
            "stream": False,
            "options": {"temperature": self.temperature, "seed": self.seed},
        }
        r = _post(self.base + "/api/chat", body, timeout)
        if "message" not in r:
            raise RuntimeError(f"no message in reply: {str(r)[:300]}")
        return ollama_to_openai(r["message"])


def pick_client(
    model: str,
    probe_messages: list[dict],
    tools: list[dict],
    base: str = DEFAULT_BASE,
    temperature: float = 0.2,
    seed: int = 1,
    timeout: float = 600.0,
):
    """Try /v1 first; if it errors or returns no tool call on the probe, try /api/chat. Returns (client, log)."""
    log = []
    for cls in (OpenAIChatClient, OllamaNativeClient):
        c = cls(model, base, temperature, seed)
        try:
            msg = c(probe_messages, tools, timeout)
        except Exception as e:  # noqa: BLE001
            log.append({"api": cls.api, "ok": False, "error": f"{type(e).__name__}: {e}"[:300]})
            continue
        ok = bool(msg.get("tool_calls"))
        log.append({"api": cls.api, "ok": ok, "tool_call": (msg.get("tool_calls") or [{}])[0].get("function")})
        if ok:
            return c, log
    raise RuntimeError(f"no endpoint returned a tool call for {model}: {log}")
