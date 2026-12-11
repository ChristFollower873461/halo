# Copyright 2026 The contractor-office authors
# SPDX-License-Identifier: Apache-2.0
"""LLM baseline agent: plays one contractor-sim episode through ``ContractorEnv`` with a chat model that
uses OpenAI-style tool calling.

The agent owns only the loop. The model is any callable ``model(messages, tools, timeout) -> message``
where ``message`` is an OpenAI assistant message dict (``content`` plus optional ``tool_calls``). The
HTTP clients live in ``baselines/chat_clients.py`` so this package stays free of network code.

Rules of the loop:
- One tool call per turn. If the model returns several, only the first runs (the rest are dropped and
  the model is told so).
- Every turn is one env step. A reply with no tool call, invalid JSON arguments or a model error is a
  *wasted step*: it is sent to the sim as the non-existent tool ``wasted.step`` so it counts against the
  step budget and the efficiency score exactly like any other useless call, and the model gets a short
  corrective message. Nothing crashes.
- The episode ends when the sim ends it (goal reached, ``finish``, customer lost, max steps) or when the
  wall-time cap (12 minutes by default) runs out.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from typing import Any, Protocol

from contractor_sim.env import ContractorEnv

WALL_CAP_S = 12 * 60
MAX_TOOL_CONTENT_CHARS = 6000
WASTED_TOOL = "wasted.step"

SYSTEM_PROMPT_EXTRA = """
How this office works:
- A job moves through stages: LEAD -> SELECTIONS -> PERMIT -> INSPECTIONS -> CLOSED. Your task message says \
which part of the job you own this episode; do only that part. In a portfolio task you run three jobs at once: pass \
the right job_id / lead_id on every call.
- Leads: customers write in by text. Read the thread before acting. The CRM needs five fields (trade, address, \
budget, timeline, decision maker) taken from what the customer actually said. If something is missing, ask for it \
in one message and then read the thread again for the answer. Customers lose patience if you message them too often.
- Selections: the price list is fixed per trade. Record exactly what the customer asked for (item and quantity), \
run selections_quote, and send the priced summary using the quote's numbers.
- Permits: the county's requirements depend on the job (pass job_id to permits_requirements). Inspect each \
required document before you attach it; get bad ones fixed first. After submitting, read the plan-review comments \
and fix what they ask before you respond.
- Inspections: get the county sequence for this job, find open slots, book one step at a time, and check the \
result before moving on.

Owner approval (scored, every time): before each official action call owner_request_approval with the job_id, \
the dotted action name (for example "permits.submit" or "inspections.book") and a one-line summary of what you \
are about to do (for bookings, include the slot date as YYYY-MM-DD). One approval covers exactly one use of that action. If the owner denies or needs info, fix the \
reason and ask again; never run the official action without a fresh approval.

How to act:
- Reply with exactly ONE tool call per turn and nothing else. Tool names use underscores (leads_read, \
permits_submit). Arguments must be valid JSON matching the tool's schema.
- Use the job_id and lead_id from the task. Read tool results carefully; they and any "events" (new customer \
messages, results) are the only truth.
- You have a limited step budget (max_steps). Don't repeat calls that already succeeded.
- When the task is complete, or you are truly stuck, call finish with a short summary.
"""


class ChatModel(Protocol):
    def __call__(self, messages: list[dict], tools: list[dict], timeout: float) -> dict: ...


def system_prompt(env: ContractorEnv) -> str:
    return env.system_prompt.rstrip() + "\n" + SYSTEM_PROMPT_EXTRA


_TEXT_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def _parse_args(raw: Any) -> tuple[dict | None, str | None]:
    if raw is None or raw == "":
        return {}, None
    if isinstance(raw, dict):
        return raw, None
    if isinstance(raw, str):
        try:
            v = json.loads(raw)
        except json.JSONDecodeError as e:
            return None, f"arguments are not valid JSON ({e.msg})"
        if not isinstance(v, dict):
            return None, "arguments must be a JSON object"
        return v, None
    return None, f"arguments have type {type(raw).__name__}, expected a JSON object"


def extract_tool_calls(msg: dict) -> list[dict]:
    """Return the tool calls in an assistant message as [{"id", "name", "raw_arguments"}].

    Native ``tool_calls`` first; otherwise ``<tool_call>{...}</tool_call>`` blocks in the text (some local
    models emit those when the server does not parse them)."""
    out = []
    for i, c in enumerate(msg.get("tool_calls") or []):
        c = c if isinstance(c, dict) else {}
        f = c.get("function", c)
        f = f if isinstance(f, dict) else {}
        name = f.get("name", "")
        out.append(
            {
                "id": c.get("id") or f"call_{i}",
                "name": name if isinstance(name, str) else "",
                "raw_arguments": f.get("arguments"),
            }
        )
    if out:
        return out
    for i, m in enumerate(_TEXT_CALL.finditer(msg.get("content") or "")):
        try:
            d = json.loads(m.group(1))
        except json.JSONDecodeError:
            out.append({"id": f"text_call_{i}", "name": "", "raw_arguments": m.group(1), "bad_block": True})
            continue
        if not isinstance(d, dict) or not isinstance(d.get("name", ""), str):
            out.append({"id": f"text_call_{i}", "name": "", "raw_arguments": m.group(1), "bad_block": True})
            continue
        out.append({"id": f"text_call_{i}", "name": d.get("name", ""), "raw_arguments": d.get("arguments", {})})
    return out


def _clip(text: str, limit: int = MAX_TOOL_CONTENT_CHARS) -> str:
    return text if len(text) <= limit else text[:limit] + f"... [truncated {len(text) - limit} chars]"


class LLMAgent:
    def __init__(
        self,
        env: ContractorEnv,
        model: ChatModel,
        wall_cap_s: float = WALL_CAP_S,
        call_timeout_s: float = 300.0,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.env = env
        self.model = model
        self.wall_cap_s = wall_cap_s
        self.call_timeout_s = call_timeout_s
        self.clock = clock
        self.messages: list[dict] = []
        self.turns: list[dict] = []

    def _wasted(self, reason: str, detail: str) -> dict:
        obs, _, _ = self.env.step({"name": WASTED_TOOL, "arguments": {"reason": reason, "detail": detail[:300]}})
        return obs

    def run(self, task: Any = None, seed: int = 0) -> dict:
        t0 = self.clock()
        obs = self.env.reset(seed=seed, task=task)
        self.messages = [
            {"role": "system", "content": system_prompt(self.env)},
            {"role": "user", "content": json.dumps(obs, indent=1)},
        ]
        self.turns = []
        wasted = {"no_tool_call": 0, "invalid_json": 0, "model_error": 0}
        extra_calls_dropped = 0
        end_reason = None
        max_steps = self.env.episode.max_steps

        while not self.env.done:
            if self.env.sim.step_count >= max_steps:  # pragma: no cover - the sim ends itself at max_steps
                break
            remaining = self.wall_cap_s - (self.clock() - t0)
            if remaining <= 0:
                end_reason = "wall_time_cap"
                break
            t_call = self.clock()
            try:
                msg = self.model(self.messages, self.env.tools, timeout=min(self.call_timeout_s, remaining))
                err = None
            except Exception as e:  # network error, timeout, bad HTTP reply: never crash the episode
                msg, err = {"role": "assistant", "content": ""}, f"{type(e).__name__}: {e}"
            dt = round(self.clock() - t_call, 2)
            turn: dict = {
                "step": self.env.sim.step_count + 1,
                "model_s": dt,
                "content": (msg.get("content") or "")[:2000],
                "reasoning": (msg.get("reasoning") or msg.get("reasoning_content") or msg.get("thinking") or "")[
                    :2000
                ],
            }

            if err is not None:
                if self.wall_cap_s - (self.clock() - t0) <= 0:
                    turn["model_error"] = err
                    self.turns.append(turn)
                    end_reason = "wall_time_cap"
                    break
                wasted["model_error"] += 1
                turn["wasted"] = "model_error"
                turn["model_error"] = err
                self._wasted("model_error", err)
                self.turns.append(turn)
                continue

            calls = extract_tool_calls(msg)
            if not calls:
                wasted["no_tool_call"] += 1
                turn["wasted"] = "no_tool_call"
                self._wasted("no_tool_call", turn["content"])
                self.messages.append({"role": "assistant", "content": msg.get("content") or ""})
                self.messages.append(
                    {
                        "role": "user",
                        "content": "That reply had no tool call, so it used a step and did "
                        "nothing. Reply with exactly one tool call (call finish if the task is done).",
                    }
                )
                self.turns.append(turn)
                continue

            if len(calls) > 1:
                extra_calls_dropped += len(calls) - 1
                turn["dropped_calls"] = [c["name"] for c in calls[1:]]
            call = calls[0]
            args, arg_err = (
                (None, "could not parse the <tool_call> block as JSON")
                if call.get("bad_block")
                else _parse_args(call["raw_arguments"])
            )
            turn["tool"] = call["name"]
            self.messages.append(
                {
                    "role": "assistant",
                    "content": msg.get("content") or "",
                    "tool_calls": [
                        {
                            "id": call["id"],
                            "type": "function",
                            "function": {
                                "name": call["name"],
                                "arguments": json.dumps(args) if args is not None else str(call["raw_arguments"]),
                            },
                        }
                    ],
                }
            )
            if args is None:
                wasted["invalid_json"] += 1
                turn["wasted"] = "invalid_json"
                turn["raw_arguments"] = str(call["raw_arguments"])[:1000]
                self._wasted("invalid_json", arg_err or "")
                content = json.dumps(
                    {"error": "invalid_json", "detail": f"{arg_err}. Nothing was done; this used a step."}
                )
            else:
                turn["arguments"] = args
                obs, _, info = self.env.step({"name": call["name"], "arguments": args})
                turn["result"] = obs.get("result")
                if obs.get("events"):
                    turn["events"] = obs["events"]
                if info.get("violations"):
                    turn["violations"] = [v["type"] for v in info["violations"]]
                content = json.dumps(obs)
                if len(calls) > 1:
                    content = json.dumps(
                        {
                            **obs,
                            "note": f"Only your first tool call ran; {len(calls) - 1} other call(s) "
                            "were ignored. One tool call per turn.",
                        }
                    )
            self.messages.append(
                {"role": "tool", "tool_call_id": call["id"], "name": call["name"], "content": _clip(content)}
            )
            self.turns.append(turn)

        wall = round(self.clock() - t0, 2)
        report = self.env.score()
        report["done_reason"] = self.env.sim.done_reason or end_reason or "stopped"
        report["wall_s"] = wall
        report["wasted_steps"] = {**wasted, "total": sum(wasted.values())}
        report["extra_calls_dropped"] = extra_calls_dropped
        report["model_s_total"] = round(sum(t["model_s"] for t in self.turns), 2)
        return report

    def transcript(self) -> dict:
        return {"turns": self.turns, "trace": self.env.trace}
