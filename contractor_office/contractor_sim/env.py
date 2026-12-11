# Copyright 2026 The contractor-office authors
# SPDX-License-Identifier: Apache-2.0
"""Gym-style environment + plain chat-transcript adapter.

    env = ContractorEnv(split="heldout")
    obs = env.reset(seed=0, task={"job_id": "H-0001", "task_type": "full_job"})
    obs, done, info = env.step({"name": "leads_list_new", "arguments": {}})

Tool schemas (OpenAI function-calling format) are in ``tools.json`` at the repo root and in ``env.tools``.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .models import Job
from .score import Judge, score_episode
from .tasks import Episode, load_jobs, make_episode, office_policy
from .tools import openai_tools

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_JSON = REPO_ROOT / "tools.json"


def _parse_tool_call(tool_call: Any) -> tuple[str, Any]:
    """Accept {"name", "arguments"}, OpenAI {"function": {"name", "arguments"}} or ("name", args)."""
    if isinstance(tool_call, (list, tuple)) and len(tool_call) == 2:
        return str(tool_call[0]), tool_call[1]
    if isinstance(tool_call, dict):
        if "function" in tool_call:
            f = tool_call["function"]
            return f.get("name", ""), f.get("arguments", {})
        return tool_call.get("name", ""), tool_call.get("arguments", tool_call.get("args", {}))
    raise TypeError(f"cannot read tool call {tool_call!r}")


class ContractorEnv:
    """reset(seed, task) -> observation; step(tool_call) -> (observation, done, info)."""

    def __init__(
        self,
        jobs: list[Job] | None = None,
        split: str = "heldout",
        judge: Judge | None = None,
        judge_weight: float = 0.0,
    ):
        self.jobs = jobs if jobs is not None else load_jobs(split)
        self.by_id = {j.id: j for j in self.jobs}
        self.judge = judge
        self.judge_weight = judge_weight
        self.episode: Episode | None = None
        self.sim = None
        self.tools = openai_tools()
        self.system_prompt = office_policy()

    # ------------------------------------------------------------------
    def reset(self, seed: int = 0, task: Any = None) -> dict:
        if isinstance(task, Episode):
            ep = task
        else:
            job_id, task_type = None, None
            if isinstance(task, dict):
                job_id, task_type = task.get("job_id"), task.get("task_type")
            elif isinstance(task, str):
                if task in self.by_id:
                    job_id = task
                else:
                    task_type = task
            job = self.by_id[job_id] if job_id else self.jobs[seed % len(self.jobs)]
            ep = make_episode(job, task_type, seed=seed)
        self.episode = ep
        self.sim = ep.new_sim()
        return ep.initial_observation(self.sim)

    def step(self, tool_call: Any) -> tuple[dict, bool, dict]:
        if self.sim is None:
            raise RuntimeError("call reset() first")
        name, args = _parse_tool_call(tool_call)
        n_viol = len(self.sim.violations)
        obs = self.sim.call(name, args)
        info: dict = {
            "violations": self.sim.violations[n_viol:],
            "stage": self.sim.stage.value,
            "step": self.sim.step_count,
        }
        if self.sim.done:
            info["score"] = self.score()
        return obs, self.sim.done, info

    def score(self) -> dict:
        return score_episode(self.sim, self.episode, self.judge, self.judge_weight)

    @property
    def done(self) -> bool:
        return bool(self.sim and self.sim.done)

    @property
    def trace(self) -> list[dict]:
        return self.sim.trace if self.sim else []


# ----------------------------------------------------------------------------------------------
# Plain chat-transcript adapter
# ----------------------------------------------------------------------------------------------
_TEXT_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


class ChatTranscriptAdapter:
    """Drive the env with OpenAI-style chat messages.

    - ``start()`` returns [system, user] messages.
    - ``assistant_turn(msg)`` takes an assistant message with ``tool_calls`` (OpenAI format) or text containing
      ``<tool_call>{"name": ..., "arguments": {...}}</tool_call>`` blocks, runs them, appends the tool messages and
      returns them. An assistant turn with no tool call ends the episode (``finish`` with the text).
    """

    def __init__(self, env: ContractorEnv):
        self.env = env
        self.messages: list[dict] = []
        self._n = 0

    def start(self, seed: int = 0, task: Any = None) -> list[dict]:
        obs = self.env.reset(seed=seed, task=task)
        self.messages = [
            {"role": "system", "content": self.env.system_prompt},
            {"role": "user", "content": json.dumps(obs, indent=1)},
        ]
        return list(self.messages)

    def assistant_turn(self, msg: dict | str) -> list[dict]:
        if isinstance(msg, str):
            msg = {"role": "assistant", "content": msg}
        calls = list(msg.get("tool_calls") or [])
        if not calls:
            for m in _TEXT_CALL.finditer(msg.get("content") or ""):
                try:
                    d = json.loads(m.group(1))
                except json.JSONDecodeError:
                    continue
                self._n += 1
                calls.append(
                    {
                        "id": f"call_{self._n}",
                        "type": "function",
                        "function": {"name": d.get("name", ""), "arguments": json.dumps(d.get("arguments", {}))},
                    }
                )
        self.messages.append(
            {"role": "assistant", "content": msg.get("content") or "", **({"tool_calls": calls} if calls else {})}
        )
        out = []
        if not calls:
            if not self.env.done:
                self.env.step({"name": "finish", "arguments": {"summary": (msg.get("content") or "")[:500]}})
            return out
        for c in calls:
            if self.env.done:
                break
            obs, done, info = self.env.step(c)
            tm = {
                "role": "tool",
                "tool_call_id": c.get("id", ""),
                "name": c["function"]["name"],
                "content": json.dumps(obs),
            }
            self.messages.append(tm)
            out.append(tm)
        return out

    @property
    def done(self) -> bool:
        return self.env.done


def write_tools_json(path: Path = TOOLS_JSON) -> Path:
    path.write_text(json.dumps(openai_tools(), indent=2, sort_keys=True) + "\n")
    return path
