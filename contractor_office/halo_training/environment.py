# Copyright 2026 The contractor-office authors
# SPDX-License-Identifier: Apache-2.0
"""The contractor-office simulator as a Halo environment (`environment_type: contractor_office`).

A `NativeToolUseEnvironment` whose 29 tools run against one simulator per episode, graded by the simulator's
deterministic checker: `EpisodeGrade.objective` is the checker's `total` (0 to 1, -0.25 per safety violation;
SCORING.md). The turn rules match the episode runner used for the offline data and the eval (`episodes.py`):

- one tool call per turn (`max_tool_calls_per_turn: 1`; Halo drops the extra calls of a turn unrun, where the
  runner also tells the model it did);
- tools declare no Halo parameters, only the sim's JSON schema, so every call reaches the simulator, which checks
  the arguments and charges the step itself, as it does for the LLM baseline; a name Halo's registry does not
  hold (a dotted `permits.submit`, a typo) goes to the sim too, which runs the dotted form and charges the rest;
- a turn with no tool call (text, empty, or cut at the token cap) is a wasted step: the sim charges it and the
  model is told to make a call (the sim's own baseline rule), instead of Halo's default of ending the episode on a
  text answer or retrying an empty turn for free;
- tool results are clipped at 6,000 characters, as in the runner;
- the episode ends when the sim ends it (goal reached, `finish`, step budget, customer lost).

Rows: `{"prompt": <initial observation>, "job_id", "task_type", "sim_seed"}` with those three in `context_fields`;
`dataset_rows()` writes them. Register in the training process with `register()` (Halo's custom-environment
pattern: agent-docs/training-methods/async-grpo/environments/custom.md).
"""

from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents.llm_agent import MAX_TOOL_CONTENT_CHARS, WASTED_TOOL, system_prompt  # noqa: E402
from contractor_sim.env import ContractorEnv  # noqa: E402
from contractor_sim.tasks import load_jobs  # noqa: E402
from halo.environments.episodes.episode_keys import COMPLETED_KEY, LAST_TURN_KEY  # noqa: E402
from halo.environments.episodes.episode_scoring import EpisodeGrade  # noqa: E402
from halo.environments.episodes.messages import Message, StepOutcome  # noqa: E402
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment  # noqa: E402
from halo.environments.registry import register_environment  # noqa: E402
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, NativeToolResult  # noqa: E402
from halo_training.episodes import NO_TOOL_CALL_NUDGE  # noqa: E402

ENV_NAME = "contractor_office"
CONTEXT_FIELDS = ("job_id", "task_type", "sim_seed")
_SIM_KEY = "contractor_sim_key"


class ContractorOfficeEnvironment(NativeToolUseEnvironment):
    """Halo native tool use over the contractor-office simulator."""

    DEFAULT_MAX_TURNS = 200  # the sim's own step budget (1.3x the golden agent's steps) ends episodes first
    # The checker is the whole reward: no per-call bonus or penalty, which would pay for padding an episode with
    # calls (the checker already prices steps through its efficiency term).
    DEFAULT_TOOL_SUCCESS_REWARD = 0.0
    DEFAULT_TOOL_ERROR_PENALTY = 0.0

    def __init__(self, split: str = "train", **kwargs):
        self.split = split
        self._jobs = load_jobs(split)
        self._sims: dict[str, ContractorEnv] = {}
        probe = ContractorEnv(jobs=self._jobs)
        kwargs.setdefault("system_prompt", system_prompt(probe))
        kwargs.setdefault("max_tool_calls_per_turn", 1)
        kwargs.setdefault("max_observation_chars", MAX_TOOL_CONTENT_CHARS)
        super().__init__(tool_registry=self._build_registry(probe.tools), **kwargs)

    def _build_registry(self, tools: list[dict]) -> NativeToolRegistry:
        registry = NativeToolRegistry()
        for spec in tools:
            fn = spec["function"]
            registry.register(
                NativeTool(
                    name=fn["name"],
                    description=fn["description"],
                    parameters=[],
                    handler=self._handler(fn["name"]),
                    input_schema=fn["parameters"],
                )
            )
        return registry

    def _handler(self, name: str):
        def handler(**arguments: Any) -> str:
            sim = self._sims[self.active_trajectory().info[_SIM_KEY]]
            obs, _, _ = sim.step({"name": name, "arguments": arguments})
            return json.dumps(obs)

        return handler

    # ---- episode lifecycle -------------------------------------------------------------------------------------
    def _reset_single(self, prompt, context=None):
        trajectory = super()._reset_single(prompt, context)
        ctx = context or {}
        sim = ContractorEnv(jobs=self._jobs)
        sim.reset(seed=int(ctx.get("sim_seed") or 0), task={"job_id": ctx["job_id"], "task_type": ctx["task_type"]})
        key = uuid.uuid4().hex
        self._sims[key] = sim
        trajectory.info[_SIM_KEY] = key
        return trajectory

    def _sim(self, trajectory) -> ContractorEnv:
        return self._sims[trajectory.info[_SIM_KEY]]

    def _end_if_sim_done(self, outcome: StepOutcome) -> StepOutcome:
        sim = self._sim(outcome.trajectory)
        if not sim.done or outcome.done:
            return outcome
        outcome.trajectory.info[COMPLETED_KEY] = True
        outcome.trajectory.info["final_response"] = sim.sim.done_reason
        return StepOutcome(
            trajectory=outcome.trajectory, reward=outcome.reward, done=True, truncated=False, info=outcome.info
        )

    def _step_single(self, trajectory, action, context=None):
        return self._end_if_sim_done(super()._step_single(trajectory, action, context))

    def _unknown_tool_result(self, tc) -> NativeToolResult:
        """A name the registry does not hold still reaches the sim: it runs a dotted name and charges an unknown one."""
        trajectory = self.active_trajectory()
        if trajectory is None:
            return super()._unknown_tool_result(tc)
        try:
            obs, _, _ = self._sim(trajectory).step({"name": tc.name, "arguments": tc.arguments or {}})
        except Exception as e:  # as _execute_tool_calls does for a registered tool: a fault is an observation
            return NativeToolResult(
                tool_call_id=tc.id, name=tc.name, content=f"Error: {type(e).__name__}", success=False
            )
        known = not (isinstance(obs.get("result"), dict) and obs["result"].get("error") == "unknown_tool")
        # Not flagged unknown_tool: the sim charged the step, so the turn is a real (bad) action to learn from.
        return NativeToolResult(
            tool_call_id=tc.id, name=tc.name, content=self._truncate_observation(json.dumps(obs)), success=known
        )

    def _step_without_tool_calls(self, trajectory, action, ctx):
        """Any turn without a tool call (text, empty, or cut at the token cap) is a wasted step, as in the sim's
        baseline loop, not a final answer and not a free retry."""
        sim = self._sim(trajectory)
        sim.step({"name": WASTED_TOOL, "arguments": {"reason": "no_tool_call", "detail": (action or "")[:300]}})
        if not sim.done and not ctx.get(LAST_TURN_KEY):
            trajectory.add_message(Message.user(NO_TOOL_CALL_NUDGE))
        return self._end_if_sim_done(
            StepOutcome(trajectory=trajectory, reward=0.0, done=False, truncated=False, info={})
        )

    def _grade_episode(self, trajectory, context=None) -> EpisodeGrade:
        return EpisodeGrade(float(self._sim(trajectory).score()["total"]))

    def _release_episode(self, episode_id: int) -> None:
        trajectory = self._trajectories.get(episode_id)
        if trajectory is not None:
            self._sims.pop(trajectory.info.get(_SIM_KEY, ""), None)


def dataset_rows(split: str, sim_seed: int = 0) -> list[dict]:
    """One row per job of `split` with its own task type: the initial observation as the prompt, plus context."""
    rows = []
    env = ContractorEnv(split=split)
    for job in load_jobs(split):
        obs = env.reset(seed=sim_seed, task={"job_id": job.id, "task_type": job.task_type})
        rows.append(
            {"prompt": json.dumps(obs, indent=1), "job_id": job.id, "task_type": job.task_type, "sim_seed": sim_seed}
        )
    return rows


def register() -> None:
    register_environment(ENV_NAME, lambda env_config: ContractorOfficeEnvironment(**env_config))
