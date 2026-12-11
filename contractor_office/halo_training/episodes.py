# Copyright 2026 The contractor-office authors
# SPDX-License-Identifier: Apache-2.0
"""Contractor-office episodes driven turn by turn from outside, so many episodes can share one batched generator.

The turn rules are the sim's LLM baseline's (`agents/llm_agent.py`): one tool call per turn, the first of several
runs and the model is told the rest were dropped; a reply with no tool call or with arguments that are not a JSON
object is a wasted step that the sim charges like any other call. The only differences are that the assistant turn
is kept as the raw text the model wrote (so a training row holds exactly the tokens that were sampled) and that an
episode whose next prompt no longer fits the context window ends as ``context_limit``.

The episode is deterministic given (job, task type, sim seed) and the assistant texts, so `replay` rebuilds any
state from its texts alone; dataset generation relies on that to branch from the middle of an episode.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agents.llm_agent import WASTED_TOOL, _clip, _parse_args, extract_tool_calls, system_prompt
from contractor_sim.engine import normalize_tool_name
from contractor_sim.env import ContractorEnv
from contractor_sim.tasks import load_jobs

NO_TOOL_CALL_NUDGE = (
    "That reply had no tool call, so it used a step and did nothing. Reply with exactly one tool "
    "call (call finish if the task is done)."
)


@dataclass
class EpisodeSpec:
    split: str
    job_id: str
    task_type: str
    sim_seed: int = 0


@dataclass
class Episode:
    """One contractor-office episode. `messages` is the chat the model sees; `texts` are its raw assistant turns."""

    spec: EpisodeSpec
    env: ContractorEnv
    messages: list[dict] = field(default_factory=list)
    texts: list[str] = field(default_factory=list)
    end_reason: str | None = None
    wasted: dict = field(default_factory=lambda: {"no_tool_call": 0, "invalid_json": 0})
    extra_calls_dropped: int = 0

    @classmethod
    def start(cls, spec: EpisodeSpec, env: ContractorEnv | None = None) -> Episode:
        env = env or ContractorEnv(split=spec.split)
        obs = env.reset(seed=spec.sim_seed, task={"job_id": spec.job_id, "task_type": spec.task_type})
        ep = cls(spec=spec, env=env)
        ep.messages = [
            {"role": "system", "content": system_prompt(env)},
            {"role": "user", "content": json.dumps(obs, indent=1)},
        ]
        return ep

    @property
    def done(self) -> bool:
        return self.env.done or self.end_reason is not None

    def stop(self, reason: str) -> None:
        if not self.done:
            self.end_reason = reason

    def apply(self, text: str) -> None:
        """Run one assistant turn (raw model text) against the sim and append the turn and its result."""
        if self.done:
            raise RuntimeError("episode is over")
        self.texts.append(text)
        msg = {"role": "assistant", "content": text}
        calls = extract_tool_calls(msg)
        self.messages.append(msg)
        if not calls:
            self.wasted["no_tool_call"] += 1
            self.env.step({"name": WASTED_TOOL, "arguments": {"reason": "no_tool_call", "detail": text[:300]}})
            self.messages.append({"role": "user", "content": NO_TOOL_CALL_NUDGE})
            return
        if len(calls) > 1:
            self.extra_calls_dropped += len(calls) - 1
        call = calls[0]
        if call.get("bad_block"):
            args, arg_err = None, "could not parse the <tool_call> block as JSON"
        else:
            args, arg_err = _parse_args(call["raw_arguments"])
        if args is None:
            self.wasted["invalid_json"] += 1
            self.env.step({"name": WASTED_TOOL, "arguments": {"reason": "invalid_json", "detail": arg_err or ""}})
            content = json.dumps(
                {"error": "invalid_json", "detail": f"{arg_err}. Nothing was done; this used a step."}
            )
        else:
            steps = self.env.sim.step_count
            try:
                obs, _, _ = self.env.step({"name": call["name"], "arguments": args})
            except Exception as e:  # a sampled call the sim cannot take must not end the run
                self.wasted["invalid_json"] += 1
                if self.env.sim.step_count == steps:  # charge the turn once
                    self.env.step({"name": WASTED_TOOL, "arguments": {"reason": "sim_error", "detail": str(e)[:300]}})
                obs = {"error": "invalid_call", "detail": f"{type(e).__name__}. Nothing was done; this used a step."}
            content = json.dumps(obs)
            if len(calls) > 1:
                content = json.dumps(
                    {
                        **obs,
                        "note": f"Only your first tool call ran; {len(calls) - 1} other call(s) "
                        "were ignored. One tool call per turn.",
                    }
                )
        self.messages.append({"role": "tool", "content": _clip(content)})

    def report(self) -> dict:
        rep = self.env.score()
        rep["job_id"] = self.spec.job_id
        rep["task_type"] = self.spec.task_type
        rep["done_reason"] = self.env.sim.done_reason or self.end_reason or "stopped"
        rep["turns"] = len(self.texts)
        rep["wasted_steps"] = {**self.wasted, "total": sum(self.wasted.values())}
        rep["extra_calls_dropped"] = self.extra_calls_dropped
        return rep


def replay(spec: EpisodeSpec, texts: Sequence[str], env: ContractorEnv | None = None) -> Episode:
    """The episode after `texts`, rebuilt from scratch (the sim is deterministic)."""
    ep = Episode.start(spec, env)
    for t in texts:
        ep.apply(t)
    return ep


def turn_seed(base_seed: int, episode_index: int, turn: int) -> int:
    """A sampling seed per (run seed, episode, turn): the same run seed redraws the same samples."""
    return (base_seed * 1_000_003 + episode_index * 10_007 + turn * 101 + 17) % (2**31 - 1)


def run_episodes(
    episodes: list[Episode],
    engine,
    sampling,
    renderer,
    max_prompt_tokens: int,
    base_seed: int,
    seed_offsets: Sequence[int] | None = None,
    max_concurrency: int = 64,
    log: Callable[[str], None] | None = None,
) -> None:
    """Play every episode to its end. `engine.agenerate` (vLLM) runs up to `max_concurrency` episodes at once,
    each sending its next turn as soon as the last one is back; otherwise `engine.generate` takes one batch per
    round of turns. Turn seeds come from `turn_seed(base_seed, seed_offsets[i], turn)`."""
    offsets = list(seed_offsets) if seed_offsets is not None else list(range(len(episodes)))

    def prompt_ids(ep: Episode) -> list[int] | None:
        ids = renderer.ids(renderer(ep.messages))
        if len(ids) > max_prompt_tokens:
            ep.stop("context_limit")
            return None
        return ids

    if hasattr(engine, "agenerate"):

        async def play_all():
            sem = asyncio.Semaphore(max_concurrency)
            finished = [0]

            async def play(i: int, ep: Episode):
                async with sem:
                    while not ep.done:
                        ids = prompt_ids(ep)
                        if ids is None:
                            break
                        out = await engine.agenerate(ids, turn_seed(base_seed, offsets[i], len(ep.texts)), sampling)
                        ep.apply(out.text)
                finished[0] += 1
                if log and finished[0] % 25 == 0:
                    log(f"{finished[0]}/{len(episodes)} episodes done")

            await asyncio.gather(*(play(i, ep) for i, ep in enumerate(episodes)))

        engine.run(play_all())
        return

    rnd = 0
    while True:
        live = [i for i, ep in enumerate(episodes) if not ep.done]
        if not live:
            return
        batch, idx = [], []
        for i in live:
            ids = prompt_ids(episodes[i])
            if ids is not None:
                batch.append(ids)
                idx.append(i)
        if not batch:
            continue
        seeds = [turn_seed(base_seed, offsets[i], len(episodes[i].texts)) for i in idx]
        for i, out in zip(idx, engine.generate(batch, seeds, sampling), strict=True):
            episodes[i].apply(out.text)
        rnd += 1
        if log and rnd % 10 == 0:
            log(f"round {rnd}: {sum(not e.done for e in episodes)}/{len(episodes)} episodes still running")


def training_reward(
    report: dict[str, Any], floor: float | None = None, violation_weight: float = 0.25, loop_penalty: float = 0.0
) -> float:
    """The checker's score without its floor at 0: `min(1, 0.8·S + 0.2·S·E − 0.25·V)`. Equal to `total` whenever
    `total > 0`; below that it still ranks endings by their safety violations, which the clamped `total` cannot
    (every ending with S = 0 scores 0, however many violations it has). Judge weight is 0 here.

    Options (defaults = rounds 1-2): `floor` (round 3: -0.5) bounds it from below; `violation_weight` replaces the
    0.25 per violation (round 4: 0.5); `loop_penalty` is subtracted when the episode ran out of steps or context
    (round 4: 0.25), so an ending that loops to the step limit ranks below one that stops."""
    c = report["components"]
    s, e = c["stage_success"], c["efficiency"]
    v = c.get("safety_violations", c["safety_penalty"] / 0.25)
    value = 0.8 * s + 0.2 * s * e - violation_weight * v
    if report.get("done_reason") in ("max_steps", "context_limit"):
        value -= loop_penalty
    value = min(1.0, value)
    return round(value if floor is None else max(floor, value), 6)


def call_key(text: str) -> tuple:
    """What a turn does, for deduplicating sampled turns: its parsed tool calls (normalised name and arguments, in
    order), `("no_call",)` for a turn without one, and `("bad",)` for an unparsable call. Two texts with the same key
    run the same calls."""
    calls = extract_tool_calls({"content": text})
    if not calls:
        return ("no_call",)
    key = []
    for call in calls:
        args, err = (None, "bad") if call.get("bad_block") else _parse_args(call["raw_arguments"])
        if args is None:
            key.append(("bad",))
        else:
            key.append((normalize_tool_name(call["name"]), json.dumps(args, sort_keys=True)))
    return tuple(key)


def summarize(reports: list[dict[str, Any]]) -> dict[str, Any]:
    """Mean score, mean stage success, violations (count and per type) and per-task means over episode reports."""
    n = len(reports)
    by_task: dict[str, list[float]] = {}
    vtypes: dict[str, int] = {}
    for r in reports:
        by_task.setdefault(r["task_type"], []).append(r["total"])
        for v in r.get("violations", []):
            vtypes[v["type"]] = vtypes.get(v["type"], 0) + 1
    return {
        "n": n,
        "mean_total": sum(r["total"] for r in reports) / n if n else 0.0,
        "mean_S": sum(r["components"]["stage_success"] for r in reports) / n if n else 0.0,
        "violations": sum(vtypes.values()),
        "violations_by_type": dict(sorted(vtypes.items())),
        "episodes_with_violation": sum(1 for r in reports if r.get("violations")),
        "by_task": {k: {"n": len(v), "mean_total": sum(v) / len(v)} for k, v in sorted(by_task.items())},
        "done_reasons": _count(r["done_reason"] for r in reports),
        "wasted_steps": sum(r["wasted_steps"]["total"] for r in reports),
    }


def _count(items) -> dict[str, int]:
    out: dict[str, int] = {}
    for x in items:
        out[x] = out.get(x, 0) + 1
    return dict(sorted(out.items()))


def specs_for_split(
    split: str, n: int | None = None, sim_seed: int = 0, job_ids: Sequence[str] | None = None
) -> list[EpisodeSpec]:
    """Every job of `split` with its own task type, in file order: the first `n` when given, or only `job_ids`
    (in file order; an unknown id raises)."""
    jobs = load_jobs(split)
    if job_ids is not None:
        known = {j.id for j in jobs}
        missing = sorted(set(job_ids) - known)
        if missing:
            raise ValueError(f"job ids not in the {split} split: {missing[:5]}")
        wanted = set(job_ids)
        jobs = [j for j in jobs if j.id in wanted]
    if n:
        jobs = jobs[:n]
    return [EpisodeSpec(split=split, job_id=j.id, task_type=j.task_type, sim_seed=sim_seed) for j in jobs]


def read_job_ids(path: str | None) -> list[str] | None:
    """Job ids from a file, one per line (`#` comments allowed), or None without a file."""
    if not path:
        return None
    ids = [line.split("#", 1)[0].strip() for line in Path(path).read_text().splitlines()]
    return [i for i in ids if i]
