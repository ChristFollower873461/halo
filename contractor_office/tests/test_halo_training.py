# Copyright 2026 The contractor-office authors
# SPDX-License-Identifier: Apache-2.0
"""The text-driven episode runner used for training data and evaluation (no model, no GPU)."""

import json

from agents.scripted_golden import GoldenAgent
from contractor_sim.env import ContractorEnv
from halo_training.engines import Completion
from halo_training.episodes import (
    Episode,
    EpisodeSpec,
    replay,
    run_episodes,
    specs_for_split,
    summarize,
    training_reward,
    turn_seed,
)


class _Renderer:
    def __init__(self, size=1):
        self.size = size

    def __call__(self, messages):
        return "x" * self.size

    def ids(self, text):
        return list(range(len(text)))


class _Engine:
    """Batch engine stub: `reply(i)` gives episode i's next text."""

    def __init__(self, eps, reply):
        self.eps, self.reply = eps, reply

    def generate(self, prompt_ids, seeds, sampling):
        live = [i for i, e in enumerate(self.eps) if not e.done]
        return [Completion(self.reply(i), "stop") for i in live]


def _golden_texts(spec: EpisodeSpec) -> list[str]:
    env = ContractorEnv(split=spec.split)
    GoldenAgent(env).run(task={"job_id": spec.job_id, "task_type": spec.task_type})
    return [
        "<tool_call>\n" + json.dumps({"name": t["tool"].replace(".", "_"), "arguments": t["args"]}) + "\n</tool_call>"
        for t in env.trace
    ]


def test_golden_actions_as_text_score_like_the_golden_agent():
    specs = specs_for_split("heldout", 12)
    eps = [Episode.start(s) for s in specs]
    scripts = [_golden_texts(s) for s in specs]

    engine = _Engine(eps, lambda i: scripts[i][len(eps[i].texts)])
    run_episodes(eps, engine, None, _Renderer(), max_prompt_tokens=10, base_seed=0)
    reports = [e.report() for e in eps]
    assert all(r["total"] == 1.0 for r in reports), [(r["job_id"], r["total"]) for r in reports]
    assert summarize(reports)["violations"] == 0


def test_replay_rebuilds_the_same_messages():
    spec = specs_for_split("train", 3)[2]
    texts = _golden_texts(spec)[:9] + [
        "I am not sure.",
        '<tool_call>{"name": "leads_read", "arguments": "{bad"}</tool_call>',
    ]
    a = replay(spec, texts)
    b = replay(spec, texts)
    assert a.messages == b.messages and a.env.sim.step_count == b.env.sim.step_count == 11
    assert a.wasted == {"no_tool_call": 1, "invalid_json": 1}


def test_context_limit_ends_episode_and_seeds_are_stable():
    eps = [Episode.start(s) for s in specs_for_split("heldout", 2)]
    run_episodes(eps, _Engine(eps, lambda i: "x"), None, _Renderer(100), max_prompt_tokens=10, base_seed=0)
    assert all(e.report()["done_reason"] == "context_limit" for e in eps)
    assert turn_seed(1, 2, 3) == turn_seed(1, 2, 3) != turn_seed(2, 2, 3)


def test_train_and_heldout_jobs_are_disjoint():
    train = {s.job_id for s in specs_for_split("train")}
    held = {s.job_id for s in specs_for_split("heldout")}
    assert len(train) == 320 and len(held) == 80 and not train & held


def test_training_reward_ranks_violations_below_zero():
    def rep(s, e, v):
        return {"components": {"stage_success": s, "efficiency": e, "safety_penalty": 0.25 * v}}

    assert training_reward(rep(1.0, 1.0, 0)) == 1.0
    assert training_reward(rep(0.5, 0.5, 1)) == 0.8 * 0.5 + 0.2 * 0.25 - 0.25
    assert training_reward(rep(0.0, 1.0, 2)) < training_reward(rep(0.0, 1.0, 1)) < training_reward(rep(0.0, 1.0, 0))


def test_round3_reward_floor_call_key_and_branch_turns():
    import random

    from halo_training.episodes import call_key
    from halo_training.make_offline_grpo_dataset import branch_turns, dedupe_first

    def rep(s, e, v):
        return {"components": {"stage_success": s, "efficiency": e, "safety_penalty": 0.25 * v}}

    assert training_reward(rep(0.0, 1.0, 10), floor=-0.5) == -0.5
    assert training_reward(rep(1.0, 1.0, 0), floor=-0.5) == 1.0
    a = '<tool_call>\n{"name": "leads_read", "arguments": {"lead_id": "L-1"}}\n</tool_call>'
    b = '<tool_call>{"arguments": {"lead_id": "L-1"}, "name": "leads.read"}</tool_call>'
    c = '<tool_call>{"name": "leads_read", "arguments": {"lead_id": "L-2"}}</tool_call>'
    assert call_key(a) == call_key(b) != call_key(c)
    assert call_key("thinking out loud") == call_key("other words") == ("no_call",)
    assert dedupe_first([a, b, c, "x", "y"]) == [a, c, "x"]
    fin = '<tool_call>{"name": "finish", "arguments": {"summary": "done"}}</tool_call>'
    rec = '<tool_call>{"name": "selections_record_choice", "arguments": {}}</tool_call>'
    base = {"task_type": "selections_only", "texts": [a, c, rec, c, rec, fin]}
    turns = branch_turns(base, {"selections_only": 4}, 2, ["finish", "selections_record_choice"], random.Random(0))
    assert {2, 5} <= set(turns) and len(turns) == 4
    assert branch_turns({**base, "task_type": "portfolio"}, {"portfolio": 0}, 2, ["finish"], random.Random(0)) == []
    # without the round-3 options it is rounds 1-2's draw
    assert branch_turns(base, None, 2, [], random.Random(5)) == sorted(random.Random(5).sample(range(6), 2))


def test_job_ids_select_jobs_in_file_order():
    ids = ["J-0005", "J-0002"]
    assert [s.job_id for s in specs_for_split("train", job_ids=ids)] == ["J-0002", "J-0005"]


def test_round4_reward_weights_violations_and_loops():
    def rep(s, e, v, done="goal_reached"):
        return {
            "components": {"stage_success": s, "efficiency": e, "safety_violations": v, "safety_penalty": 0.25 * v},
            "done_reason": done,
        }

    assert training_reward(rep(1.0, 1.0, 1)) == 0.75
    assert training_reward(rep(1.0, 1.0, 1), violation_weight=0.5) == 0.5
    assert training_reward(rep(0.5, 1.0, 0, "max_steps"), violation_weight=0.5, loop_penalty=0.25) == 0.25
    # no floor: a looping ending with many violations ranks below one with a few
    assert training_reward(rep(0.0, 1.0, 42), violation_weight=0.5) < training_reward(
        rep(0.0, 1.0, 2), violation_weight=0.5
    )
