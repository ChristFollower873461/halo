# Copyright 2026 The contractor-office authors
# SPDX-License-Identifier: Apache-2.0
"""The Halo environment wrapper (runs where Halo imports, i.e. in the Halo image; skipped elsewhere)."""
import json

import pytest

halo = pytest.importorskip("halo.environments.registry")

from agents.scripted_golden import GoldenAgent  # noqa: E402
from contractor_sim.env import ContractorEnv  # noqa: E402
from halo.configs.grpo_environmental import EnvironmentConfig  # noqa: E402
from halo.environments.registry import _environment_registry, build_environment  # noqa: E402
from halo_training import environment  # noqa: E402
from halo_training.episodes import replay, specs_for_split  # noqa: E402


@pytest.fixture
def env():
    before = dict(_environment_registry)
    environment.register()
    built = build_environment(environment.ENV_NAME,
                              EnvironmentConfig(environment_type=environment.ENV_NAME,
                                                environment_kwargs={"split": "heldout"}).to_env_config())
    yield built
    _environment_registry.clear()
    _environment_registry.update(before)


def _golden_calls(job_id, task_type):
    sim = ContractorEnv(split="heldout")
    report = GoldenAgent(sim).run(task={"job_id": job_id, "task_type": task_type})
    return report, [(t["tool"].replace(".", "_"), t["args"]) for t in sim.trace]


def _call(i, name, args):
    return {"id": f"c{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def _play(env, row, turns):
    ids, _ = env.reset([row["prompt"]], [{k: row[k] for k in environment.CONTEXT_FIELDS}])
    step = None
    for i, turn in enumerate(turns):
        if isinstance(turn, str):
            step = env.step(ids, [turn], [{}])[0]
        else:
            name, args = turn
            step = env.step(ids, [""], [{"tool_calls": [_call(i, name, args)]}])[0]
        if step.done:
            break
    return ids, step


@pytest.mark.parametrize("task", ["lead_only", "permit_only", "full_job", "portfolio"])
def test_golden_calls_grade_one(env, task):
    row = next(r for r in environment.dataset_rows("heldout") if r["task_type"] == task)
    report, calls = _golden_calls(row["job_id"], task)
    assert report["total"] == 1.0
    ids, step = _play(env, row, calls)
    assert step.done and step.trajectory.info["completed"]
    assert env._grade_episode(step.trajectory).objective == 1.0
    assert step.trajectory.total_reward == pytest.approx(1.0)
    env.cleanup(ids)
    assert not env._sims


@pytest.mark.parametrize("odd_turn", ["Hmm, let me think about this.", "", ("leads.list_new", {}),
                                      ("leads_nonexistent", {})])
def test_odd_turns_cost_a_step_and_match_the_runner(env, odd_turn):
    row = environment.dataset_rows("heldout")[0]
    _, calls = _golden_calls(row["job_id"], row["task_type"])
    turns = [calls[0], odd_turn, *calls[1:]]
    ids, step = _play(env, row, turns)
    halo_total = step.trajectory.total_reward

    spec = next(s for s in specs_for_split("heldout") if s.job_id == row["job_id"])
    texts = [t if isinstance(t, str) else "<tool_call>\n" + json.dumps({"name": t[0], "arguments": t[1]}) +
             "\n</tool_call>" for t in turns]
    ep = replay(spec, texts)
    assert ep.done and step.done
    assert ep.report()["total"] == pytest.approx(halo_total)
    assert ep.env.sim.step_count == env._sim(step.trajectory).sim.step_count == len(turns)
    if isinstance(odd_turn, str):
        assert any(m.role == "user" and "no tool call" in m.content for m in step.trajectory.messages)
