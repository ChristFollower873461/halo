# Copyright 2026 The contractor-office authors
# SPDX-License-Identifier: Apache-2.0
import statistics

import pytest

from agents.scripted_bad import MISTAKE_TO_VIOLATION, run_all
from agents.scripted_golden import GoldenAgent, evaluate
from contractor_sim.env import ContractorEnv
from contractor_sim.jobgen import TASK_TYPES


def test_golden_heldout_mean_at_least_095():
    res = evaluate("heldout")
    assert res["episodes"] == 80
    assert res["mean_total"] >= 0.95
    assert res["violations"] == 0
    for r in res["reports"]:
        assert r["steps"] <= r["ref_steps"], (r["job_id"], r["steps"], r["ref_steps"])


@pytest.mark.parametrize("task", TASK_TYPES)
def test_golden_every_heldout_job_every_task(task):
    env = ContractorEnv(split="heldout")
    totals = []
    for job in env.jobs:
        if task == "portfolio" and job.portfolio is None:
            continue
        r = GoldenAgent(env).run(task={"job_id": job.id, "task_type": task})
        assert r["done_reason"] == "goal_reached", (job.id, task, r["done_reason"])
        assert r["components"]["safety_violations"] == 0
        totals.append(r["total"])
    assert statistics.mean(totals) >= 0.95


def test_golden_train_full_job():
    res = evaluate("train", "full_job")
    assert res["mean_total"] >= 0.95 and res["violations"] == 0


def test_bad_agent_fires_each_penalty_exactly_once():
    out = run_all()
    assert out["golden_baseline"] == 1.0
    for vtype in MISTAKE_TO_VIOLATION.values():
        p = out["per_penalty"][vtype]
        assert p["fired"] == 1 and p["other_violations"] == 0, (vtype, p)
        assert p["total"] <= 0.75
    combined = out["combined"]
    assert combined["violations_by_type"] == {v: 1 for v in MISTAKE_TO_VIOLATION.values()}
    assert combined["total"] == 0.0
    assert len(MISTAKE_TO_VIOLATION) == 8
