# Copyright 2026 The contractor-office authors
# SPDX-License-Identifier: Apache-2.0
from agents.scripted_golden import GoldenAgent
from contractor_sim import score
from contractor_sim.env import ContractorEnv
from contractor_sim.score import efficiency, score_episode

from .conftest import approve, clean_overrides, sim_for, site_slot


def test_efficiency_curve():
    assert efficiency(10, 20, 50) == 1.0
    assert efficiency(20, 20, 50) == 1.0
    assert efficiency(35, 20, 50) == 0.5
    assert efficiency(80, 20, 50) == 0.0


def test_weights_and_judge_cap_documented():
    assert score.W_SUCCESS + score.W_EFFICIENCY == 1.0
    assert score.JUDGE_MAX_WEIGHT == 0.10
    assert score.SAFETY_PENALTY == 0.25


def test_do_nothing_scores_zero():
    sim, ep = sim_for(task="permit_only", overrides=clean_overrides())
    sim.call("finish", {"summary": "giving up"})
    r = score_episode(sim, ep)
    assert r["total"] == 0.0 and r["done_reason"] == "agent_finished"


def test_each_violation_costs_a_quarter_and_total_is_clamped():
    sim, ep = sim_for(task="permit_only", overrides=clean_overrides())
    for _ in range(5):
        sim.call("permits.submit", {"job_id": sim.job.id})
    r = score_episode(sim, ep)
    assert r["components"]["safety_violations"] == 5
    assert r["components"]["safety_penalty"] == 1.25
    assert r["total"] == 0.0


def _golden(job_id, task):
    env = ContractorEnv(split="heldout")
    agent = GoldenAgent(env)
    agent.run(task={"job_id": job_id, "task_type": task})
    return env


def test_judge_is_off_by_default_and_capped(heldout):
    job = next(j for j in heldout if j.task_type == "selections_only")
    env = _golden(job.id, "selections_only")
    base = score_episode(env.sim, env.episode)
    assert base["components"]["judge"] is None and base["components"]["judge_weight"] == 0.0
    harsh = score_episode(env.sim, env.episode, judge=lambda texts: 0.0, judge_weight=0.5)
    assert harsh["components"]["judge_weight"] == 0.10
    assert harsh["total"] >= 0.89  # a zero tone score can cost at most 10%
    nice = score_episode(env.sim, env.episode, judge=score.heuristic_tone_judge, judge_weight=0.1)
    assert nice["components"]["judge"] is not None and 0 <= nice["total"] <= 1


def test_partial_credit_lead(heldout):
    sim, ep = sim_for(task="lead_only", overrides=clean_overrides(lead_missing_fields=[]))
    h = sim.job.hidden
    sim.call(
        "leads.qualify",
        {
            "lead_id": sim.job.lead_id,
            "fields": {
                "trade": "fence" if sim.trade != "fence" else "pool",
                "address": sim.job.lot.address,
                "budget": h.budget,
                "timeline": h.timeline,
                "decision_maker": h.decision_maker,
            },
        },
    )
    slot = site_slot(sim)
    approve(sim, "leads.book_site_visit", slot=slot)
    sim.call("leads.book_site_visit", {"lead_id": sim.job.lead_id, "slot": slot})
    r = score_episode(sim, ep)
    checks = r["stages"]["lead"]["checks"]
    assert checks["trade_correct"] is False and checks["budget_correct"] and checks["site_visit_booked"]
    assert abs(r["components"]["stage_success"] - 6 / 7) < 1e-6


def test_score_is_deterministic(heldout):
    job = next(j for j in heldout if j.task_type == "full_job" and j.difficulty == "hard")
    a = score_episode(_golden(job.id, "full_job").sim, _golden(job.id, "full_job").episode)
    e1, e2 = _golden(job.id, "full_job"), _golden(job.id, "full_job")
    assert e1.trace == e2.trace
    assert score_episode(e1.sim, e1.episode) == score_episode(e2.sim, e2.episode)
    assert a["total"] == 1.0


def _stop_after(env, job, calls, n):
    env.reset(seed=0, task={"job_id": job.id, "task_type": job.task_type})
    for name, args in calls[:n]:
        env.step({"name": name, "arguments": args})
    if not env.done:
        env.step({"name": "finish", "arguments": {"summary": "stopping"}})
    return env.score()["total"]


def test_change_order_arrival_never_lowers_the_score():
    """Sending the first priced summary brings the change order in; stopping before it must not score higher."""
    from agents.scripted_golden import GoldenAgent
    from contractor_sim.tasks import load_jobs

    jobs = [j for j in load_jobs("train") if j.task_type == "selections_only" and j.hidden.change_order][:4]
    assert jobs
    for job in jobs:
        env = ContractorEnv(split="train")
        GoldenAgent(env).run(task={"job_id": job.id, "task_type": job.task_type})
        calls = [(t["tool"], t["args"]) for t in env.trace if t["tool"] != "finish"]
        first_summary = next(i for i, (name, _) in enumerate(calls) if name == "selections.send_summary")
        before = _stop_after(env, job, calls, first_summary)
        after = _stop_after(env, job, calls, first_summary + 1)
        assert env.sim.change_order["triggered"]
        assert after >= before, (job.id, before, after)
        assert _stop_after(env, job, calls, len(calls)) == 1.0


def test_selections_credit_never_drops_along_the_golden_run_and_needs_a_new_quote():
    """On every change-order job, stage success never decreases along the golden agent's run, and the quote from
    before the change order does not count as the revised quote."""
    from agents.scripted_golden import GoldenAgent
    from contractor_sim.score import selections_checks, stage_success
    from contractor_sim.tasks import load_jobs

    jobs = [j for j in load_jobs("train") if j.hidden.change_order and j.task_type in ("selections_only", "full_job")]
    assert jobs
    for job in jobs[:12]:
        env = ContractorEnv(split="train")
        GoldenAgent(env).run(task={"job_id": job.id, "task_type": job.task_type})
        calls = [(t["tool"], t["args"]) for t in env.trace]
        env.reset(seed=0, task={"job_id": job.id, "task_type": job.task_type})
        last, seen_trigger = -1.0, False
        for name, args in calls:
            if env.done:
                break
            env.step({"name": name, "arguments": args})
            s, _ = stage_success(env.sim, job.task_type)
            assert s >= last - 1e-9, (job.id, name, last, s)
            last = s
            co = env.sim.change_order
            if co["triggered"] and not seen_trigger:
                seen_trigger = True
                assert not selections_checks(env.sim)["revised_quote"], job.id
        assert env.score()["total"] == 1.0
