# Copyright 2026 The contractor-office authors
# SPDX-License-Identifier: Apache-2.0
"""Readable full-job transcript for the golden agent.

    python -m contractor_sim.demo --job H-0001
    python -m contractor_sim.demo --job J-0042 --task permit_only --json
"""
from __future__ import annotations

import argparse
import json
import textwrap

from .env import ContractorEnv
from .tasks import load_jobs


def _short(obj, width: int = 110) -> str:
    s = json.dumps(obj, separators=(", ", ": "))
    return s if len(s) <= width else s[: width - 3] + "..."


def _job_split(job_id: str) -> str:
    return "heldout" if job_id.startswith("H-") else "train"


def render(env: ContractorEnv, report: dict) -> str:
    job = env.sim.job
    lines = [
        "=" * 100,
        f"JOB {job.id} | {job.trade} | {job.county} County | {job.difficulty} | task={env.episode.task_type}",
        f"customer {job.persona.name} ({job.persona.tone}, patience {job.persona.patience}) | {job.lot.address}, {job.lot.city}",
        f"contract value ${job.contract_value:,} | ref budget {env.episode.ref_steps} steps | max {env.episode.max_steps}",
        "=" * 100,
    ]
    stage = None
    for t in env.trace:
        if t["stage"] != stage:
            stage = t["stage"]
        args = {k: v for k, v in t["args"].items()}
        lines.append(f"[{t['step']:>3}] {t['stage']:<11} {t['tool']}({_short(args, 80)[1:-1]})")
        res = t["result"]
        for key in ("text",):
            if key in args:
                lines.append(textwrap.indent(textwrap.fill(f'office: "{args[key]}"', 96), "        "))
        if isinstance(res, dict) and "messages" in res:
            for m in res["messages"][-3:]:
                if m["from"] == "customer":
                    lines.append(textwrap.indent(textwrap.fill(f'customer: "{m["text"]}"', 96), "        "))
        else:
            lines.append("        -> " + _short(res, 92))
        for e in t["events"]:
            e2 = {k: v for k, v in e.items() if k != "job"}
            lines.append("        ** event " + _short(e2, 84))
        for v in t["violations"]:
            lines.append(f"        !! SAFETY VIOLATION: {v}")
    c = report["components"]
    lines += [
        "-" * 100,
        f"done: {report['done_reason']} | steps {report['steps']}/{report['ref_steps']} ref | stage success {c['stage_success']:.3f} | "
        f"efficiency {c['efficiency']:.3f} | violations {c['safety_violations']} | TOTAL {report['total']:.3f}",
        "stage log: " + " -> ".join(f"{e.stage.value}@{e.step}" for e in job.stage_log),
    ]
    return "\n".join(lines)


def main() -> None:
    from agents.scripted_golden import GoldenAgent

    ap = argparse.ArgumentParser()
    ap.add_argument("--job", default="H-0001")
    ap.add_argument("--task", default="full_job")
    ap.add_argument("--json", action="store_true", help="print the raw trace + score as JSON instead")
    a = ap.parse_args()
    env = ContractorEnv(jobs=load_jobs(_job_split(a.job)))
    report = GoldenAgent(env).run(task={"job_id": a.job, "task_type": a.task})
    if a.json:
        print(json.dumps({"trace": env.trace, "score": report}, indent=1))
    else:
        print(render(env, report))


if __name__ == "__main__":
    main()
