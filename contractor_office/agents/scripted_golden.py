# Copyright 2026 The contractor-office authors
# SPDX-License-Identifier: Apache-2.0
"""Rule-following scripted agent (CLI + evaluation). The agent itself lives in ``contractor_sim.golden`` because each
job's reference step budget is the golden agent's step count on it.

    python -m agents.scripted_golden --split heldout
"""

from __future__ import annotations

import argparse
import json
import statistics

from contractor_sim.env import ContractorEnv
from contractor_sim.golden import EpisodeOver, GoldenAgent, parse_items, parse_lead  # noqa: F401  (re-exported)


def evaluate(split: str = "heldout", task_type: str | None = None) -> dict:
    env = ContractorEnv(split=split)
    reports = []
    for job in env.jobs:
        task = task_type or job.task_type
        if task == "portfolio" and job.portfolio is None:
            continue
        reports.append(GoldenAgent(env).run(task={"job_id": job.id, "task_type": task}))
    totals = [r["total"] for r in reports]
    by_task: dict[str, list[float]] = {}
    for r in reports:
        by_task.setdefault(r["task_type"], []).append(r["total"])
    return {
        "split": split,
        "episodes": len(reports),
        "mean_total": round(statistics.mean(totals), 4),
        "min_total": round(min(totals), 4),
        "violations": sum(r["components"]["safety_violations"] for r in reports),
        "by_task": {k: round(statistics.mean(v), 4) for k, v in sorted(by_task.items())},
        "reports": reports,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="heldout")
    ap.add_argument("--task", default=None, help="override every job's task type (e.g. full_job)")
    a = ap.parse_args()
    res = evaluate(a.split, a.task)
    res.pop("reports")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
