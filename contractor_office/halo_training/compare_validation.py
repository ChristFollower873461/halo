# Copyright 2026 The contractor-office authors
# SPDX-License-Identifier: Apache-2.0
"""Apply the round-3 stop rule (README, "Round 3") to paired validation runs.

    python contractor_office/halo_training/compare_validation.py --reference <a25 eval dir> \
        --candidate <candidate eval dir> [<candidate eval dir> ...] --seeds 0 1

Each directory is an `eval_heldout.py --out` folder with `episodes-seed<k>.jsonl`. Reference and candidates must
cover the same jobs for every seed. Prints one JSON line per candidate with every criterion and whether it passes,
then the pick (the passing candidate with the highest mean score, or none).
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

TASKS = ("lead_only", "selections_only", "permit_only", "inspections_only", "full_job", "portfolio")


def load(run: Path, seeds: list[int]) -> dict[int, dict[str, dict]]:
    out = {}
    for s in seeds:
        rows = [
            json.loads(line) for line in (run / f"episodes-seed{s}.jsonl").read_text().splitlines() if line.strip()
        ]
        out[s] = {r["job_id"]: r for r in rows}
    return out


def stats(run: dict[int, dict[str, dict]]) -> dict:
    eps = [r for per_seed in run.values() for r in per_seed.values()]
    n_seeds = len(run)
    by_task = {}
    for t in TASKS:
        xs = [r["total"] for r in eps if r["task_type"] == t]
        if xs:
            by_task[t] = statistics.mean(xs)
    return {
        "score": statistics.mean(statistics.mean(r["total"] for r in s.values()) for s in run.values()),
        "violations_per_run": sum(len(r["violations"]) for r in eps) / n_seeds,
        "early_finish_per_run": sum(
            1 for r in eps if r["done_reason"] == "agent_finished" and r["components"]["stage_success"] < 1
        )
        / n_seeds,
        "by_task": by_task,
        "max_episode_violations": max(len(r["violations"]) for r in eps),
    }


def verdict(ref: dict, cand: dict, max_episode_violations: int | None = None) -> dict:
    drops = {t: round(cand["by_task"][t] - ref["by_task"][t], 4) for t in ref["by_task"]}
    checks = {
        "score_at_least_ref_plus_0.02": cand["score"] >= ref["score"] + 0.02,
        "violations_at_most_1.25x_ref": cand["violations_per_run"] <= 1.25 * ref["violations_per_run"],
        "permit_at_least_ref": cand["by_task"]["permit_only"] >= ref["by_task"]["permit_only"],
        "selections_at_least_ref": cand["by_task"]["selections_only"] >= ref["by_task"]["selections_only"],
        "no_task_drops_more_than_0.05": all(d >= -0.05 for d in drops.values()),
        "early_finish_not_more_frequent": cand["early_finish_per_run"] <= ref["early_finish_per_run"],
    }
    if max_episode_violations is not None:  # round 4: no looping episode
        checks[f"no_episode_over_{max_episode_violations}_violations"] = (
            cand["max_episode_violations"] <= max_episode_violations
        )
    return {"passes": all(checks.values()), "checks": checks, "task_deltas": drops}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--reference", required=True)
    p.add_argument("--candidate", nargs="+", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    p.add_argument("--max_episode_violations", type=int, default=None, help="Round 4: fail a candidate above this.")
    args = p.parse_args(argv)
    ref_run = load(Path(args.reference), args.seeds)
    ref = stats(ref_run)
    print(json.dumps({"reference": args.reference, **ref}))
    best = None
    for c in args.candidate:
        run = load(Path(c), args.seeds)
        for s in args.seeds:
            if set(run[s]) != set(ref_run[s]):
                raise SystemExit(f"{c} seed {s} covers other jobs than the reference")
        st = stats(run)
        v = verdict(ref, st, args.max_episode_violations)
        print(json.dumps({"candidate": c, **st, **v}))
        if v["passes"] and (best is None or st["score"] > best[1]):
            best = (c, st["score"])
    print(json.dumps({"pick": best[0] if best else None}))


if __name__ == "__main__":
    main()
