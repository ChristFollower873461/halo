# Copyright 2026 The contractor-office authors
# SPDX-License-Identifier: Apache-2.0
"""Mix rescored earlier-round groups into a new offline GRPO training set, capped at a fraction of the result.

    python contractor_office/halo_training/replay_groups.py --new <round3.jsonl> \
        --old <round1.jsonl>:<round1.playouts.jsonl> <round2.jsonl>:<round2.playouts.jsonl> \
        --job_ids_file contractor_office/data/splits/round3-generation.txt --reward_floor -0.5 --min_spread 0.05 \
        --max_fraction 0.25 --seed 3456 --out contractor_office/data/halo/offline-grpo-round3.jsonl

An old group is rescored from its stored playout reports (the checker's components; nothing is sampled again) with
the new round's reward rule, deduplicated by parsed tool call like the new groups, and kept only when its job is in
`--job_ids_file`, it has at least two distinct candidates and its reward spread reaches `--min_spread`. A random
sample of the kept groups (fixed by `--seed`) fills at most `--max_fraction` of the output; the new groups are all
kept. Each row gets a `source` column.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from halo_training.episodes import call_key, read_job_ids, training_reward  # noqa: E402


def rescore(groups_path: Path, playouts_path: Path, jobs: set[str], floor: float | None, min_spread: float):
    reports = {}
    for line in playouts_path.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            reports[(r["point"], r["candidate"])] = r["report"]
    kept = []
    for line in groups_path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row["job_id"] not in jobs:
            continue
        distinct: dict[tuple, str] = {}
        for c in row["completions"]:
            distinct.setdefault(call_key(c[0]["content"]), c[0]["content"])
        texts = list(distinct.values())
        if len(texts) < 2:
            continue
        reps = [reports[(row["point"], t)] for t in texts]
        rewards = [training_reward(r, floor) for r in reps]
        if max(rewards) - min(rewards) < min_spread:
            continue
        kept.append(
            {
                **row,
                "completions": [[{"role": "assistant", "content": t}] for t in texts],
                "rewards": rewards,
                "checker_totals": [r["total"] for r in reps],
                "violations": [r["components"]["safety_violations"] for r in reps],
                "source": groups_path.stem,
            }
        )
    return kept


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--new", required=True)
    p.add_argument("--old", nargs="*", default=[], help="<groups.jsonl>:<playouts.jsonl> pairs")
    p.add_argument("--job_ids_file", required=True)
    p.add_argument("--reward_floor", type=float, default=None)
    p.add_argument("--min_spread", type=float, default=0.0)
    p.add_argument("--max_fraction", type=float, default=0.25)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    new = [{**json.loads(line), "source": "new"} for line in Path(args.new).read_text().splitlines() if line.strip()]
    jobs = set(read_job_ids(args.job_ids_file))
    old = []
    for pair in args.old:
        groups, playouts = pair.split(":")
        old += rescore(Path(groups), Path(playouts), jobs, args.reward_floor, args.min_spread)
    cap = int(len(new) * args.max_fraction / (1 - args.max_fraction)) if args.max_fraction < 1 else len(old)
    rng = random.Random(args.seed)
    replay = rng.sample(old, min(cap, len(old)))
    rows = new + replay
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(json.dumps({"new": len(new), "old_eligible": len(old), "replay": len(replay), "total": len(rows)}))


if __name__ == "__main__":
    main()
