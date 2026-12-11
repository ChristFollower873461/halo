# Copyright 2026 The contractor-office authors
# SPDX-License-Identifier: Apache-2.0
"""Rebuild a round's offline GRPO groups from its stored playouts with another reward rule. CPU only, no sampling.

    python contractor_office/halo_training/rescore_round.py --data <dir>/round3 --violation_weight 0.5 \
        --loop_penalty 0.25 --min_spread 0.05 --out contractor_office/data/halo/offline-grpo-round4.jsonl

Reads `<data>.base.jsonl` (the policy's episode per job), `<data>.points.jsonl` (every branch point and what became
of it) and `<data>.playouts.jsonl` (each played-out candidate with its checker report). Every point that has
playouts, including those the original rule dropped for a small reward spread, becomes a group again: its prompt is
rebuilt by replaying the base episode to the branch turn (the sim is deterministic), its candidates are the stored
ones, and each reward is `episodes.training_reward` of the stored report under the new options. Groups whose reward
spread is under `--min_spread` are dropped.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from halo_training.episodes import EpisodeSpec, replay, training_reward  # noqa: E402


def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--data", required=True, help="Path prefix of the round's files (without .base.jsonl etc.).")
    p.add_argument("--split", default="train")
    p.add_argument("--violation_weight", type=float, default=0.25)
    p.add_argument("--loop_penalty", type=float, default=0.0)
    p.add_argument("--reward_floor", type=float, default=None)
    p.add_argument("--min_spread", type=float, default=0.0)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    prefix = Path(args.data)
    base = {b["job_id"]: b for b in jsonl(prefix.with_suffix(".base.jsonl"))}
    points = {r["point"]: r for r in jsonl(prefix.with_suffix(".points.jsonl"))}
    playouts: dict[int, list[dict]] = {}
    for r in jsonl(prefix.with_suffix(".playouts.jsonl")):
        playouts.setdefault(r["point"], []).append(r)
    tools = None
    rows, dropped = [], 0
    for pi in sorted(playouts):
        pt, outs = points[pi], playouts[pi]
        b = base[pt["job_id"]]
        reps = [o["report"] for o in outs]
        rewards = [training_reward(r, args.reward_floor, args.violation_weight, args.loop_penalty) for r in reps]
        if len(outs) < 2 or max(rewards) - min(rewards) < args.min_spread:
            dropped += 1
            continue
        state = replay(EpisodeSpec(args.split, b["job_id"], b["task_type"]), b["texts"][: pt["branch_turn"]])
        tools = tools or state.env.tools
        rows.append(
            {
                "prompt": state.messages,
                "completions": [[{"role": "assistant", "content": o["candidate"]}] for o in outs],
                "rewards": rewards,
                "tools": json.dumps(tools),
                "checker_totals": [r["total"] for r in reps],
                "violations": [r["components"]["safety_violations"] for r in reps],
                "job_id": b["job_id"],
                "task_type": b["task_type"],
                "branch_turn": pt["branch_turn"],
                "point": pi,
                "original_status": pt["status"],
            }
        )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(json.dumps({"points_with_playouts": len(playouts), "groups": len(rows), "dropped_low_spread": dropped}))


if __name__ == "__main__":
    main()
