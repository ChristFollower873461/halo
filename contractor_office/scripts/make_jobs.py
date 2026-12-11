# Copyright 2026 The contractor-office authors
# SPDX-License-Identifier: Apache-2.0
"""Generate the job sets.

    python scripts/make_jobs.py --n 400 --seed 11

writes data/jobs/train.jsonl (320) and data/jobs/heldout.jsonl (80), stratified over
78 trade x county x difficulty cells (36 v1 + 42 v2 pool cells) and the 6 task types (incl. portfolio).
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from contractor_sim.jobgen import generate  # noqa: E402
from contractor_sim.tasks import JOBS_DIR, save_jobs  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out", type=Path, default=JOBS_DIR)
    a = ap.parse_args()
    train, held = generate(a.n, a.seed)
    save_jobs(train, a.out / "train.jsonl")
    save_jobs(held, a.out / "heldout.jsonl")
    for name, jobs in (("train", train), ("heldout", held)):
        print(f"{name}: {len(jobs)} jobs")
        print("  trade     ", dict(Counter(j.trade for j in jobs)))
        print("  county    ", dict(Counter(j.county for j in jobs)))
        print("  difficulty", dict(Counter(j.difficulty for j in jobs)))
        print("  task_type ", dict(Counter(j.task_type for j in jobs)))


if __name__ == "__main__":
    main()
