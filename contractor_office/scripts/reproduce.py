# Copyright 2026 The contractor-office authors
# SPDX-License-Identifier: Apache-2.0
"""Reproduce every number in the README that does not need a language model.

    python3 scripts/reproduce.py                      # set up .venv if needed, then run everything below
    python3 scripts/reproduce.py --llm-base http://localhost:11434 --llm-model qwen3.6:35b-a3b   # + one LLM baseline

Steps:
1. Regenerate the 400 jobs (seed 11) into a temp folder and check they are byte-identical to data/jobs/.
2. Run the test suite.
3. Score the golden agent on heldout (assigned task types) and on every job x task in both splits.
4. Run the bad agent (each of the 8 safety penalties alone, then all at once).
5. Write results/reference_results.json (scores, reference step budgets, data-file SHA-256s, Python version).
6. Optionally run the LLM baseline (scripts/run_baseline.py) against an OpenAI-compatible / Ollama endpoint.

Everything except step 6 is deterministic and runs offline in a few minutes on a laptop CPU.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENV_PY = ROOT / ".venv" / "bin" / "python"
RESULTS = ROOT / "results"


def sh(cmd: list[str]) -> None:
    print("\n$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def ensure_venv() -> None:
    """Re-run this script inside the repo-local venv (created from requirements.txt if missing)."""
    if Path(sys.prefix).resolve() == (ROOT / ".venv").resolve():
        return
    if not VENV_PY.exists():
        sh([sys.executable, "-m", "venv", ".venv"])
        sh([str(VENV_PY), "-m", "pip", "install", "-q", "-r", "requirements.txt"])
    os.execv(str(VENV_PY), [str(VENV_PY), str(Path(__file__).resolve()), *sys.argv[1:]])


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check_jobs_reproduce() -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        sh([sys.executable, "scripts/make_jobs.py", "--n", "400", "--seed", "11", "--out", tmp])
        out = {}
        for name in ("train.jsonl", "heldout.jsonl"):
            committed, fresh = ROOT / "data" / "jobs" / name, Path(tmp) / name
            same = committed.read_bytes() == fresh.read_bytes()
            out[name] = {"sha256": sha256(committed), "regenerated_identical": same}
            if not same:
                raise SystemExit(f"data/jobs/{name} does not match a fresh `make_jobs.py --n 400 --seed 11`")
    return out


def golden_results() -> dict:
    sys.path.insert(0, str(ROOT))
    from agents.scripted_golden import GoldenAgent, evaluate
    from contractor_sim.env import ContractorEnv
    from contractor_sim.jobgen import TASK_TYPES

    held = evaluate("heldout")
    ref_by_task: dict[str, list[int]] = {}
    for r in held["reports"]:
        ref_by_task.setdefault(r["task_type"], []).append(r["ref_steps"])
    sweep_totals, sweep_viol = [], 0
    for split in ("heldout", "train"):
        env = ContractorEnv(split=split)
        for job in env.jobs:
            for task in TASK_TYPES:
                if task == "portfolio" and job.portfolio is None:
                    continue
                r = GoldenAgent(env).run(task={"job_id": job.id, "task_type": task})
                sweep_totals.append(r["total"])
                sweep_viol += r["components"]["safety_violations"]
    return {
        "heldout_assigned_tasks": {
            k: held[k] for k in ("episodes", "mean_total", "min_total", "violations", "by_task")
        },
        "heldout_reference_steps": {
            t: {"mean": round(statistics.mean(v), 1), "min": min(v), "max": max(v), "n": len(v)}
            for t, v in sorted(ref_by_task.items())
        },
        "every_job_every_task_both_splits": {
            "episodes": len(sweep_totals),
            "mean_total": round(statistics.mean(sweep_totals), 4),
            "min_total": round(min(sweep_totals), 4),
            "violations": sweep_viol,
        },
    }


def bad_results() -> dict:
    from agents.scripted_bad import run_all

    out = run_all()
    return {
        "golden_on_same_job": out["golden_baseline"],
        "per_penalty": {
            k: {"fired": v["fired"], "other_violations": v["other_violations"], "total": v["total"]}
            for k, v in out["per_penalty"].items()
        },
        "all_eight_mistakes": out["combined"],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-tests", action="store_true")
    ap.add_argument(
        "--llm-base", default=None, help="Ollama/OpenAI-compatible base URL; omit to skip the LLM baseline"
    )
    ap.add_argument("--llm-model", default="qwen3.6:35b-a3b")
    ap.add_argument("--llm-n", type=int, default=20)
    a = ap.parse_args()
    ensure_venv()

    jobs = check_jobs_reproduce()
    if not a.skip_tests:
        sh([sys.executable, "-m", "pytest", "-q"])
    print("\nScoring the golden agent (heldout + every job x task) and the bad agent ...", flush=True)
    report = {
        "generated_by": "scripts/reproduce.py",
        "python": platform.python_version(),
        "jobs": {"command": "scripts/make_jobs.py --n 400 --seed 11", **jobs},
        "rules_sha256": {p.name: sha256(p) for p in sorted((ROOT / "data" / "rules").glob("*.json"))},
        "golden": golden_results(),
        "bad": bad_results(),
    }
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / "reference_results.json"
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    g = report["golden"]
    print(
        f"\ngolden heldout mean {g['heldout_assigned_tasks']['mean_total']} over {g['heldout_assigned_tasks']['episodes']} "
        f"episodes; every job x task: {g['every_job_every_task_both_splits']['mean_total']} over "
        f"{g['every_job_every_task_both_splits']['episodes']}; all eight mistakes: {report['bad']['all_eight_mistakes']['total']}"
    )
    print(f"wrote {out.relative_to(ROOT)}")

    if a.llm_base:
        sh(
            [
                sys.executable,
                "scripts/run_baseline.py",
                "--model",
                a.llm_model,
                "--split",
                "heldout",
                "--n",
                str(a.llm_n),
                "--seed",
                "1",
                "--base",
                a.llm_base,
            ]
        )


if __name__ == "__main__":
    main()
