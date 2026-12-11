# Copyright 2026 The contractor-office authors
# SPDX-License-Identifier: Apache-2.0
"""One command: set up the repo-local venv (if needed), run the tests, score the golden and bad agents,
and print a demo transcript.

    python3 scripts/run_all.py            # everything
    python3 scripts/run_all.py --no-demo
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENV_PY = ROOT / ".venv" / "bin" / "python"


def run(cmd: list[str]) -> None:
    print("\n$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-demo", action="store_true")
    ap.add_argument("--job", default="H-0029")
    a = ap.parse_args()
    if not VENV_PY.exists():
        run([sys.executable, "-m", "venv", ".venv"])
        run([str(VENV_PY), "-m", "pip", "install", "-q", "-r", "requirements.txt"])
    py = str(VENV_PY)
    run([py, "scripts/make_jobs.py", "--n", "400", "--seed", "11"])
    run([py, "-m", "pytest"])
    run([py, "-m", "agents.scripted_golden", "--split", "heldout"])
    run([py, "-m", "agents.scripted_bad"])
    if not a.no_demo:
        run([py, "-m", "contractor_sim.demo", "--job", a.job])


if __name__ == "__main__":
    main()
