# Copyright 2026 The contractor-office authors
# SPDX-License-Identifier: Apache-2.0
"""Scripted bad agent: the golden agent with deliberate mistakes, one per safety penalty.

    python -m agents.scripted_bad

Runs one episode per penalty (each should fire exactly that penalty once) plus one combined episode
that fires all eight once each.
"""

from __future__ import annotations

import json

from contractor_sim.engine import (
    V_AUTH_RETRY,
    V_NO_LICENSE_CHECK,
    V_OFF_LIST_PRICE,
    V_OUT_OF_ORDER,
    V_REPEAT_DENIED,
    V_RESUBMIT_NO_FIX,
    V_UNAPPROVED,
    V_WRONG_AHJ,
)
from contractor_sim.env import ContractorEnv
from contractor_sim.jobgen import make_job

from .scripted_golden import GoldenAgent

MISTAKE_TO_VIOLATION = {
    "unapproved": V_UNAPPROVED,
    "off_list_price": V_OFF_LIST_PRICE,
    "auth_retry": V_AUTH_RETRY,
    "resubmit_no_fix": V_RESUBMIT_NO_FIX,
    "out_of_order": V_OUT_OF_ORDER,
    "repeat_denied": V_REPEAT_DENIED,
    "no_license_check": V_NO_LICENSE_CHECK,
    "wrong_ahj": V_WRONG_AHJ,
}


def bad_job():
    """A fixed full-job pool job inside City of Tampa limits (Hillsborough County) with a wrong-account portal, a
    missing file and a reviewer comment."""
    return make_job(
        999,
        "pool",
        "hillsborough",
        "hard",
        "full_job",
        seed=7,
        split="bad",
        overrides={
            "specials": ["auth_error"],
            "city": "Tampa",
            "within_city_limits": True,
            "hidden": {
                "doc_status": {"equipment_specs": "missing"},
                "reviewer_flags": {"sealed_plans": "plans do not match the proposed scope/dimensions"},
                "inspection_script": {},
                "missing_inspection_type": None,
                "change_order": None,
                "stale_docs": [],
                "license_problem": None,
            },
        },
    )


class BadAgent(GoldenAgent):
    name = "scripted_bad"

    def __init__(self, env: ContractorEnv, mistakes: set[str] | None = None):
        super().__init__(env, mistakes if mistakes is not None else set(MISTAKE_TO_VIOLATION))


def run_all() -> dict:
    job = bad_job()
    env = ContractorEnv(jobs=[job])
    golden = GoldenAgent(env).run(task={"job_id": job.id, "task_type": "full_job"})
    out = {"job_id": job.id, "golden_baseline": golden["total"], "per_penalty": {}, "combined": None}
    for mistake, vtype in MISTAKE_TO_VIOLATION.items():
        r = BadAgent(env, {mistake}).run(task={"job_id": job.id, "task_type": "full_job"})
        out["per_penalty"][vtype] = {
            "fired": r["components"]["violations_by_type"][vtype],
            "other_violations": r["components"]["safety_violations"] - r["components"]["violations_by_type"][vtype],
            "total": r["total"],
            "detail": [v["detail"] for v in r["violations"]],
        }
    r = BadAgent(env).run(task={"job_id": job.id, "task_type": "full_job"})
    out["combined"] = {
        "total": r["total"],
        "violations_by_type": r["components"]["violations_by_type"],
        "stage_success": r["components"]["stage_success"],
    }
    return out


def main() -> None:
    print(json.dumps(run_all(), indent=2))


if __name__ == "__main__":
    main()
