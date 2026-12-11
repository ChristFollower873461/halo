# Copyright 2026 The contractor-office authors
# SPDX-License-Identifier: Apache-2.0
"""Shared fixtures and helpers."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from contractor_sim.jobgen import make_job  # noqa: E402
from contractor_sim.tasks import load_jobs, make_episode  # noqa: E402


@pytest.fixture(scope="session")
def heldout():
    return load_jobs("heldout")


@pytest.fixture(scope="session")
def train():
    return load_jobs("train")


def sim_for(trade="pool", county="alachua", difficulty="easy", task="full_job", overrides=None, index=500):
    job = make_job(index, trade, county, difficulty, task, seed=7, split="test", overrides=overrides)
    ep = make_episode(job, task)
    return ep.new_sim(), ep


def clean_overrides(**hidden):
    base = {
        "doc_status": {},
        "reviewer_flags": {},
        "inspection_script": {},
        "missing_inspection_type": None,
        "change_order": None,
        "portal_wrong_account": False,
        "hoa_resubmission": False,
    }
    base.update(hidden)
    return {"hidden": base}


def approve(sim, action, summary="doing the official step now", slot=None):
    if slot is not None:
        summary = f"{summary} on {slot}"
    r = sim.call("owner.request_approval", {"job_id": sim.job.id, "action": action, "summary": summary})["result"]
    assert r["decision"] == "approved", r
    return r


def weekday_slot(sim):
    """First weekday slot in this job's next open inspection slots (the owner refuses weekends)."""
    from contractor_sim.engine import is_weekend, slot_date

    return next(s for s in sim.slots_for() if not is_weekend(slot_date(s)))


def site_slot(sim):
    """A weekday site-visit slot this customer can make."""
    from contractor_sim.engine import is_weekend, slot_date
    from contractor_sim.tools.leads import fits

    return next(s for s in sim.site_visit_slots if not is_weekend(slot_date(s)) and fits(sim, s))


def to_inspections(sim):
    """Drive a permit_only/full_job sim to an issued permit using the public tools (clean jobs)."""
    req = sim.call(
        "permits.requirements", {"county": sim.county, "trade": sim.trade, "value": sim.value, "job_id": sim.job.id}
    )["result"]
    docs = {d["doc_type"]: d["doc_id"] for d in sim.call("docs.list", {"job_id": sim.job.id})["result"]["docs"]}
    for d in req["documents"]:
        if d["applies"]:
            sim.call(
                "permits.attach", {"job_id": sim.job.id, "doc_id": docs[d["doc_type"]], "doc_type": d["doc_type"]}
            )
    approve(sim, "permits.submit")
    return sim.call("permits.submit", {"job_id": sim.job.id})["result"]
