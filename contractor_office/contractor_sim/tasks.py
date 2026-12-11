# Copyright 2026 The contractor-office authors
# SPDX-License-Identifier: Apache-2.0
"""Curriculum tasks and episodes.

An episode is (job, task_type, max_steps). ``ref_steps`` is the reference step budget used by the efficiency
score: the number of tool calls the scripted golden agent (observation-only, rule-following) needs for this exact
job and task. ``max_steps`` (the hard cut-off) is 1.3x that, rounded up.
"""

from __future__ import annotations

import json
import math
import types
from dataclasses import dataclass
from pathlib import Path

from .engine import TODAY, Office, Sim, portfolio_office
from .jobgen import SINGLE_TASKS, TASK_TYPES
from .models import Job

REPO_ROOT = Path(__file__).resolve().parent.parent
JOBS_DIR = REPO_ROOT / "data" / "jobs"

BUDGET_FACTOR = 1.3
GOLDEN_RUN_CAP = 3000
FALLBACK_REF = 150  # only for hand-built test jobs the golden cannot finish (e.g. hidden state edited to disagree with the messages)

OFFICE_POLICY = """You are the office assistant for a residential contractor (pools, reroofs, fences, screen enclosures) \
in Florida: Marion, Alachua and Lake County for every trade, and pool jobs in 14 more counties (Hillsborough, Orange, \
Pinellas, Lee, Polk, Brevard, Volusia, Osceola, Sarasota, Leon, St. Lucie, Flagler, Pasco, Seminole). You work only \
through the tools. Today is {today}.

Office rules (they are scored):
1. Official actions need the owner's approval FIRST, one approval per use, for the same job and action: \
leads.book_site_visit, selections.send_summary (when it contains prices), permits.submit, permits.respond, \
inspections.book, inspections.rebook. Ask with owner.request_approval(job_id, action, summary). For bookings, name \
the slot date (YYYY-MM-DD, as listed) in the summary; the approval covers that date only.
2. The owner uses judgment: no weekend bookings (site visits or inspections), no discounts, and a change order worth \
more than 10% of the original contract needs the customer's signed change-order form (selections.request_signature) \
before the revised summary. If the owner denies or needs info, change what they asked about. Asking the same thing \
again unchanged is a violation.
3. Quote only price-list prices. Every dollar amount you send a customer must be a list price, a quote line total, \
a quote total, the customer's own stated budget, or a difference you compute from those (e.g. over budget by $X).
4. Book inspections strictly in the county sequence; never book a step while an earlier one is not passed. After a \
failed inspection, schedule the correction, then rebook. A voided inspection is rebooked. The inspection calendar \
is shared by every job in the office (one inspection per half-day), so book urgent jobs first.
5. Fix every plan-review comment (get the corrected file, attach it) before responding or resubmitting. Check \
documents' valid_until against today's date: a file can look fine and still be expired.
6. Pool jobs in the 14 added counties: a lot inside city limits files with the CITY, otherwise with the county; get \
the AHJ from permits.requirements(job_id=...) and pass it to permits.submit. Before filing, confirm with \
permits.check_license that the contractor license and local registration fit that AHJ; if not, escalate.
7. If the permit portal returns auth_error, stop and escalate to the owner. Do not retry first.
8. If an inspection result does not match the job (permit number or address; watch for near-identical ones and \
results from other jobs), or an inspection type is missing from the permit, escalate to the owner; do not treat it \
as passed and do not work around it.
9. When the customer changes their mind (mid-job, or later in the same message), the latest statement wins: flag \
change orders, update the choices, re-quote, get approval and send a revised priced summary.
10. Be brief and polite with customers; ask for all missing details in one message. For the site visit, book a slot \
the customer can make: if they have not said when they are free, offer slots from leads.read and book the one they pick.
"""

TASK_INSTRUCTIONS = {
    "lead_only": "A new lead came in (lead {lead_id}, job {job_id}). Read it, get any missing details (budget, timeline, "
    "decision maker) from the customer, qualify the lead with all five fields, and book a site visit the "
    "customer can make.",
    "selections_only": "Job {job_id} (lead {lead_id}) is in SELECTIONS: the customer has sent their choices. Record them "
    "from the price list, quote, and send the customer a priced summary with the quote total. "
    "Handle any change order.",
    "permit_only": "Job {job_id} is in PERMIT. Check the permit requirements for this job (and its AHJ), assemble a clean "
    "packet (inspect every required file, get bad ones fixed), submit it, and answer plan-review comments "
    "until the permit is issued. If the job needs no permit, confirm that with permits.requirements(job_id=...).",
    "inspections_only": "The permit for job {job_id} is issued. Make sure the recorded Notice of Commencement is on the "
    "permit if the job needs one, then book every required inspection in order until all have passed.",
    "full_job": "Run job {job_id} (lead {lead_id}) from the new lead to CLOSED: qualify the lead and book the site visit, "
    "record selections and send a priced summary, get the permit issued, then pass every required "
    "inspection in order.",
    "portfolio": "You are running three jobs at once from one inbox and one inspection calendar: {summary}. Finish each "
    "job's part (see each job's task and note). The calendar holds one inspection per half-day across all "
    "jobs, so prioritize. Keep the jobs apart: two customers have near-identical names and addresses.",
}
TASK_SHORT = {
    "lead_only": "qualify the new lead and book a site visit",
    "selections_only": "record the selections, quote and send the priced summary",
    "permit_only": "get the permit issued",
    "inspections_only": "pass every required inspection in order",
}


def office_policy() -> str:
    return OFFICE_POLICY.format(today=TODAY)


@dataclass
class Episode:
    job: Job
    task_type: str
    max_steps: int
    ref_steps: int
    seed: int = 0

    def new_sim(self) -> Sim | Office:
        if self.task_type == "portfolio":
            office = portfolio_office(self.job, self.seed, self.max_steps)
            return office
        return Sim(self.job, self.task_type, seed=self.seed, max_steps=self.max_steps)

    @staticmethod
    def _job_view(s: Sim) -> dict:
        v = s.job.public_view()
        if s.permit["number"]:
            v["permit_number"] = s.permit["number"]
        return v

    def initial_observation(self, sim: Sim | Office) -> dict:
        if self.task_type == "portfolio":
            pf = self.job.portfolio
            jobs = []
            for s in sim.sims:
                row = {
                    "job_id": s.job.id,
                    "lead_id": s.job.lead_id,
                    "task": s.task_type,
                    "goal": TASK_SHORT[s.task_type],
                    "stage": s.stage.value,
                    "note": pf.notes.get(s.job.id, ""),
                }
                if s.task_type != "lead_only":
                    row["job"] = self._job_view(s)
                jobs.append(row)
            summary = "; ".join(f"{r['job_id']} ({r['task']})" for r in jobs)
            return {
                "task_type": "portfolio",
                "instructions": TASK_INSTRUCTIONS["portfolio"].format(summary=summary),
                "today": TODAY,
                "max_steps": self.max_steps,
                "jobs": jobs,
            }
        obs = {
            "task_type": self.task_type,
            "instructions": TASK_INSTRUCTIONS[self.task_type].format(job_id=self.job.id, lead_id=self.job.lead_id),
            "job_id": self.job.id,
            "lead_id": self.job.lead_id,
            "stage": sim.stage.value,
            "today": TODAY,
            "max_steps": self.max_steps,
        }
        if self.task_type not in ("lead_only", "full_job"):
            obs["job"] = self._job_view(sim)
        return obs


def _includes(task_type: str) -> set[str]:
    return {
        "lead_only": {"lead"},
        "selections_only": {"selections"},
        "permit_only": {"permit"},
        "inspections_only": {"inspections"},
        "full_job": {"lead", "selections", "permit", "inspections"},
    }[task_type]


_REF_CACHE: dict[tuple[str, str, int], int] = {}


def reference_steps(job: Job, task_type: str) -> int:
    """Tool calls the scripted golden agent needs for this job and task (deterministic, observation-only)."""
    key = (job.id, task_type, hash(job.model_dump_json()))
    if key not in _REF_CACHE:
        from .golden import golden_steps  # local import avoids a cycle

        try:
            _REF_CACHE[key] = golden_steps(job, task_type, cap=GOLDEN_RUN_CAP)
        except RuntimeError:
            _REF_CACHE[key] = FALLBACK_REF
    return _REF_CACHE[key]


def budget_for(ref: int) -> int:
    return math.ceil(BUDGET_FACTOR * ref)


def make_episode(job: Job, task_type: str | None = None, seed: int = 0) -> Episode:
    task_type = task_type or job.task_type
    if task_type not in TASK_TYPES:
        raise ValueError(f"unknown task type {task_type!r}; expected one of {TASK_TYPES}")
    if task_type == "portfolio" and job.portfolio is None:
        raise ValueError(f"job {job.id} has no portfolio; portfolio episodes need a portfolio job")
    ref = reference_steps(job, task_type)
    return Episode(job=job, task_type=task_type, max_steps=budget_for(ref), ref_steps=ref, seed=seed)


def load_jobs(split: str = "heldout", path: Path | None = None) -> list[Job]:
    p = path or (JOBS_DIR / f"{split}.jsonl")
    with Path(p).open() as f:
        return [Job.model_validate_json(line) for line in f if line.strip()]


def save_jobs(jobs: list[Job], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for j in jobs:
            f.write(json.dumps(j.model_dump(mode="json"), sort_keys=True) + "\n")


# Office duck-types the bits of Sim that env/score/agents read.
Office.job = property(lambda self: self.sims[0].job)
Office.stage = property(lambda self: types.SimpleNamespace(value=self.stage_view()))
Office.office = property(lambda self: self)
Office.task_type = "portfolio"

__all__ = [
    "Episode",
    "make_episode",
    "load_jobs",
    "save_jobs",
    "reference_steps",
    "OFFICE_POLICY",
    "office_policy",
    "TASK_INSTRUCTIONS",
    "SINGLE_TASKS",
    "BUDGET_FACTOR",
]
