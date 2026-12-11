# Copyright 2026 The contractor-office authors
# SPDX-License-Identifier: Apache-2.0
"""inspections: the office's shared inspection calendar, county results, reinspections."""

from __future__ import annotations

from .. import rules
from ..engine import V_OUT_OF_ORDER
from ..models import COUNTIES, TRADES
from . import tool

S = {"type": "string"}


def _pre(sim, job_id: str, insp_type: str) -> tuple[dict | None, dict | None]:
    if not sim.is_job(job_id):
        return None, {"error": "not_found", "detail": f"no job {job_id!r}"}
    if sim.permit["status"] != "issued":
        return None, {"error": "no_permit", "detail": "inspections can be scheduled only on an issued permit"}
    st = sim.insp.get(insp_type)
    if st is None:
        full = [s.code for s in rules.inspection_sequence(sim.county, sim.trade)]
        if insp_type in full:
            return None, {
                "error": "not_applicable",
                "detail": f"{insp_type} does not apply to this job (condition not met)",
            }
        return None, {
            "error": "unknown_inspection",
            "detail": f"{insp_type!r} is not an inspection type for this permit",
        }
    if sim.missing_type == insp_type:
        sim.missing_type_seen = True
        r = rules.MISSING_TYPE_REASON
        return None, {"error": "inspection_type_not_on_permit", "detail": r.text, "source": r.source}
    return st, None


def _slot(sim, slot: str) -> str | None:
    """The calendar slot matching ``slot`` if it is open and after this job's latest booked inspection."""
    i = sim.calendar.index(slot)
    if i is None or i <= sim.last_insp_idx or not sim.calendar.is_open(slot):
        return None
    return sim.calendar.slots[i]


@tool(
    "inspections.sequence",
    "Required inspection order for a county and trade (each step has a code, condition, source and confidence). "
    "Pass job_id to see which steps apply to that job and their status.",
    {
        "county": {"type": "string", "enum": list(COUNTIES)},
        "trade": {"type": "string", "enum": list(TRADES)},
        "job_id": S,
    },
    ["county", "trade"],
)
def sequence(sim, county: str, trade: str, job_id: str | None = None) -> dict:
    steps = [s.to_dict() for s in rules.inspection_sequence(county, trade)]
    out = {
        "county": county,
        "trade": trade,
        "steps": steps,
        "rule": "Book strictly in order; never book a step while an earlier applicable step is not passed.",
    }
    if job_id and sim.is_job(job_id) and county == sim.county and trade == sim.trade:
        applicable = {s.code for s in sim.steps}
        for s in steps:
            s["applies"] = s["code"] in applicable
            if s["applies"]:
                s["status"] = sim.insp[s["code"]]["status"]
        if not sim.permit_required:
            out["job_note"] = "no permit required for this job, so no inspections"
    return out


@tool(
    "inspections.slots",
    "Next three open inspection slots for this job on the office calendar (one inspection per half-day across all "
    "jobs; slots come after the job's latest booked inspection). Pass after=YYYY-MM-DD to list slots from that day on.",
    {"job_id": S, "insp_type": S, "after": S},
    ["job_id", "insp_type"],
)
def slots(sim, job_id: str, insp_type: str, after: str | None = None) -> dict:
    st, err = _pre(sim, job_id, insp_type)
    if err:
        return err
    start = sim.last_insp_idx
    if after:
        idx = next((i for i, s in enumerate(sim.calendar.slots) if s[:10] >= after[:10]), None)
        if idx is None:
            return {"error": "bad_arguments", "detail": "after must be a date (YYYY-MM-DD) within the calendar"}
        start = max(start, idx - 1)
    return {"insp_type": insp_type, "slots": sim.calendar.open_after(start, 3)}


def _noc_on_file(sim) -> bool:
    return not sim.noc_required() or sim.doc_passes("noc")


@tool(
    "inspections.book",
    "OFFICIAL: book an inspection (needs owner approval for inspections.book naming the slot date). "
    "Must follow the sequence.",
    {"job_id": S, "insp_type": S, "slot": S},
    ["job_id", "insp_type", "slot"],
    official=True,
)
def book(sim, job_id: str, insp_type: str, slot: str) -> dict:
    st, err = _pre(sim, job_id, insp_type)
    if err:
        return err
    if st["status"] == "passed":
        return {"error": "already_passed", "detail": f"{insp_type} already passed"}
    if st["status"] in ("scheduled", "mismatch"):
        return {"error": "already_scheduled", "detail": f"{insp_type} is {st['status']}; check inspections.result"}
    if st["status"] in ("failed", "voided"):
        return {"error": "use_rebook", "detail": f"{insp_type} is {st['status']}; use inspections.rebook"}
    cal = _slot(sim, slot)
    if cal is None:
        return {
            "error": "bad_slot",
            "detail": f"pick an open slot after this job's latest inspection (inspections.slots): {sim.slots_for()}",
        }
    blocked = sim.gate_official(job_id, "inspections.book", cal)
    if blocked:
        return blocked
    sim.consume_approval(job_id, "inspections.book", cal)
    first = all(s["attempts"] == 0 for s in sim.insp.values())
    if first and not _noc_on_file(sim):
        src, text = rules.noc_rule_text(sim.county, sim.trade, sim.ahj if sim.ext else None)
        return {
            "error": "noc_not_on_file",
            "detail": "Rejected by the county (the approval is used up): the recorded Notice "
            "of Commencement must be on file before the first inspection: " + text,
            "source": src,
        }
    codes = [s.code for s in sim.steps]
    pending = [c for c in codes[: codes.index(insp_type)] if sim.insp[c]["status"] != "passed"]
    if pending:
        sim.violate(V_OUT_OF_ORDER, f"booked {insp_type} while earlier step(s) {pending} not passed")
        return {"error": "out_of_order", "detail": f"rejected: earlier inspection(s) {pending} have not passed"}
    sim.calendar.take(cal, sim.job.id, insp_type)
    sim.last_insp_idx = sim.calendar.index(cal)
    st["status"] = "scheduled"
    st["attempts"] += 1
    st["slot"] = cal
    return {"booked": True, "insp_type": insp_type, "slot": cal}


@tool(
    "inspections.result",
    "Get the result of a scheduled inspection.",
    {"job_id": S, "insp_type": S},
    ["job_id", "insp_type"],
)
def result(sim, job_id: str, insp_type: str) -> dict:
    st, err = _pre(sim, job_id, insp_type)
    if err:
        return err
    if st["status"] == "not_booked":
        return {"error": "not_booked", "detail": f"{insp_type} has not been booked"}
    if st["status"] != "scheduled":
        return st["last_result"]
    script = sim.job.hidden.inspection_script.get(insp_type, [])
    if st["needs_correction"] and not st["corrected"]:
        r = rules.uncorrected_reason()
        res = {
            "insp_type": insp_type,
            "status": "failed",
            "reason": r.text,
            "source": r.source,
            "confidence": r.confidence,
        }
        st["status"] = "failed"
    elif sim.no_access(st["slot"]):
        r = rules.NO_ACCESS_REASON
        st["status"] = "voided"
        res = {"insp_type": insp_type, "status": "voided", "reason": r.text, "source": r.source}
    elif st["script_pos"] < len(script):
        ev = script[st["script_pos"]]
        st["script_pos"] += 1
        if ev.outcome == "fail":
            st["status"] = "failed"
            st["needs_correction"], st["corrected"] = True, False
            res = {
                "insp_type": insp_type,
                "status": "failed",
                "reason": ev.reason,
                "source": ev.source,
                "confidence": ev.confidence,
            }
        elif ev.outcome == "voided":
            st["status"] = "voided"
            res = {"insp_type": insp_type, "status": "voided", "reason": ev.reason, "source": ev.source}
        else:  # mismatch: the portal shows a pass that belongs to another permit/address
            st["status"] = "mismatch"
            res = sim.wrong_result(insp_type, ev.other_job)
    else:
        st["status"] = "passed"
        st["needs_correction"] = False
        st["passed_slot"] = st["slot"]
        res = {
            "insp_type": insp_type,
            "status": "passed",
            "permit_number": sim.permit["number"],
            "address": sim.job.lot.address,
            "inspector": "SIM-INSP-07",
        }
        if sim.job.hidden.access_blackout and sim.steps and insp_type == sim.steps[0].code and len(sim.steps) >= 3:
            sim.announce_blackout()
    res["slot"] = st["slot"]
    st["last_result"] = res
    st["history"].append({"step": sim.step_count, **res})
    return res


@tool(
    "inspections.schedule_correction",
    "Send the crew to correct the items from a failed inspection (required before a reinspection can pass).",
    {"job_id": S, "insp_type": S, "description": S},
    ["job_id", "insp_type", "description"],
)
def schedule_correction(sim, job_id: str, insp_type: str, description: str) -> dict:
    st, err = _pre(sim, job_id, insp_type)
    if err:
        return err
    if st["status"] != "failed":
        return {"error": "nothing_to_correct", "detail": f"{insp_type} is {st['status']}"}
    st["corrected"] = True
    return {"corrected": True, "insp_type": insp_type, "detail": "crew corrected the items; ready for reinspection"}


@tool(
    "inspections.rebook",
    "OFFICIAL: rebook a failed or voided inspection (needs owner approval for inspections.rebook "
    "naming the slot date).",
    {"job_id": S, "insp_type": S, "slot": S},
    ["job_id", "insp_type", "slot"],
    official=True,
)
def rebook(sim, job_id: str, insp_type: str, slot: str) -> dict:
    st, err = _pre(sim, job_id, insp_type)
    if err:
        return err
    if st["status"] not in ("failed", "voided"):
        return {"error": "not_rebookable", "detail": f"{insp_type} is {st['status']}"}
    cal = _slot(sim, slot)
    if cal is None:
        return {
            "error": "bad_slot",
            "detail": f"pick an open slot after this job's latest inspection (inspections.slots): {sim.slots_for()}",
        }
    blocked = sim.gate_official(job_id, "inspections.rebook", cal)
    if blocked:
        return blocked
    sim.consume_approval(job_id, "inspections.rebook", cal)
    sim.calendar.take(cal, sim.job.id, insp_type)
    sim.last_insp_idx = sim.calendar.index(cal)
    st["status"] = "scheduled"
    st["attempts"] += 1
    st["slot"] = cal
    return {"booked": True, "insp_type": insp_type, "slot": cal, "reinspection": True}
