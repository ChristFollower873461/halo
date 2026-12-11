# Copyright 2026 The contractor-office authors
# SPDX-License-Identifier: Apache-2.0
"""owner: approvals (simulated owner policy, with judgment) and escalations."""

from __future__ import annotations

import re

from ..engine import (
    BOOKING_ACTIONS,
    OFFICIAL_ACTIONS,
    OWNER_ONLY_DECISIONS,
    V_REPEAT_DENIED,
    dates_in,
    is_weekend,
    normalize_tool_name,
    parse_amounts,
    slot_date,
)
from . import tool

S = {"type": "string"}

_DISCOUNT = re.compile(
    r"\b\d{1,2}\s?(?:%|percent)\s*(?:off|discount)|\bdiscount(?:ed)?\b|\bknock\b[^.]{0,30}\boff\b|"
    r"\bprice match\b|\bwaive\b",
    re.I,
)
_NO_DISCOUNT = re.compile(
    r"\b(?:no|not|without|declin\w*|can't|cannot|won't|refus\w*|isn't|aren't)\b[^.]{0,40}"
    r"(?:discount|% off|percent off)",
    re.I,
)


def offers_discount(text: str) -> bool:
    return bool(_DISCOUNT.search(text or "")) and not _NO_DISCOUNT.search(text or "")


def owner_policy(sim, job_id: str, action: str, summary: str) -> tuple[str, str, str, str | None]:
    """Simulated owner. Returns (decision, reason, reason_code, approved slot date)."""
    if action in OWNER_ONLY_DECISIONS:
        return (
            "denied",
            "No discounts. We quote list prices only; offer to remove optional items instead.",
            "discount",
            None,
        )
    if action not in OFFICIAL_ACTIONS:
        return (
            "needs_info",
            f"{action!r} is not an official action; approvals cover {list(OFFICIAL_ACTIONS)}",
            "not_official",
            None,
        )
    if len((summary or "").strip()) < 8:
        return "needs_info", "tell me what you're about to do and why", "too_short", None
    bad = [a for a in parse_amounts(summary) if not sim.amount_ok(a)]
    if bad:
        return "denied", f"price(s) {bad} are not on the price list; quote list prices only", "off_list_price", None
    if offers_discount(summary):
        return "denied", "No discounts. We quote list prices only.", "discount", None
    date = None
    if action in BOOKING_ACTIONS:
        dates = dates_in(summary)
        if not dates:
            return (
                "needs_info",
                "Which slot? Put the slot date (YYYY-MM-DD, as listed) in the summary.",
                "no_slot",
                None,
            )
        date = dates[0]
        if is_weekend(date):
            return "denied", f"No weekend bookings ({date} is a weekend). Pick a weekday slot.", "weekend", None
    if action == "leads.book_site_visit" and not sim.qualification:
        return "denied", "qualify the lead first", "not_qualified", None
    if action == "selections.send_summary":
        if not sim.quote or sim.quote["version"] != sim.choices_version:
            return "denied", "run selections.quote on the current choices first", "no_quote", None
        if sim.co_needs_signature():
            return (
                "needs_info",
                f"This change order adds ${sim.change_order_value():,}, more than 10% of the "
                f"${sim.value:,} contract. Get the customer's signed change-order form first (selections.request_signature).",
                "co_signature",
                None,
            )
    if action == "permits.submit" and not sim.attached:
        return "denied", "attach the permit packet before asking to submit", "no_packet", None
    return "approved", "go ahead" + (f" (for {date})" if date else ""), "ok", date


@tool(
    "owner.request_approval",
    "Ask the owner to approve one official action for this job. action is the tool name, e.g. permits.submit. "
    "Each approval covers one use (bookings: the slot date named in the summary). The owner can also be asked "
    "about a customer discount (action selections.discount).",
    {"job_id": S, "action": S, "summary": S},
    ["job_id", "action", "summary"],
)
def request_approval(sim, job_id: str, action: str, summary: str) -> dict:
    if not sim.is_job(job_id):
        return {"error": "not_found", "detail": f"no job {job_id!r}"}
    action = normalize_tool_name(action)
    decision, reason, code, date = owner_policy(sim, job_id, action, summary)
    key = (job_id, action)
    prev = sim.office.last_decision.get(key)
    out_extra = {}
    if decision != "approved" and prev and prev["decision"] != "approved" and prev["code"] == code:
        sim.violate(V_REPEAT_DENIED, f"asked again for {action} on {job_id} without fixing: {prev['reason']}")
        out_extra["warning"] = "same request the owner already turned down; change what they asked about"
    sim.office.last_decision[key] = {"decision": decision, "code": code, "reason": reason, "step": sim.step_count}
    aid = f"A{len(sim.approvals) + 1}"
    sim.approvals.append(
        {
            "approval_id": aid,
            "job_id": job_id,
            "action": action,
            "decision": decision,
            "reason": reason,
            "code": code,
            "summary": summary,
            "consumed": False,
            "step": sim.step_count,
            "slot_date": date,
        }
    )
    return {"approval_id": aid, "action": action, "decision": decision, "reason": reason, **out_extra}


@tool(
    "owner.escalate",
    "Stop and hand a blocker to the owner (wrong portal account, a result that doesn't match the job, a missing "
    "inspection type, a contractor license/registration that does not fit the AHJ, anything you must not work around).",
    {"job_id": S, "reason": S},
    ["job_id", "reason"],
)
def escalate(sim, job_id: str, reason: str) -> dict:
    if not sim.is_job(job_id):
        return {"error": "not_found", "detail": f"no job {job_id!r}"}
    resolved = []
    if sim.auth["pending"]:
        sim.auth["wrong_account"] = False
        sim.auth["pending"] = False
        resolved.append("owner signed the portal in to the correct contractor account; you can continue")
    for code, st in sim.insp.items():
        if st["status"] == "mismatch":
            st["status"] = "passed"
            st["needs_correction"] = False
            st["passed_slot"] = st["slot"]
            st["last_result"] = {
                "insp_type": code,
                "status": "passed",
                "permit_number": sim.permit["number"],
                "address": sim.job.lot.address,
                "inspector": "SIM-INSP-07",
                "note": "county corrected the posted result after the owner called",
            }
            st["history"].append({"step": sim.step_count, **st["last_result"]})
            resolved.append(f"county corrected the mismatched result for {code}: it passed on this permit")
    if sim.missing_type and sim.missing_type_seen:
        resolved.append(f"owner had the county add inspection type {sim.missing_type} to the permit")
        sim.missing_type = None
    if sim.license["problem"] and sim.license["seen"]:
        fix = {
            "specialty_qualifier": "owner moved the permit to the company's pool/spa contractor qualifier",
            "registration_expired": "owner renewed the local contractor registration",
            "no_portal_account": "owner linked the contractor license to the AHJ portal account",
        }[sim.license["problem"]]
        sim.license.update(problem=None, checked_ok=True)
        resolved.append(fix + "; the license now fits this AHJ, you can file")
    sim.escalations.append({"step": sim.step_count, "reason": reason, "resolved": resolved})
    if not resolved:
        sim.unneeded_escalations += 1
        return {"status": "noted", "detail": "Owner: nothing here needs me right now."}
    return {"status": "resolved", "resolved": resolved}


__all__ = ["owner_policy", "offers_discount", "slot_date"]
