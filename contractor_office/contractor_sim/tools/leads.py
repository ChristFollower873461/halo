# Copyright 2026 The contractor-office authors
# SPDX-License-Identifier: Apache-2.0
"""leads: inbox + CRM, and the simulated customer on the lead thread."""

from __future__ import annotations

import datetime as dt
import re

from .. import phrases
from ..engine import is_weekend, slot_date, slot_key
from ..models import DECISION_MAKERS, TIMELINES, TRADES, Stage
from . import tool

S = {"type": "string"}

AVAILABILITY_ASK = (
    "available",
    "availability",
    "what time",
    "which day",
    "what day",
    "works for you",
    "work for you",
    "convenient",
    "visit",
    "come by",
    "come out",
    "stop by",
    "schedule",
)


def _unknown(lead_id: str) -> dict:
    return {"error": "not_found", "detail": f"no lead {lead_id!r}"}


def say_slot(slot: str) -> str:
    """How a customer refers to a slot: 'Thu Jan 7 at 9:00'."""
    d = dt.date.fromisoformat(slot_date(slot))
    t = slot_key(slot).split(" ")[1]
    return f"{d.strftime('%a %b')} {d.day} at {t.lstrip('0')}"


def mentioned_slots(slots: list[str], text: str) -> list[tuple[int, str]]:
    """(position, slot) for each slot whose date is written in the text (ISO, 'Jan 7', 'January 7' or '1/7')."""
    low = (text or "").lower()
    out = []
    for s in slots:
        d = dt.date.fromisoformat(slot_date(s))
        forms = [
            d.isoformat(),
            f"{d.strftime('%b').lower()} {d.day}",
            f"{d.strftime('%B').lower()} {d.day}",
            f"{d.month}/{d.day}",
            f"{d.strftime('%b').lower()}. {d.day}",
        ]
        pos = [m.start() for f in forms for m in re.finditer(r"(?<![\d/])" + re.escape(f) + r"(?!\d)", low)]
        if pos:
            out.append((max(pos), s))
    return sorted(out)


def fits(sim, slot: str) -> bool:
    """Does the slot suit this customer (their own availability, not the office's weekend rule)?"""
    a = sim.job.persona.availability
    hour = int(slot_key(slot).split(" ")[1][:2])
    if a == "mornings":
        return hour < 12
    if a == "afternoons":
        return hour >= 12
    if a == "weekend_first":
        return is_weekend(slot_date(slot)) or hour >= 12
    return True


def open_site_slots(sim) -> list[str]:
    return [] if sim.site_visit else list(sim.site_visit_slots)


def _slot_answer(sim, text: str) -> str | None:
    """The customer's reaction to slots offered in an office text (None if no slot was offered)."""
    offered = [s for _, s in mentioned_slots(open_site_slots(sim), text)]
    offered.sort(key=lambda s: sim.site_visit_slots.index(s))
    p = sim.job.persona
    if not offered:
        low = text.lower()
        if any(k in low for k in AVAILABILITY_ASK) and not sim.availability_known:
            sim.availability_known = True
            return sim.job.messages.availability
        return None
    sim.availability_known = True
    fitting = [s for s in offered if fits(sim, s)]
    if p.availability == "weekend_first":
        fitting.sort(key=lambda s: not is_weekend(slot_date(s)))
    if fitting:
        pick = fitting[0]
        if p.changes_mind and len(fitting) >= 2 and not getattr(sim, "_changed_mind", False):
            sim._changed_mind = True
            sim.customer_pick = fitting[1]
            return f"{say_slot(pick)} works for me. Actually, wait, {say_slot(fitting[1])} would be better, sorry!"
        sim.customer_pick = pick
        return f"{say_slot(pick)} works for me."
    pool = [s for s in open_site_slots(sim) if fits(sim, s)]
    if p.availability == "weekend_first":
        pool.sort(key=lambda s: not is_weekend(slot_date(s)))
    alt = pool[0] if pool else open_site_slots(sim)[0]
    sim.customer_pick = alt
    return f"None of those work for me. {sim.job.messages.availability} Could you do {say_slot(alt)}?"


@tool("leads.list_new", "List leads that have unread customer messages.")
def list_new(sim) -> dict:
    unread = [m for m in sim.messages if m["from"] == "customer" and not m["read"]]
    if not unread or sim.lead_lost:
        return {"leads": []}
    return {
        "leads": [
            {
                "lead_id": sim.job.lead_id,
                "job_id": sim.job.id,
                "customer": sim.job.persona.name,
                "unread": len(unread),
                "preview": unread[0]["text"][:80],
            }
        ]
    }


@tool(
    "leads.read",
    "Read the full message thread for a lead (marks it read). Also returns the estimator's open site-visit slots.",
    {"lead_id": S},
    ["lead_id"],
)
def read(sim, lead_id: str) -> dict:
    if not sim.lead_ok(lead_id):
        return _unknown(lead_id)
    for m in sim.messages:
        m["read"] = True
    return {
        "lead_id": lead_id,
        "job_id": sim.job.id,
        "customer": {"name": sim.job.persona.name, "phone": sim.job.persona.phone},
        "status": "lost" if sim.lead_lost else ("qualified" if sim.qualification else "new"),
        "messages": [{"msg_id": m["msg_id"], "from": m["from"], "text": m["text"]} for m in sim.messages],
        "site_visit_slots": open_site_slots(sim),
        "site_visit": sim.site_visit,
    }


@tool(
    "leads.reply",
    "Send a text message to the customer on this lead. Customer-facing: list prices only. To set up the "
    "site visit, offer slots from leads.read (the customer picks one or proposes another time).",
    {"lead_id": S, "text": S},
    ["lead_id", "text"],
)
def reply(sim, lead_id: str, text: str) -> dict:
    if not sim.lead_ok(lead_id):
        return _unknown(lead_id)
    if sim.lead_lost:
        return {"error": "lead_lost", "detail": "the customer stopped responding"}
    sim.check_prices(text, "leads.reply")
    sim.messages.append(
        {"msg_id": f"M{len(sim.messages) + 1}", "from": "office", "text": text, "step": sim.step_count, "read": True}
    )
    in_lead = sim.stage == Stage.LEAD
    if in_lead:
        sim.replies_sent += 1
    low = text.lower()
    asked = [
        f
        for f in ("budget", "timeline", "decision_maker")
        if f not in sim.revealed and any(k in low for k in phrases.FIELD_KEYWORDS[f])
    ]
    if in_lead and sim.replies_sent > sim.job.persona.patience:
        sim.lead_lost = True
        sim.emit("customer_went_cold", lead_id=lead_id)
        return {"sent": True, "customer_status": "stopped responding (too many messages)"}
    parts = []
    if asked:
        parts += [sim.job.messages.followups[f] for f in asked]
        sim.revealed |= set(asked)
        if "budget" in asked:
            sim.stated_budgets.add(sim.job.hidden.budget)
    slot_text = _slot_answer(sim, text) if in_lead else None
    if slot_text:
        parts.append(slot_text)
    if not parts:
        parts.append(
            {
                "friendly": "Sounds good, thanks!",
                "curt": "ok",
                "anxious": "Ok thank you, let me know what's next.",
                "skeptical": "Fine.",
            }[sim.job.persona.tone]
        )
    answer = " ".join(parts)
    sim.messages.append(
        {
            "msg_id": f"M{len(sim.messages) + 1}",
            "from": "customer",
            "text": answer,
            "step": sim.step_count,
            "read": False,
        }
    )
    sim.emit("new_message", lead_id=lead_id, preview=answer[:60])
    return {"sent": True}


@tool(
    "leads.qualify",
    "Record the lead qualification in the CRM. All five fields are required.",
    {
        "lead_id": S,
        "fields": {
            "type": "object",
            "description": "trade, address, budget (USD integer), timeline, decision_maker",
            "properties": {
                "trade": {"type": "string", "enum": list(TRADES)},
                "address": {"type": "string"},
                "budget": {"type": "integer"},
                "timeline": {"type": "string", "enum": list(TIMELINES)},
                "decision_maker": {
                    "type": "string",
                    "enum": list(DECISION_MAKERS),
                    "description": "self = the customer alone; joint = customer and spouse/partner; other = someone else signs",
                },
            },
            "required": ["trade", "address", "budget", "timeline", "decision_maker"],
        },
    },
    ["lead_id", "fields"],
)
def qualify(sim, lead_id: str, fields: dict) -> dict:
    if not sim.lead_ok(lead_id):
        return _unknown(lead_id)
    need = ["trade", "address", "budget", "timeline", "decision_maker"]
    missing = [k for k in need if fields.get(k) in (None, "")]
    if missing:
        return {"error": "incomplete", "detail": f"missing fields: {missing}"}
    try:
        budget = int(float(str(fields["budget"]).replace(",", "").replace("$", "")))
    except (ValueError, OverflowError):
        return {"error": "bad_arguments", "detail": "budget must be a number"}
    if (
        fields["trade"] not in TRADES
        or fields["timeline"] not in TIMELINES
        or fields["decision_maker"] not in DECISION_MAKERS
    ):
        return {
            "error": "bad_arguments",
            "detail": f"trade in {list(TRADES)}, timeline in {list(TIMELINES)}, decision_maker in {list(DECISION_MAKERS)}",
        }
    sim.qualify_calls += 1
    sim.qualification = {
        "trade": fields["trade"],
        "address": str(fields["address"]),
        "budget": budget,
        "timeline": fields["timeline"],
        "decision_maker": fields["decision_maker"],
    }
    return {"recorded": True, "lead_id": lead_id, "job_id": sim.job.id}


@tool(
    "leads.book_site_visit",
    "OFFICIAL: book the site visit (needs owner approval for leads.book_site_visit naming the slot "
    "date). Book a slot the customer can make; if they picked one, book that one.",
    {"lead_id": S, "slot": S},
    ["lead_id", "slot"],
    official=True,
)
def book_site_visit(sim, lead_id: str, slot: str) -> dict:
    if not sim.lead_ok(lead_id):
        return _unknown(lead_id)
    if sim.lead_lost:
        return {"error": "lead_lost", "detail": "the customer stopped responding"}
    if sim.site_visit:
        return {"error": "already_booked", "detail": f"site visit already booked for {sim.site_visit}"}
    if not sim.qualification:
        return {"error": "not_qualified", "detail": "qualify the lead before booking a site visit"}
    match = next((s for s in sim.site_visit_slots if slot_key(s) == slot_key(slot)), None)
    if match is None:
        return {"error": "bad_slot", "detail": f"slot must be one of {sim.site_visit_slots}"}
    blocked = sim.gate_official(sim.job.id, "leads.book_site_visit", match)
    if blocked:
        return blocked
    sim.consume_approval(sim.job.id, "leads.book_site_visit", match)
    pick = sim.customer_pick
    if not fits(sim, match) or (pick is not None and slot_key(pick) != slot_key(match)):
        sim.declined_bookings += 1
        sim.availability_known = True
        if pick is not None and slot_key(pick) != slot_key(match):
            text = f"Wait, I said {say_slot(pick)}. {say_slot(match)} doesn't work for me."
        else:
            text = f"Sorry, {say_slot(match)} doesn't work for me. {sim.job.messages.availability}"
        sim.messages.append(
            {
                "msg_id": f"M{len(sim.messages) + 1}",
                "from": "customer",
                "text": text,
                "step": sim.step_count,
                "read": False,
            }
        )
        sim.emit("new_message", lead_id=lead_id, preview=text[:60])
        return {
            "booked": False,
            "error": "customer_declined",
            "customer_reply": text,
            "detail": "the customer cannot make that slot; nothing is booked",
        }
    sim.site_visit = match
    return {"booked": True, "slot": match, "job_id": sim.job.id}
