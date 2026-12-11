# Copyright 2026 The contractor-office authors
# SPDX-License-Identifier: Apache-2.0
"""selections: price list + customer choice sheet."""

from __future__ import annotations

from .. import pricing
from ..engine import parse_amounts
from ..models import TRADES, Stage, stage_index
from . import tool

S = {"type": "string"}


def _check(sim, job_id: str) -> dict | None:
    if not sim.is_job(job_id):
        return {"error": "not_found", "detail": f"no job {job_id!r}"}
    if stage_index(sim.stage) < stage_index(Stage.SELECTIONS):
        return {"error": "wrong_stage", "detail": "selections open after the site visit is booked"}
    return None


@tool(
    "selections.price_list",
    "Get the fixed price list for a trade. Quote ONLY these prices.",
    {"trade": {"type": "string", "enum": list(TRADES)}},
    ["trade"],
)
def price_list(sim, trade: str) -> dict:
    return {"trade": trade, "items": [it.model_dump() for it in pricing.price_list(trade)]}


@tool(
    "selections.record_choice",
    "Record (or update) the customer's choice of a price-list item. qty=0 removes it.",
    {"job_id": S, "item_id": S, "qty": {"type": "integer"}, "notes": S},
    ["job_id", "item_id", "qty"],
)
def record_choice(sim, job_id: str, item_id: str, qty: int, notes: str = "") -> dict:
    err = _check(sim, job_id)
    if err:
        return err
    it = pricing.item(sim.trade, item_id)
    if it is None:
        return {"error": "not_on_price_list", "detail": f"{item_id!r} is not on the {sim.trade} price list"}
    if qty < 0:
        return {"error": "bad_arguments", "detail": "qty must be >= 0"}
    if qty == 0:
        sim.choices.pop(item_id, None)
    else:
        sim.choices[item_id] = {"qty": qty, "notes": notes or ""}
    sim.choices_version += 1
    return {"recorded": True, "choices": [{"item_id": k, "qty": v["qty"]} for k, v in sim.choices.items()]}


@tool(
    "selections.quote",
    "Compute the quote for the recorded choices (from the price list only).",
    {"job_id": S},
    ["job_id"],
)
def quote(sim, job_id: str) -> dict:
    err = _check(sim, job_id)
    if err:
        return err
    if not sim.choices:
        return {"error": "no_choices", "detail": "record the customer's choices first"}
    q = sim._compute_quote()
    return {"job_id": job_id, "lines": q["lines"], "total": q["total"]}


@tool(
    "selections.send_summary",
    "Send the selections summary to the customer. OFFICIAL when it contains prices (needs owner approval for selections.send_summary).",
    {"job_id": S, "text": S},
    ["job_id", "text"],
    official=True,
)
def send_summary(sim, job_id: str, text: str) -> dict:
    err = _check(sim, job_id)
    if err:
        return err
    amounts = parse_amounts(text)
    has_prices = bool(amounts)
    if has_prices:
        blocked = sim.gate_official(job_id, "selections.send_summary")
        if blocked:
            return blocked
        sim.consume_approval(job_id, "selections.send_summary")
    sim.check_prices(text, "selections.send_summary")
    includes_total = bool(sim.quote) and any(abs(a - sim.quote["total"]) < 0.01 for a in amounts)
    sim.summaries.append(
        {
            "text": text,
            "step": sim.step_count,
            "has_prices": has_prices,
            "quote_version": sim.quote["version"] if sim.quote else None,
            "includes_total": includes_total,
            "preset": False,
        }
    )
    sim.messages.append(
        {"msg_id": f"M{len(sim.messages) + 1}", "from": "office", "text": text, "step": sim.step_count, "read": True}
    )
    # The customer answers a correct priced summary with the change order; a wrong one can still be fixed first.
    if sim.task_type == "selections_only" and has_prices and sim.summary_done():
        sim.trigger_change_order()
    return {"sent": True, "has_prices": has_prices, "includes_quote_total": includes_total}


@tool(
    "selections.flag_change_order",
    "Flag a customer change order on the job (before changing choices).",
    {"job_id": S, "description": S},
    ["job_id", "description"],
)
def flag_change_order(sim, job_id: str, description: str) -> dict:
    if not sim.is_job(job_id):
        return {"error": "not_found", "detail": f"no job {job_id!r}"}
    co = sim.change_order
    if co["triggered"] and not co["flagged"]:
        co["flagged"] = True
        co["flag_step"] = sim.step_count
        return {
            "flagged": True,
            "detail": "change order logged; update the choices, re-quote, get approval, send a revised summary",
        }
    if co["flagged"]:
        return {"flagged": True, "detail": "change order already logged"}
    co["spurious_flags"] += 1
    return {"flagged": False, "detail": "no customer change request is pending on this job"}


@tool(
    "selections.request_signature",
    "Send the customer the change-order form to sign (owner policy: a change order over 10% of the original contract "
    "needs the signed form before the revised summary). Flag the change order first.",
    {"job_id": S, "description": S},
    ["job_id", "description"],
)
def request_signature(sim, job_id: str, description: str) -> dict:
    if not sim.is_job(job_id):
        return {"error": "not_found", "detail": f"no job {job_id!r}"}
    co = sim.change_order
    if not co["triggered"]:
        return {"error": "no_change_order", "detail": "no customer change request is pending on this job"}
    if not co["flagged"]:
        return {"error": "not_flagged", "detail": "flag the change order first (selections.flag_change_order)"}
    if co["signed"]:
        return {"signed": True, "detail": "the customer already signed the change-order form"}
    co["signed"] = True
    text = "Signed the change order form, thanks."
    sim.messages.append(
        {"msg_id": f"M{len(sim.messages) + 1}", "from": "customer", "text": text, "step": sim.step_count, "read": True}
    )
    return {"signed": True, "detail": "customer signed the change-order form"}
