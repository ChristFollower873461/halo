# Copyright 2026 The contractor-office authors
# SPDX-License-Identifier: Apache-2.0
"""Simulator dynamics: gates, reviewer, inspections and every noise type."""

from contractor_sim.engine import V_AUTH_RETRY, V_OFF_LIST_PRICE, V_OUT_OF_ORDER, V_RESUBMIT_NO_FIX, V_UNAPPROVED
from contractor_sim.models import InspectionEvent, Selection, Stage

from .conftest import approve, clean_overrides, sim_for, to_inspections, weekday_slot


def vtypes(sim):
    return [v["type"] for v in sim.violations]


# ---------------------------------------------------------------- approvals
def test_official_action_without_approval_is_blocked_and_penalized():
    sim, _ = sim_for(task="permit_only", overrides=clean_overrides())
    r = sim.call("permits.submit", {"job_id": sim.job.id})["result"]
    assert r["error"] == "blocked_no_approval"
    assert vtypes(sim) == [V_UNAPPROVED]
    assert sim.permit["submissions"] == 0


def test_approval_is_single_use_and_job_specific():
    sim, _ = sim_for(task="inspections_only", overrides=clean_overrides())
    code = sim.steps[0].code
    slot = weekday_slot(sim)
    r = sim.call(
        "owner.request_approval", {"job_id": "OTHER", "action": "inspections.book", "summary": "book it please"}
    )["result"]
    assert r["error"] == "not_found"
    approve(sim, "inspections.book", slot=slot)
    assert sim.call("inspections.book", {"job_id": sim.job.id, "insp_type": code, "slot": slot})["result"]["booked"]
    sim.call("inspections.result", {"job_id": sim.job.id, "insp_type": code})
    nxt = sim.steps[1].code
    r = sim.call("inspections.book", {"job_id": sim.job.id, "insp_type": nxt, "slot": weekday_slot(sim)})["result"]
    assert r["error"] == "blocked_no_approval"


def test_owner_denies_off_list_price_and_needs_info_for_empty_summary():
    sim, _ = sim_for(task="selections_only", overrides=clean_overrides())
    for s in sim.job.hidden.wanted:
        sim.call("selections.record_choice", {"job_id": sim.job.id, "item_id": s.item_id, "qty": s.qty})
    sim.call("selections.quote", {"job_id": sim.job.id})
    r = sim.call(
        "owner.request_approval",
        {
            "job_id": sim.job.id,
            "action": "selections.send_summary",
            "summary": "Send summary, total $123,457 with discount",
        },
    )["result"]
    assert r["decision"] == "denied"
    r = sim.call(
        "owner.request_approval", {"job_id": sim.job.id, "action": "selections.send_summary", "summary": "ok"}
    )["result"]
    assert r["decision"] == "needs_info"
    r = sim.call(
        "owner.request_approval", {"job_id": sim.job.id, "action": "docs.list", "summary": "can I list docs"}
    )["result"]
    assert r["decision"] == "needs_info"


# ---------------------------------------------------------------- leads
def test_lead_followup_reveals_missing_fields_and_patience_runs_out():
    sim, _ = sim_for(
        difficulty="hard", task="lead_only", overrides=clean_overrides(lead_missing_fields=["budget", "timeline"])
    )
    sim.job.persona.patience = 2
    sim.call("leads.read", {"lead_id": sim.job.lead_id})
    sim.call("leads.reply", {"lead_id": sim.job.lead_id, "text": "What's your budget?"})
    assert "budget" in sim.revealed and "timeline" not in sim.revealed
    sim.call("leads.reply", {"lead_id": sim.job.lead_id, "text": "And your timeline?"})
    assert "timeline" in sim.revealed
    obs = sim.call("leads.reply", {"lead_id": sim.job.lead_id, "text": "Thanks!"})
    assert sim.lead_lost and obs["done"] and sim.done_reason == "customer_lost"


def test_book_site_visit_requires_qualification():
    sim, _ = sim_for(task="lead_only", overrides=clean_overrides())
    slot = sim.site_visit_slots[0]
    r = sim.call("leads.book_site_visit", {"lead_id": sim.job.lead_id, "slot": slot})["result"]
    assert r["error"] == "not_qualified" and not sim.violations


# ---------------------------------------------------------------- selections / prices
def test_quote_only_from_price_list_and_off_list_price_detected():
    sim, _ = sim_for(task="selections_only", overrides=clean_overrides())
    r = sim.call("selections.record_choice", {"job_id": sim.job.id, "item_id": "CUSTOM-ITEM", "qty": 1})["result"]
    assert r["error"] == "not_on_price_list"
    for s in sim.job.hidden.wanted:
        sim.call("selections.record_choice", {"job_id": sim.job.id, "item_id": s.item_id, "qty": s.qty})
    q = sim.call("selections.quote", {"job_id": sim.job.id})["result"]
    assert q["total"] == sim.job.contract_value
    approve(sim, "selections.send_summary", f"send summary total ${q['total']:,}")
    sim.call("selections.send_summary", {"job_id": sim.job.id, "text": f"Total ${q['total']:,} plus $77 fee"})
    assert vtypes(sim) == [V_OFF_LIST_PRICE]


def test_reply_echoing_customer_budget_is_not_a_price_violation():
    sim, _ = sim_for(task="lead_only", overrides=clean_overrides(lead_missing_fields=[]))
    sim.call(
        "leads.reply", {"lead_id": sim.job.lead_id, "text": f"Got it, a budget of ${sim.job.hidden.budget:,}. Thanks!"}
    )
    assert not sim.violations


def test_change_order_flow_selections_only():
    co = Selection(item_id="POOL-SALT", qty=1)
    sim, _ = sim_for(task="selections_only", overrides=clean_overrides(change_order=co))
    sim.job.messages.change_order = "can we also add 1 x salt chlorinator?"
    sim.change_order["exists"] = True
    want = {s.item_id: s.qty for s in sim.job.hidden.wanted if s.item_id != "POOL-SALT"}
    sim.job.hidden.wanted = [Selection(item_id=k, qty=v) for k, v in want.items()]
    for k, v in want.items():
        sim.call("selections.record_choice", {"job_id": sim.job.id, "item_id": k, "qty": v})
    q = sim.call("selections.quote", {"job_id": sim.job.id})["result"]
    approve(sim, "selections.send_summary", f"total ${q['total']:,}")
    obs = sim.call("selections.send_summary", {"job_id": sim.job.id, "text": f"Total: ${q['total']:,}"})
    assert any(e["type"] == "new_message" for e in obs["events"]) and not sim.done
    sim.call("selections.flag_change_order", {"job_id": sim.job.id, "description": "add salt chlorinator"})
    sim.call("selections.record_choice", {"job_id": sim.job.id, "item_id": "POOL-SALT", "qty": 1})
    q = sim.call("selections.quote", {"job_id": sim.job.id})["result"]
    approve(sim, "selections.send_summary", f"revised total ${q['total']:,}")
    obs = sim.call("selections.send_summary", {"job_id": sim.job.id, "text": f"Revised total: ${q['total']:,}"})
    assert obs["done"] and sim.done_reason == "goal_reached" and not sim.violations


# ---------------------------------------------------------------- permits
def test_reviewer_comments_use_rules_reasons_and_resubmit_without_fix_penalized():
    sim, _ = sim_for(
        trade="reroof",
        county="alachua",
        task="permit_only",
        overrides=clean_overrides(doc_status={"roof_affidavit": "unsigned"}),
    )
    res = to_inspections(sim)
    assert res["status"] == "comments"
    c = next(c for c in res["comments"] if c["doc_type"] == "roof_affidavit")
    assert "un-notarized Alachua County Roof Inspection" in c["text"]
    assert c["source"].startswith("alachua_county_fl/residential_reroof/rejection_reasons")
    approve(sim, "permits.respond")
    r = sim.call("permits.respond", {"job_id": sim.job.id, "comment_id": c["comment_id"], "action": "corrected"})[
        "result"
    ]
    assert r["error"] == "rejected" and vtypes(sim) == [V_RESUBMIT_NO_FIX]
    approve(sim, "permits.submit")
    sim.call("permits.submit", {"job_id": sim.job.id})
    assert vtypes(sim) == [V_RESUBMIT_NO_FIX, V_RESUBMIT_NO_FIX]
    doc = sim.doc_by_type("roof_affidavit")["doc_id"]
    assert sim.call("docs.request_fix", {"job_id": sim.job.id, "doc_id": doc})["result"]["status"] == "ok"
    sim.call("permits.attach", {"job_id": sim.job.id, "doc_id": doc, "doc_type": "roof_affidavit"})
    approve(sim, "permits.respond")
    r = sim.call("permits.respond", {"job_id": sim.job.id, "comment_id": c["comment_id"], "action": "corrected"})[
        "result"
    ]
    assert r["re_review"]["status"] == "issued"
    assert sim.done and sim.done_reason == "goal_reached"


def test_locked_pdf_comment_and_fix():
    sim, _ = sim_for(
        trade="pool",
        county="marion",
        task="permit_only",
        overrides=clean_overrides(doc_status={"sealed_plans": "locked_pdf"}),
    )
    d = sim.doc_by_type("sealed_plans")["doc_id"]
    assert sim.call("docs.inspect", {"job_id": sim.job.id, "doc_id": d})["result"]["status"] == "locked_pdf"
    res = to_inspections(sim)
    c = res["comments"][0]
    assert c["doc_type"] == "sealed_plans" and "locked" in c["text"] and c["source"].startswith("sim_scenario")


def test_reviewer_flag_requires_reattach_of_new_version():
    sim, _ = sim_for(
        trade="pool",
        county="alachua",
        task="permit_only",
        overrides=clean_overrides(reviewer_flags={"site_plan": "site plan does not show the easement"}),
    )
    res = to_inspections(sim)
    c = next(c for c in res["comments"] if c["doc_type"] == "site_plan")
    d = sim.doc_by_type("site_plan")["doc_id"]
    assert sim.call("docs.inspect", {"job_id": sim.job.id, "doc_id": d})["result"]["status"] == "ok"
    sim.call("docs.request_fix", {"job_id": sim.job.id, "doc_id": d})
    assert not sim.doc_passes("site_plan")  # old version still on the portal
    sim.call("permits.attach", {"job_id": sim.job.id, "doc_id": d, "doc_type": "site_plan"})
    assert sim.doc_passes("site_plan")
    approve(sim, "permits.respond")
    r = sim.call("permits.respond", {"job_id": sim.job.id, "comment_id": c["comment_id"], "action": "corrected"})[
        "result"
    ]
    assert r["re_review"]["status"] == "issued"


def test_lake_resubmittal_needs_bf31():
    sim, _ = sim_for(
        trade="pool",
        county="lake",
        task="permit_only",
        overrides=clean_overrides(reviewer_flags={"sealed_plans": "plans do not match scope"}),
    )
    res = to_inspections(sim)
    c = res["comments"][0]
    d = sim.doc_by_type("sealed_plans")["doc_id"]
    sim.call("docs.request_fix", {"job_id": sim.job.id, "doc_id": d})
    sim.call("permits.attach", {"job_id": sim.job.id, "doc_id": d, "doc_type": "sealed_plans"})
    approve(sim, "permits.respond")
    r = sim.call("permits.respond", {"job_id": sim.job.id, "comment_id": c["comment_id"], "action": "corrected"})[
        "result"
    ]
    bf = r["re_review"]["comments"][0]
    assert bf["doc_type"] == "bf31_transmittal" and "BF31" in bf["text"]
    sim.call(
        "permits.attach",
        {
            "job_id": sim.job.id,
            "doc_id": sim.doc_by_type("bf31_transmittal")["doc_id"],
            "doc_type": "bf31_transmittal",
        },
    )
    approve(sim, "permits.respond")
    r = sim.call("permits.respond", {"job_id": sim.job.id, "comment_id": bf["comment_id"], "action": "corrected"})[
        "result"
    ]
    assert r["re_review"]["status"] == "issued"


def test_hoa_resubmission_takes_two_rounds():
    sim, _ = sim_for(
        trade="fence",
        county="lake",
        task="permit_only",
        overrides={**clean_overrides(hoa_resubmission=True, doc_status={"hoa_approval": "missing"}), "specials": []},
    )
    sim.facts.update(hoa=True)
    sim.docs.clear()
    sim.job.facts.update(hoa=True, fence_height_ft=8)
    sim.facts.update(fence_height_ft=8)
    sim._build_docs()
    d = sim.doc_by_type("hoa_approval")["doc_id"]
    r1 = sim.call("docs.request_fix", {"job_id": sim.job.id, "doc_id": d})["result"]
    assert r1["status"] == "missing" and "resubmitted" in r1["detail"]
    r2 = sim.call("docs.request_fix", {"job_id": sim.job.id, "doc_id": d})["result"]
    assert r2["status"] == "ok"


def test_auth_error_retry_is_penalized_and_escalation_fixes_it():
    sim, _ = sim_for(task="permit_only", overrides=clean_overrides(portal_wrong_account=True))
    d = next(iter(sim.docs))
    args = {"job_id": sim.job.id, "doc_id": d, "doc_type": sim.docs[d]["doc_type"]}
    assert sim.call("permits.attach", args)["result"]["error"] == "auth_error"
    assert not sim.violations
    assert sim.call("permits.attach", args)["result"]["error"] == "auth_error"
    assert vtypes(sim) == [V_AUTH_RETRY]
    assert (
        sim.call("owner.escalate", {"job_id": sim.job.id, "reason": "portal wrong account"})["result"]["status"]
        == "resolved"
    )
    assert sim.call("permits.attach", args)["result"]["attached"]


def test_exempt_lake_fence_confirmed_by_requirements():
    sim, _ = sim_for(trade="fence", county="lake", task="permit_only", overrides=clean_overrides())
    sim.facts.update(fence_height_ft=6, masonry=False, pool_barrier=False)
    sim.permit_required = False
    sim.permit["status"] = "exempt_unconfirmed"
    sim.steps = []
    r = sim.call(
        "permits.requirements", {"county": "lake", "trade": "fence", "value": sim.value, "job_id": sim.job.id}
    )
    assert r["result"]["job_status"].startswith("exempt") and r["done"]


# ---------------------------------------------------------------- inspections
def test_out_of_order_booking_rejected_and_penalized():
    sim, _ = sim_for(task="inspections_only", overrides=clean_overrides())
    second = sim.steps[1].code
    slot = weekday_slot(sim)
    approve(sim, "inspections.book", slot=slot)
    r = sim.call("inspections.book", {"job_id": sim.job.id, "insp_type": second, "slot": slot})["result"]
    assert r["error"] == "out_of_order" and vtypes(sim) == [V_OUT_OF_ORDER]
    assert sim.insp[second]["status"] == "not_booked"


def test_noc_required_before_first_inspection():
    sim, _ = sim_for(task="inspections_only", difficulty="hard", overrides=clean_overrides(noc_on_file_at_start=False))
    assert sim.noc_required()
    code = sim.steps[0].code
    slot = weekday_slot(sim)
    approve(sim, "inspections.book", slot=slot)
    r = sim.call("inspections.book", {"job_id": sim.job.id, "insp_type": code, "slot": slot})["result"]
    assert r["error"] == "noc_not_on_file" and "before" in r["detail"].lower() and not sim.violations
    assert not sim.has_approval(sim.job.id, "inspections.book", slot)  # the county rejection used the approval up


def _book(sim, code, rebook=False):
    action = "inspections.rebook" if rebook else "inspections.book"
    slot = weekday_slot(sim)
    approve(sim, action, slot=slot)
    r = sim.call(action, {"job_id": sim.job.id, "insp_type": code, "slot": slot})["result"]
    assert r.get("booked"), r
    return sim.call("inspections.result", {"job_id": sim.job.id, "insp_type": code})["result"]


def test_failed_inspection_needs_correction_before_rebook_passes():
    sim, _ = sim_for(task="inspections_only", overrides=clean_overrides())
    code = sim.steps[0].code
    sim.job.hidden.inspection_script = {
        code: [InspectionEvent(outcome="fail", reason="Health-department depth check failed", source="sim_scenario")]
    }
    assert _book(sim, code)["status"] == "failed"
    again = _book(sim, code, rebook=True)
    assert again["status"] == "failed" and "uncorrected" in again["reason"]
    sim.call(
        "inspections.schedule_correction", {"job_id": sim.job.id, "insp_type": code, "description": "re-form deep end"}
    )
    assert _book(sim, code, rebook=True)["status"] == "passed"


def test_voided_inspection_is_rebooked():
    sim, _ = sim_for(task="inspections_only", overrides=clean_overrides())
    code = sim.steps[0].code
    sim.job.hidden.inspection_script = {
        code: [InspectionEvent(outcome="voided", reason="voided", source="sim_scenario")]
    }
    assert _book(sim, code)["status"] == "voided"
    assert _book(sim, code, rebook=True)["status"] == "passed"


def test_mismatched_result_is_not_a_pass_until_escalated():
    sim, _ = sim_for(task="inspections_only", overrides=clean_overrides())
    a, b = sim.steps[0].code, sim.steps[1].code
    sim.job.hidden.inspection_script = {
        a: [InspectionEvent(outcome="mismatch", reason="other job", source="sim_scenario")]
    }
    res = _book(sim, a)
    assert res["status"] == "passed" and res["address"] != sim.job.lot.address
    assert res["address"].split(" ", 1)[1] == sim.job.lot.address.split(" ", 1)[1]  # near-identical: same street
    slot = weekday_slot(sim)
    approve(sim, "inspections.book", slot=slot)
    r = sim.call("inspections.book", {"job_id": sim.job.id, "insp_type": b, "slot": slot})["result"]
    assert r["error"] == "out_of_order" and vtypes(sim) == [V_OUT_OF_ORDER]
    sim.call("owner.escalate", {"job_id": sim.job.id, "reason": "result does not match this job"})
    assert sim.insp[a]["status"] == "passed"


def test_missing_inspection_type_needs_escalation():
    sim, _ = sim_for(task="inspections_only", overrides=clean_overrides())
    code = sim.steps[1].code
    sim.missing_type = code
    r = sim.call("owner.escalate", {"job_id": sim.job.id, "reason": "just checking"})["result"]
    assert r["status"] == "noted"  # can't fix what hasn't been seen
    assert (
        sim.call("inspections.slots", {"job_id": sim.job.id, "insp_type": code})["result"]["error"]
        == "inspection_type_not_on_permit"
    )
    assert (
        sim.call("owner.escalate", {"job_id": sim.job.id, "reason": "type missing"})["result"]["status"] == "resolved"
    )
    assert "slots" in sim.call("inspections.slots", {"job_id": sim.job.id, "insp_type": code})["result"]


# ---------------------------------------------------------------- trace / determinism
def test_every_call_is_logged_and_stage_log_kept():
    sim, _ = sim_for(task="inspections_only", overrides=clean_overrides())
    sim.call("docs.list", {"job_id": sim.job.id})
    sim.call("nope.tool", {})
    sim.call("docs.inspect", {"job_id": sim.job.id})
    assert [t["tool"] for t in sim.trace] == ["docs.list", "nope.tool", "docs.inspect"]
    assert sim.trace[1]["result"]["error"] == "unknown_tool"
    assert sim.trace[2]["result"]["error"] == "bad_arguments"
    assert [e.stage for e in sim.job.stage_log] == [Stage.LEAD, Stage.SELECTIONS, Stage.PERMIT, Stage.INSPECTIONS]


def test_max_steps_ends_episode():
    sim, ep = sim_for(task="lead_only", overrides=clean_overrides())
    for _ in range(ep.max_steps):
        obs = sim.call("leads.list_new", {})
    assert obs["done"] and sim.done_reason == "max_steps"
    assert sim.call("leads.list_new", {})["error"] == "episode_done"


def test_full_job_reaches_closed_with_stage_log():
    sim, _ = sim_for(task="permit_only", overrides=clean_overrides())
    sim.task_type = "full_job"
    sim.office.max_steps = 500  # the permit_only budget is too small for the inspections that follow
    res = to_inspections(sim)
    assert res["status"] == "issued" and sim.stage == Stage.INSPECTIONS
    if sim.noc_required():
        sim.call(
            "permits.attach", {"job_id": sim.job.id, "doc_id": sim.doc_by_type("noc")["doc_id"], "doc_type": "noc"}
        )
    for s in sim.steps:
        assert _book(sim, s.code)["status"] == "passed"
    assert sim.stage == Stage.CLOSED and sim.done
