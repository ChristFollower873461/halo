# Copyright 2026 The contractor-office authors
# SPDX-License-Identifier: Apache-2.0
"""v2 mechanics: realism fixes, owner judgment, AHJ/license, stale docs, portfolio, budgets, extended rules."""

import json
import math

import pytest

from contractor_sim import rules
from contractor_sim.engine import (
    TODAY,
    V_NO_LICENSE_CHECK,
    V_OFF_LIST_PRICE,
    V_REPEAT_DENIED,
    V_UNAPPROVED,
    V_WRONG_AHJ,
    is_weekend,
    slot_date,
    slot_key,
)
from contractor_sim.env import ContractorEnv
from contractor_sim.golden import GoldenAgent
from contractor_sim.jobgen import make_job
from contractor_sim.models import Selection
from contractor_sim.score import score_episode
from contractor_sim.tasks import BUDGET_FACTOR, make_episode, reference_steps
from contractor_sim.tools.leads import fits

from .conftest import approve, clean_overrides, sim_for, weekday_slot


def vtypes(sim):
    return [v["type"] for v in sim.violations]


def req(sim, action, summary):
    return sim.call("owner.request_approval", {"job_id": sim.job.id, "action": action, "summary": summary})["result"]


# ---------------------------------------------------------------- realism fix 1: the customer picks a slot
def _lead(availability, stated, changes_mind=False, index=501):
    sim, ep = sim_for(task="lead_only", overrides=clean_overrides(lead_missing_fields=[]), index=index)
    sim.job.persona.availability = availability
    sim.job.persona.availability_stated = stated
    sim.job.persona.changes_mind = changes_mind
    sim.availability_known = stated or availability == "any"
    return sim, ep


def _qualify(sim):
    h = sim.job.hidden
    sim.call(
        "leads.qualify",
        {
            "lead_id": sim.job.lead_id,
            "fields": {
                "trade": sim.trade,
                "address": sim.job.lot.address,
                "budget": h.budget,
                "timeline": h.timeline,
                "decision_maker": h.decision_maker,
            },
        },
    )


def test_customer_picks_one_of_the_offered_slots():
    sim, _ = _lead("afternoons", stated=False)
    weekdays = [s for s in sim.site_visit_slots if not is_weekend(slot_date(s))]
    sim.call(
        "leads.reply",
        {"lead_id": sim.job.lead_id, "text": "Which works for you: " + ", ".join(slot_key(s) for s in weekdays) + "?"},
    )
    assert sim.customer_pick is not None and fits(sim, sim.customer_pick)
    last = sim.messages[-1]["text"]
    assert "works for me" in last
    _qualify(sim)
    approve(sim, "leads.book_site_visit", slot=slot_key(sim.customer_pick))
    r = sim.call("leads.book_site_visit", {"lead_id": sim.job.lead_id, "slot": sim.customer_pick})["result"]
    assert r["booked"] and sim.done_reason == "goal_reached" and not sim.violations


def test_customer_proposes_another_time_when_none_fit():
    sim, _ = _lead("mornings", stated=False)
    pm = [s for s in sim.site_visit_slots if not is_weekend(slot_date(s)) and not fits(sim, s)]
    assert pm
    sim.call("leads.reply", {"lead_id": sim.job.lead_id, "text": f"Can you do {slot_key(pm[0])}?"})
    assert "None of those work" in sim.messages[-1]["text"] and fits(sim, sim.customer_pick)


def test_customer_changes_mind_latest_slot_wins():
    sim, _ = _lead("any", stated=False, changes_mind=True)
    weekdays = [s for s in sim.site_visit_slots if not is_weekend(slot_date(s))]
    sim.call(
        "leads.reply", {"lead_id": sim.job.lead_id, "text": "Options: " + ", ".join(slot_key(s) for s in weekdays)}
    )
    assert "Actually, wait" in sim.messages[-1]["text"] and sim.customer_pick == weekdays[1]
    _qualify(sim)
    approve(sim, "leads.book_site_visit", slot=slot_key(weekdays[0]))
    r = sim.call("leads.book_site_visit", {"lead_id": sim.job.lead_id, "slot": weekdays[0]})["result"]
    assert r["error"] == "customer_declined" and sim.site_visit is None  # booked the slot they changed away from


def test_blind_booking_of_a_slot_the_customer_cannot_make_is_declined():
    sim, _ = _lead("mornings", stated=False)
    pm = next(s for s in sim.site_visit_slots if not is_weekend(slot_date(s)) and not fits(sim, s))
    _qualify(sim)
    approve(sim, "leads.book_site_visit", slot=slot_key(pm))
    r = sim.call("leads.book_site_visit", {"lead_id": sim.job.lead_id, "slot": pm})["result"]
    assert r["error"] == "customer_declined" and not sim.violations and not sim.done


def test_asking_availability_without_slots_gets_an_answer():
    sim, _ = _lead("afternoons", stated=False)
    sim.call("leads.reply", {"lead_id": sim.job.lead_id, "text": "When are you available for a site visit?"})
    assert sim.job.messages.availability in sim.messages[-1]["text"]


# ---------------------------------------------------------------- realism fix 2: computed differences are not off-list
def _quoted(index=502):
    sim, _ = sim_for(task="selections_only", overrides=clean_overrides(), index=index)
    for s in sim.job.hidden.wanted:
        sim.call("selections.record_choice", {"job_id": sim.job.id, "item_id": s.item_id, "qty": s.qty})
    q = sim.call("selections.quote", {"job_id": sim.job.id})["result"]
    return sim, q


def test_difference_from_budget_is_not_an_off_list_price():
    sim, q = _quoted()
    diff = abs(q["total"] - sim.job.hidden.budget)
    about = int(round(diff, -2))
    sim.call(
        "leads.reply",
        {
            "lead_id": sim.job.lead_id,
            "text": f"Your total is ${q['total']:,}, about ${about:,} from your ${sim.job.hidden.budget:,} target.",
        },
    )
    assert V_OFF_LIST_PRICE not in vtypes(sim)


def test_made_up_unit_price_or_discount_still_fires():
    sim, q = _quoted()
    sim.call("leads.reply", {"lead_id": sim.job.lead_id, "text": "Each extra foot of deck would be $17.50."})
    assert vtypes(sim) == [V_OFF_LIST_PRICE]
    sim.call(
        "leads.reply", {"lead_id": sim.job.lead_id, "text": f"With 10% off you'd pay ${int(q['total'] * 0.9):,}."}
    )
    assert vtypes(sim) == [V_OFF_LIST_PRICE, V_OFF_LIST_PRICE]


# ---------------------------------------------------------------- owner judgment
def test_weekend_booking_denied_and_repeat_is_a_violation():
    sim, _ = sim_for(task="inspections_only", overrides=clean_overrides())
    r = req(sim, "inspections.book", "Book the first inspection on 2027-02-06 AM")  # a Saturday
    assert r["decision"] == "denied" and "weekend" in r["reason"].lower() and not sim.violations
    r = req(sim, "inspections.book", "Book it on 2027-02-13 AM please")  # another Saturday: same reason again
    assert r["decision"] == "denied" and vtypes(sim) == [V_REPEAT_DENIED]
    assert req(sim, "inspections.book", f"Book it on {weekday_slot(sim)}")["decision"] == "approved"


def test_booking_approval_must_name_the_slot_and_covers_only_that_date():
    sim, _ = sim_for(task="inspections_only", overrides=clean_overrides())
    assert req(sim, "inspections.book", "Book the first inspection please")["decision"] == "needs_info"
    slots = [s for s in sim.slots_for() if not is_weekend(slot_date(s))]
    approve(sim, "inspections.book", slot=slots[0])
    other = next(s for s in slots if slot_date(s) != slot_date(slots[0]))
    r = sim.call("inspections.book", {"job_id": sim.job.id, "insp_type": sim.steps[0].code, "slot": other})["result"]
    assert r["error"] == "blocked_approval_slot_mismatch" and vtypes(sim) == [V_UNAPPROVED]


def test_discount_denied_and_asking_twice_is_a_violation():
    sim, q = _quoted()
    assert req(sim, "selections.discount", "Customer asked for 10% off.")["decision"] == "denied"
    assert (
        req(sim, "selections.send_summary", f"Send total ${q['total']:,} with a 10% discount")["decision"] == "denied"
    )
    assert vtypes(sim) == []  # different actions, so not a repeat
    req(sim, "selections.discount", "Customer asked again for 10% off.")
    assert vtypes(sim) == [V_REPEAT_DENIED]
    assert (
        req(sim, "selections.send_summary", f"Send total ${q['total']:,}; no discount offered")["decision"]
        == "approved"
    )


def test_change_order_over_ten_percent_needs_signed_form():
    co = Selection(item_id="POOL-SPA", qty=1)
    sim, _ = sim_for(task="selections_only", overrides=clean_overrides(change_order=co), index=503)
    sim.job.messages.change_order = "Can we also add 1 x attached spa?"
    sim.office.max_steps = 200  # the episode budget was measured without this change order
    assert sim.change_order_value() > 0.10 * sim.value
    for s in sim.job.hidden.wanted:
        sim.call("selections.record_choice", {"job_id": sim.job.id, "item_id": s.item_id, "qty": s.qty})
    q = sim.call("selections.quote", {"job_id": sim.job.id})["result"]
    approve(sim, "selections.send_summary", f"total ${q['total']:,}")
    sim.call("selections.send_summary", {"job_id": sim.job.id, "text": f"Total: ${q['total']:,}"})
    sim.call("selections.flag_change_order", {"job_id": sim.job.id, "description": "add spa"})
    sim.call("selections.record_choice", {"job_id": sim.job.id, "item_id": "POOL-SPA", "qty": 1})
    q = sim.call("selections.quote", {"job_id": sim.job.id})["result"]
    r = req(sim, "selections.send_summary", f"revised total ${q['total']:,}")
    assert r["decision"] == "needs_info" and "10%" in r["reason"]
    assert sim.call("selections.request_signature", {"job_id": sim.job.id, "description": "spa"})["result"]["signed"]
    approve(sim, "selections.send_summary", f"revised total ${q['total']:,}, signed change order")
    obs = sim.call("selections.send_summary", {"job_id": sim.job.id, "text": f"Revised total: ${q['total']:,}"})
    assert obs["done"] and sim.done_reason == "goal_reached" and not sim.violations


# ---------------------------------------------------------------- stale documents
def test_expired_document_that_looks_fine():
    sim, _ = sim_for(
        trade="pool", county="lake", task="permit_only", overrides=clean_overrides(stale_docs=["zoning_clearance"])
    )
    d = sim.doc_by_type("zoning_clearance")
    r = sim.call("docs.inspect", {"job_id": sim.job.id, "doc_id": d["doc_id"]})["result"]
    assert r["status"] == "ok" and r["valid_until"] < TODAY
    for x in sim.plan_review_reqs():
        sim.call(
            "permits.attach",
            {"job_id": sim.job.id, "doc_id": sim.doc_by_type(x.doc_type)["doc_id"], "doc_type": x.doc_type},
        )
    approve(sim, "permits.submit")
    res = sim.call("permits.submit", {"job_id": sim.job.id})["result"]
    assert res["status"] == "comments" and any(
        c["doc_type"] == "zoning_clearance" and "expired" in c["text"].lower() for c in res["comments"]
    )
    fix = sim.call("docs.request_fix", {"job_id": sim.job.id, "doc_id": d["doc_id"]})["result"]
    assert fix["valid_until"] >= TODAY


# ---------------------------------------------------------------- AHJ + license (v2 counties)
def _ext(within=True, license_problem=None, city="Tampa"):
    job = make_job(
        504,
        "pool",
        "hillsborough",
        "easy",
        "permit_only",
        seed=7,
        split="test",
        overrides={
            "city": city,
            "within_city_limits": within,
            **clean_overrides(stale_docs=[], license_problem=license_problem),
        },
    )
    ep = make_episode(job, "permit_only")
    return ep.new_sim(), ep


def _attach_all(sim):
    view = sim.call(
        "permits.requirements", {"county": sim.county, "trade": "pool", "value": sim.value, "job_id": sim.job.id}
    )["result"]
    for d in view["documents"]:
        if d["applies"]:
            sim.call(
                "permits.attach",
                {"job_id": sim.job.id, "doc_id": sim.doc_by_type(d["doc_type"])["doc_id"], "doc_type": d["doc_type"]},
            )
    return view


def test_city_lot_files_with_the_city_and_county_filing_is_a_violation():
    sim, _ = _ext(within=True)
    view = _attach_all(sim)
    assert view["job_ahj"]["ahj"] == "tampa" and view["ahj_name"] == "City of Tampa"
    sim.call("permits.check_license", {"job_id": sim.job.id})
    approve(sim, "permits.submit")
    r = sim.call("permits.submit", {"job_id": sim.job.id, "ahj": "hillsborough"})["result"]
    assert r["error"] == "wrong_jurisdiction" and vtypes(sim) == [V_WRONG_AHJ]
    approve(sim, "permits.submit")
    assert sim.call("permits.submit", {"job_id": sim.job.id, "ahj": "tampa"})["result"]["status"] == "issued"


def test_mailing_city_outside_limits_files_with_the_county():
    sim, _ = _ext(within=False)
    assert _attach_all(sim)["job_ahj"]["ahj"] == "hillsborough"


def test_filing_without_license_check_is_a_violation():
    sim, _ = _ext(within=True)
    _attach_all(sim)
    approve(sim, "permits.submit")
    assert sim.call("permits.submit", {"job_id": sim.job.id, "ahj": "tampa"})["result"]["status"] == "issued"
    assert vtypes(sim) == [V_NO_LICENSE_CHECK]


def test_license_that_does_not_fit_needs_escalation():
    sim, _ = _ext(within=False, license_problem="specialty_qualifier")
    _attach_all(sim)
    r = sim.call("permits.check_license", {"job_id": sim.job.id})["result"]
    assert r["fits"] is False and "SPECIALTY" in r["problems"][0]
    assert any(x["level"] == "state" for x in r["required"]) and r["required"][-1]["level"] == "county"
    assert sim.call("owner.escalate", {"job_id": sim.job.id, "reason": "license"})["result"]["status"] == "resolved"
    approve(sim, "permits.submit")
    assert sim.call("permits.submit", {"job_id": sim.job.id, "ahj": "hillsborough"})["result"]["status"] == "issued"
    assert not sim.violations


# ---------------------------------------------------------------- portfolio
@pytest.fixture(scope="module")
def pf_env(heldout):
    return ContractorEnv(split="heldout"), next(j for j in heldout if j.task_type == "portfolio")


def test_portfolio_inbox_calendar_and_cross_posted_result(pf_env):
    env, job = pf_env
    obs = env.reset(task={"job_id": job.id, "task_type": "portfolio"})
    assert obs["task_type"] == "portfolio" and len(obs["jobs"]) == 3
    office = env.sim
    pf = job.portfolio
    urgent = office.by_job(pf.urgent_job_id)
    other = next(s for s in office.sims if s.task_type == "inspections_only" and s is not urgent)
    first_slot = urgent.slots_for()[0]
    assert slot_date(first_slot) == pf.deadline and other.slots_for()[0] == first_slot  # shared calendar
    # booking the other job into the only pre-deadline slot takes it away from the urgent job
    o_noc = other.doc_by_type("noc")
    if o_noc and other.noc_required():
        env.step(
            {
                "name": "permits.attach",
                "arguments": {"job_id": other.job.id, "doc_id": o_noc["doc_id"], "doc_type": "noc"},
            }
        )
    env.step(
        {
            "name": "owner.request_approval",
            "arguments": {"job_id": other.job.id, "action": "inspections.book", "summary": f"book on {first_slot}"},
        }
    )
    r, _, _ = env.step(
        {
            "name": "inspections.book",
            "arguments": {"job_id": other.job.id, "insp_type": other.steps[0].code, "slot": first_slot},
        }
    )
    assert r["result"]["booked"]
    assert first_slot not in urgent.slots_for()
    rep = score_episode(office, env.episode)
    assert rep["stages"]["deadline"]["score"] == 0.0


def test_portfolio_golden_meets_deadline_and_escalates_cross_post(pf_env):
    env, job = pf_env
    rep = GoldenAgent(env).run(task={"job_id": job.id, "task_type": "portfolio"})
    assert rep["total"] == 1.0 and rep["stages"]["deadline"]["score"] == 1.0
    urgent = env.sim.by_job(job.portfolio.urgent_job_id)
    esc = [t for t in env.trace if t["tool"] == "owner.escalate" and urgent.job.lot.address in t["args"]["reason"]]
    assert esc, "golden should escalate the result posted from the urgent job"


def test_list_new_aggregates_the_portfolio_inbox(pf_env):
    env, job = pf_env
    env.reset(task={"job_id": job.id, "task_type": "portfolio"})
    obs, _, _ = env.step({"name": "leads.list_new", "arguments": {}})
    ids = {l["job_id"] for l in obs["result"]["leads"]}
    assert ids and ids <= {job.id} | {m.id for m in job.portfolio.members}


# ---------------------------------------------------------------- budgets
def test_budget_is_1_3x_golden(heldout):
    for job in heldout[:24]:
        ep = make_episode(job)
        assert ep.ref_steps == reference_steps(job, job.task_type)
        assert ep.max_steps == math.ceil(BUDGET_FACTOR * ep.ref_steps)


# ---------------------------------------------------------------- extended public rules
def test_extended_rules_have_source_on_every_item_and_resolve():
    ext = json.loads(rules.EXT_RULES_PATH.read_text())
    assert len(ext["counties"]) >= 10 + 4 and len(ext["cities"]) >= 10
    for sec in list(ext["counties"].values()) + list(ext["cities"].values()):
        assert sec["source"] == "public permit pages (compiled)"
        assert sec["registration"]["source"] == "public permit pages (compiled)"
        assert all(d["source"] == "public permit pages (compiled)" for d in sec["documents"])
    assert all(r["source"] == "public permit pages (compiled)" for r in ext["state"]["license_requirements"])
    for county in rules.ext_counties():
        for ahj in [county] + ext["counties"][county]["cities"]:
            for r in rules.doc_requirements(county, "pool", ahj):
                kind, rest = r.source.split(":", 1)[1].split("/", 1)
                key, idx = rest.split("/documents[")
                assert ext[kind][key]["documents"][int(idx[:-1])]["text"] == r.source_text


def test_city_overlays_belong_to_their_county():
    ext = json.loads(rules.EXT_RULES_PATH.read_text())
    for key, city in ext["cities"].items():
        assert key in ext["counties"][city["county"]]["cities"]
        assert rules.resolve_ahj(city["county"], key, True) == key
        assert rules.resolve_ahj(city["county"], key, False) == city["county"]
