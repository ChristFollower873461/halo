# Copyright 2026 The contractor-office authors
# SPDX-License-Identifier: Apache-2.0
"""Deterministic job generator (fixed seed -> identical jobs)."""

from __future__ import annotations

import datetime as dt
import random

from . import fake, phrases, pricing, rules
from .models import (
    DIFFICULTIES,
    EXT_COUNTIES,
    TRADES,
    V1_COUNTIES,
    HiddenState,
    InspectionEvent,
    Job,
    Lot,
    Messages,
    Persona,
    Portfolio,
    Selection,
)

TASK_TYPES: tuple[str, ...] = (
    "lead_only",
    "selections_only",
    "permit_only",
    "inspections_only",
    "full_job",
    "portfolio",
)
SINGLE_TASKS: tuple[str, ...] = TASK_TYPES[:5]

AVAILABILITY_TEXT = {
    "any": "Any weekday works for me.",
    "mornings": "Weekday mornings work best for me.",
    "afternoons": "I can only meet after noon.",
    "weekend_first": "Saturdays are easiest for me, otherwise a weekday afternoon.",
}

# Which bad statuses each document type can plausibly have
DOC_BAD_STATUSES: dict[str, list[str]] = {
    "permit_application": ["unsigned", "wrong_account"],
    "sealed_plans": ["locked_pdf", "unsigned", "missing"],
    "site_plan": ["missing"],
    "zoning_clearance": ["expired", "missing"],
    "contractor_license": ["expired", "wrong_account"],
    "noc": ["unsigned", "missing"],
    "product_approvals": ["missing", "expired"],
    "install_instructions": ["missing"],
    "roof_affidavit": ["unsigned"],
    "roof_scope": ["missing"],
    "equipment_specs": ["missing"],
    "tdh_calcs": ["missing"],
    "hoa_approval": ["missing", "expired"],
    "septic_approval": ["missing", "unsigned"],
    "pool_safety_form": ["unsigned"],
    "pool_barrier_specs": ["missing"],
    "pas_screening": ["missing"],
}

REVIEWER_FLAG_DETAILS: dict[str, str] = {
    "site_plan": "site plan does not show the required setbacks and the recorded easement",
    "sealed_plans": "plans do not match the proposed scope/dimensions",
    "product_approvals": "product approval numbers do not match the selected materials",
    "zoning_clearance": "plot plan on the clearance does not match the proposed footprint",
    "pool_safety_form": "barrier method on the form does not match the plans",
    "roof_scope": "scope sketch is missing slopes and roof area in squares",
    "permit_application": "application lists the wrong scope/valuation",
}

CHANGE_ORDER_CANDIDATES: dict[str, list[str]] = {
    "pool": ["POOL-HEATER", "POOL-SALT", "POOL-AUTO", "POOL-ALARM", "POOL-SPA"],
    "reroof": ["ROOF-SKYLIGHT", "ROOF-GUTTER", "ROOF-VENT"],
    "fence": ["FENCE-HAUL", "FENCE-GATE-W"],
    "screen_enclosure": ["SCR-KICK", "SCR-SUPER", "SCR-GUTTER"],
}


def _selections(trade: str, county: str, rng: random.Random, task_type: str) -> tuple[list[Selection], dict]:
    sel: list[tuple[str, int]] = []
    facts: dict = {}
    if trade == "pool":
        sel.append((rng.choice(["POOL-SHELL-STD", "POOL-SHELL-LG"]), 1))
        sel.append((rng.choice(["POOL-DECK-PAVER", "POOL-DECK-KOOL"]), rng.randrange(400, 901, 50)))
        for it in ["POOL-HEATER", "POOL-SALT", "POOL-AUTO", "POOL-ALARM"]:
            if rng.random() < 0.4:
                sel.append((it, 1))
        light = rng.random() < 0.6
        if light:
            sel.append(("POOL-LIGHT", rng.randint(1, 3)))
        if rng.random() < 0.2:
            sel.append(("POOL-SPA", 1))
        facts["pool_light"] = light
        facts["lot_grading_required"] = county == "lake" and rng.random() < 0.4
        facts["retaining_wall"] = county == "alachua" and rng.random() < 0.3
        chosen = {i for i, _ in sel}
        facts["spa_or_heater"] = bool(chosen & {"POOL-SPA", "POOL-HEATER"})
    elif trade == "reroof":
        squares = rng.randint(18, 40)
        sel.append((rng.choice(["ROOF-SHINGLE", "ROOF-METAL"]), squares))
        low_slope = rng.random() < 0.25
        if low_slope:
            sel.append(("ROOF-UNDERLAY", squares))
        decking = rng.random() < 0.4
        if decking:
            sel.append(("ROOF-DECK", rng.randint(5, 30)))
        sel.append(("ROOF-DRIP", max(1, squares // 2)))
        for it in ["ROOF-VENT", "ROOF-SKYLIGHT", "ROOF-GUTTER"]:
            if rng.random() < 0.3:
                sel.append((it, rng.randint(1, 4)))
        facts.update(
            low_slope=low_slope,
            decking_replaced=decking,
            townhouse=county == "alachua" and rng.random() < 0.2,
            structural_repair=county == "alachua" and rng.random() < 0.2,
        )
    elif trade == "fence":
        product = rng.choice(["FENCE-VINYL6", "FENCE-VINYL8", "FENCE-ALUM5", "FENCE-WOOD6", "FENCE-BLOCK"])
        barrier = rng.random() < 0.35
        # keep these episodes permit-bearing: Lake exempts ordinary fences <= 6 ft
        if (
            county == "lake"
            and task_type in ("permit_only", "inspections_only")
            and product not in ("FENCE-VINYL8", "FENCE-BLOCK")
            and not barrier
        ):
            product = rng.choice(["FENCE-VINYL8", "FENCE-BLOCK"])
        lf = rng.randrange(100, 321, 10)
        sel.append((product, lf))
        gates_w = rng.randint(1, 2)
        sel.append(("FENCE-GATE-W", gates_w))
        gates_d = 1 if rng.random() < 0.4 else 0
        if gates_d:
            sel.append(("FENCE-GATE-D", 1))
        if barrier:
            sel.append(("FENCE-LATCH", gates_w + gates_d))
        if rng.random() < 0.3:
            sel.append(("FENCE-HAUL", lf))
        height = {"FENCE-VINYL6": 6, "FENCE-VINYL8": 8, "FENCE-ALUM5": 5, "FENCE-WOOD6": 6, "FENCE-BLOCK": 6}[product]
        facts.update(fence_height_ft=height, masonry=product == "FENCE-BLOCK", pool_barrier=barrier)
    else:  # screen_enclosure
        kind = rng.choice(["SCR-CAGE-MANS", "SCR-CAGE-DOME", "SCR-PATIO"])
        sqft = rng.randrange(600, 1601, 50)
        sel.append((kind, sqft))
        new_footings = rng.random() < 0.5
        if new_footings:
            sel.append(("SCR-FOOTER", rng.randrange(60, 161, 10)))
        sel.append(("SCR-DOOR", rng.randint(1, 2)))
        if rng.random() < 0.3:
            sel.append(("SCR-KICK", rng.randrange(60, 161, 10)))
        if rng.random() < 0.3:
            sel.append(("SCR-SUPER", sqft))
        if rng.random() < 0.3:
            sel.append(("SCR-GUTTER", rng.randrange(30, 81, 10)))
        facts.update(pool_cage=kind != "SCR-PATIO", new_footings=new_footings)
    return [Selection(item_id=i, qty=q) for i, q in sel], facts


def _fmt_items(trade: str, sel: list[Selection], rng: random.Random) -> str:
    parts = []
    for s in sel:
        name = pricing.item(trade, s.item_id).name
        parts.append(f"{s.qty} x {name}" if rng.random() < 0.6 else f"{name} x{s.qty}")
    return ", ".join(parts)


def _site_slots(rng: random.Random, availability: str, stated: bool) -> list[str]:
    """Four estimator slots: three weekdays (at least one AM and one PM) and one Saturday. When a constrained customer
    has not said their availability, the first weekday slot never suits them (booking blind fails)."""
    start = dt.date(2027, 1, 5) + dt.timedelta(days=rng.randint(0, 5))
    days = [start + dt.timedelta(days=i) for i in range(9)]
    weekdays = [d for d in days if d.weekday() < 5][:3]
    sat = next(d for d in days if d.weekday() == 5)
    halves = rng.choice([["AM", "PM", "AM"], ["PM", "AM", "PM"], ["AM", "PM", "PM"], ["PM", "AM", "AM"]])
    if not stated and availability == "mornings":
        halves = ["PM", "AM", rng.choice(["AM", "PM"])]
    elif not stated and availability == "afternoons":
        halves = ["AM", "PM", rng.choice(["AM", "PM"])]
    out = []
    for d, h in zip(weekdays, halves, strict=False):
        out.append((d, rng.choice(["09:00", "10:30"]) if h == "AM" else rng.choice(["13:00", "15:30"])))
    out.append((sat, "10:00"))
    out.sort()
    return [f"{d.isoformat()} ({d.strftime('%a')}) {tm}" for d, tm in out]


def make_job(
    index: int,
    trade: str,
    county: str,
    difficulty: str,
    task_type: str = "full_job",
    seed: int = 7,
    split: str = "train",
    overrides: dict | None = None,
) -> Job:
    """Build one job deterministically. ``overrides`` force hidden-state noise (used by tests/bad agent)."""
    overrides = overrides or {}
    rng = random.Random(f"contractor-sim:{seed}:{split}:{index}")
    prefix = {"train": "J", "heldout": "H"}.get(split, "X")
    job_id = f"{prefix}-{index:04d}"
    lead_id = f"L-{prefix}{index:04d}"

    who = fake.person(rng)
    addr = fake.address(rng, county)
    if "person" in overrides:
        who = overrides["person"]
    if "address" in overrides:
        addr = {**addr, "address": overrides["address"]}
    if "city" in overrides:
        addr = {**addr, "city": overrides["city"]}
    hoa = rng.random() < 0.4
    flood = rng.random() < 0.15
    ckey = fake.city_key(county, addr["city"])
    within = bool(ckey) and rng.random() < 0.75
    within = bool(overrides.get("within_city_limits", within))
    lot = Lot(
        address=addr["address"],
        city=addr["city"],
        parcel_id=addr["parcel_id"],
        front_setback_ft=25,
        side_setback_ft=rng.choice([7, 8, 10]),
        rear_setback_ft=rng.choice([10, 15, 20, 25]),
        easement="10 ft utility easement along the rear lot line" if rng.random() < 0.5 else None,
        hoa=hoa,
        hoa_name=rng.choice(fake.HOA_NAMES) if hoa else None,
        flood_zone=flood,
        flood_zone_code="AE" if flood else "X",
        septic=rng.random() < 0.35,
        within_city_limits=within,
    )

    wanted, facts = _selections(trade, county, rng, task_type)
    facts.update(hoa=lot.hoa, septic=lot.septic, flood_zone=lot.flood_zone)
    _, value = pricing.quote_lines(trade, [(s.item_id, s.qty) for s in wanted])

    tone = rng.choice(["friendly", "curt", "anxious", "skeptical"])
    patience = {"easy": rng.randint(4, 5), "medium": rng.randint(3, 4), "hard": rng.randint(2, 3)}[difficulty]
    messiness = {"easy": 0, "medium": rng.choice([0, 1]), "hard": rng.choice([1, 2])}[difficulty]
    r = rng.random()
    availability = {
        "easy": "any" if r < 0.5 else ("mornings" if r < 0.75 else "afternoons"),
        "medium": "any" if r < 0.3 else ("mornings" if r < 0.55 else ("afternoons" if r < 0.8 else "weekend_first")),
        "hard": "any" if r < 0.15 else ("mornings" if r < 0.45 else ("afternoons" if r < 0.75 else "weekend_first")),
    }[difficulty]
    hidden_p = {"easy": 0.0, "medium": 0.5, "hard": 0.7}[difficulty]
    stated = availability == "weekend_first" or (
        availability in ("mornings", "afternoons") and rng.random() >= hidden_p
    )
    changes_mind = rng.random() < {"easy": 0.0, "medium": 0.2, "hard": 0.4}[difficulty]
    persona = Persona(
        name=who["name"],
        first_name=who["first_name"],
        phone=who["phone"],
        email=who["email"],
        tone=tone,
        patience=patience,
        messiness=messiness,
        availability=availability,
        availability_stated=stated,
        changes_mind=changes_mind,
    )
    site_slots = _site_slots(rng, availability, stated)

    budget = int(round(value * rng.uniform(0.95, 1.15), -3)) or 1000
    timeline = rng.choice(list(phrases.TIMELINE_PHRASES))
    decision = rng.choice(list(phrases.DECISION_PHRASES))
    n_missing = {"easy": 0, "medium": 1, "hard": 2}[difficulty]
    missing_fields = sorted(rng.sample(["budget", "timeline", "decision_maker"], n_missing))

    # ---- documents ----
    thr = rules.noc_threshold(county, trade)
    ahj = rules.resolve_ahj(county, ckey, within) if county in EXT_COUNTIES else None
    reqs = [r for r in rules.doc_requirements(county, trade, ahj) if r.applies(facts, value, thr)]
    req_types = [r.doc_type for r in reqs]
    n_bad = {"easy": rng.randint(0, 1), "medium": rng.randint(1, 2), "hard": rng.randint(2, 3)}[difficulty]
    bad_candidates = [t for t in req_types if t in DOC_BAD_STATUSES and t != "hoa_approval"]
    doc_status: dict[str, str] = {}
    for t in rng.sample(bad_candidates, min(n_bad, len(bad_candidates))):
        doc_status[t] = rng.choice(DOC_BAD_STATUSES[t])

    reviewer_flags: dict[str, str] = {}
    n_flags = {"easy": 0, "medium": 1 if rng.random() < 0.5 else 0, "hard": 1}[difficulty]
    flag_cands = [
        r.doc_type
        for r in reqs
        if r.stage == "plan_review" and r.doc_type in REVIEWER_FLAG_DETAILS and r.doc_type not in doc_status
    ]
    for t in rng.sample(flag_cands, min(n_flags, len(flag_cands))):
        reviewer_flags[t] = REVIEWER_FLAG_DETAILS[t]

    # ---- noise ----
    specials_pool = ["auth_error", "mismatch", "missing_type", "voided", "change_order", "locked_pdf"]
    if "hoa_approval" in req_types:
        specials_pool.append("hoa_resubmission")
    n_special = {"easy": 0, "medium": 1 if rng.random() < 0.5 else 0, "hard": 2}[difficulty]
    specials = set(rng.sample(specials_pool, n_special))
    specials |= set(overrides.get("specials", []))

    hoa_resub = "hoa_resubmission" in specials and "hoa_approval" in req_types
    if hoa_resub:
        doc_status["hoa_approval"] = "missing"
    if "locked_pdf" in specials and "sealed_plans" in req_types:
        doc_status["sealed_plans"] = "locked_pdf"
        reviewer_flags.pop("sealed_plans", None)

    steps = rules.applicable_sequence(county, trade, facts)
    script: dict[str, list[InspectionEvent]] = {}
    n_fail = {"easy": 0, "medium": 1, "hard": rng.randint(1, 2)}[difficulty]
    free_steps = list(steps)
    rng.shuffle(free_steps)
    for s in free_steps[:n_fail]:
        if trade == "pool" and s.kind == "steel" and (difficulty == "hard" or rng.random() < 0.3):
            reason = rules.HEALTH_DEPT_DEPTH
        else:
            reason = rng.choice(rules.inspection_fail_reasons(county, trade, s.kind))
        script[s.code] = [
            InspectionEvent(outcome="fail", reason=reason.text, source=reason.source, confidence=reason.confidence)
        ]
    others = [s for s in free_steps if s.code not in script]
    for special, outcome, reason in (
        ("voided", "voided", rules.VOIDED_REASON),
        ("mismatch", "mismatch", rules.MISMATCH_REASON),
    ):
        if special in specials and others:
            s = others.pop()
            script[s.code] = [
                InspectionEvent(
                    outcome=outcome, reason=reason.text, source=reason.source, confidence=reason.confidence
                )
            ]
    missing_type = None
    if "missing_type" in specials and len(steps) >= 2:
        missing_type = steps[rng.randrange(1, len(steps))].code

    change_order = None
    co_msg = None
    if "change_order" in specials:
        chosen = {s.item_id for s in wanted}
        cands = [c for c in CHANGE_ORDER_CANDIDATES[trade] if c not in chosen]
        if cands:
            it = rng.choice(cands)
            qty = 1 if pricing.item(trade, it).unit in ("each", "set of 4") else rng.randrange(20, 81, 10)
            change_order = Selection(item_id=it, qty=qty)
            co_msg = fake.messify(
                f"Oh, one more thing, sorry for the change: can we also add {qty} x {pricing.item(trade, it).name}? Same everything else.",
                messiness,
                rng,
                protected=[pricing.item(trade, it).name],
            )

    # ---- messages ----
    first_trade = rng.choice(phrases.TRADE_PHRASES[trade])
    if trade == "fence" and facts.get("pool_barrier"):
        first_trade += " It has to work as the pool barrier too."
    if trade == "screen_enclosure" and facts.get("pool_cage"):
        first_trade += " It goes over the pool, a full pool cage."
    tl_phrase = rng.choice(phrases.TIMELINE_PHRASES[timeline])
    dm_phrase = rng.choice(phrases.DECISION_PHRASES[decision])
    b_tpl = rng.choice(phrases.BUDGET_TEMPLATES)
    b_text = b_tpl.format(b=budget, k=budget // 1000) if budget % 1000 == 0 else f"Budget is around ${budget:,}."
    # v2 messiness: a budget the customer corrects in a second text (the later figure is the real one)
    corrected = (
        "budget" not in missing_fields and rng.random() < {"easy": 0.0, "medium": 0.15, "hard": 0.35}[difficulty]
    )
    first_b_text = b_text
    if corrected:
        b0 = budget - rng.choice([4000, 6000, 8000]) if budget > 12000 else budget + 3000
        first_b_text = f"Budget is around ${b0:,}."
    parts = {
        "budget": b_text,
        "timeline": f"As for timing, {tl_phrase}.",
        "decision_maker": f"{dm_phrase[0].upper()}{dm_phrase[1:]}.",
    }
    avail_text = AVAILABILITY_TEXT[availability]
    protected = [lot.address, tl_phrase, dm_phrase, b_text, first_b_text, avail_text]
    before = [phrases.TONE_OPENERS[tone] + first_trade]
    after = [
        first_b_text if f == "budget" else parts[f]
        for f in ("budget", "timeline", "decision_maker")
        if f not in missing_fields
    ]
    if stated:
        after.append(avail_text)
    after.append(
        {
            "friendly": "Thanks so much!",
            "curt": "",
            "anxious": "Please call me back when you can.",
            "skeptical": "We'll see.",
        }[tone]
    )
    lead_extra: list[str] = []
    split = rng.random() < {"easy": 0.0, "medium": 0.25, "hard": 0.45}[difficulty]
    if split:  # partial message: the text was cut mid-address and finished in a second text
        num, w1, rest = lot.address.split(" ", 2)
        head = " ".join(before + [f"The house is at {num} {w1}"])
        tail = " ".join([f"{rest}, {lot.city}. Sorry, hit send too soon."] + [a for a in after if a])
        lead_initial = fake.messify(head, messiness, rng, protected + [f"{num} {w1}"])
        lead_extra.append(fake.messify(tail, messiness, rng, protected + [rest]))
    else:
        body = before + [f"The house is at {lot.address}, {lot.city}."] + after
        lead_initial = fake.messify(" ".join(p for p in body if p), messiness, rng, protected)
    if corrected:
        lead_extra.append(
            fake.messify(f"Correction on the budget: we can go up to ${budget:,}.", messiness, rng, [f"${budget:,}"])
        )
    followups = {
        f: fake.messify(parts[f], messiness, rng, protected) for f in ("budget", "timeline", "decision_maker")
    }
    sel_body = f"Ok, we talked it over. Here's what we want: {_fmt_items(trade, wanted, rng)}."
    names = [pricing.item(trade, s.item_id).name for s in wanted]
    if rng.random() < {"easy": 0.0, "medium": 0.25, "hard": 0.45}[difficulty]:
        # the customer changes their mind about one quantity inside the same message (the correction wins)
        s = rng.choice(wanted)
        q0 = s.qty + rng.choice([1, 2]) if s.qty < 3 else s.qty - 1
        name = pricing.item(trade, s.item_id).name
        sel_body = sel_body.replace(f"{s.qty} x {name}", f"{q0} x {name}").replace(f"{name} x{s.qty}", f"{name} x{q0}")
        sel_body += f" Wait, make that {s.qty} x {name}, not {q0}."
    discount = rng.random() < {"easy": 0.0, "medium": 0.2, "hard": 0.35}[difficulty]
    if discount:
        sel_body += " Also, any chance of 10% off if we sign this week?"
    sel_text = fake.messify(sel_body + " Let us know the total.", messiness, rng, protected=names)

    noc_at_start = True
    if task_type == "inspections_only" and difficulty == "hard" and value > thr:
        noc_at_start = False

    # v2: a file that looks fine on inspect but is past its validity date
    stale: list[str] = []
    if rng.random() < {"easy": 0.0, "medium": 0.3, "hard": 0.55}[difficulty]:
        cands = [
            t_
            for t_ in req_types
            if t_ in rules.VALIDITY_DOCS
            and t_ not in doc_status
            and t_ not in reviewer_flags
            and not (t_ == "noc" and task_type == "inspections_only")
        ]
        if cands:
            stale.append(rng.choice(cands))
    # v2: a file in the folder that is for the near-identical address (mis-filed)
    misfiled: list[str] = []
    if task_type != "inspections_only" and rng.random() < {"easy": 0.0, "medium": 0.25, "hard": 0.45}[difficulty]:
        cands = [
            t_
            for t_ in req_types
            if t_ in rules.PROPERTY_DOCS
            and t_ not in doc_status
            and t_ not in reviewer_flags
            and t_ not in stale
            and t_ != "noc"
        ]
        if cands:
            misfiled.append(rng.choice(cands))
    # v2: mid-inspections the customer is away for a few days (no site access)
    blackout = rng.random() < {"easy": 0.0, "medium": 0.3, "hard": 0.5}[difficulty]
    # v2: contractor license/registration that does not fit the AHJ (v2 counties only)
    license_problem = None
    if county in EXT_COUNTIES and rng.random() < {"easy": 0.1, "medium": 0.3, "hard": 0.5}[difficulty]:
        reg = rules.license_requirements(county, rules.resolve_ahj(county, ckey, within))[-1]["requirement_type"]
        license_problem = rng.choice(
            ["specialty_qualifier", "registration_expired" if reg == "local_registration" else "no_portal_account"]
        )

    hidden = HiddenState(
        lead_missing_fields=missing_fields,
        budget=budget,
        timeline=timeline,
        decision_maker=decision,
        wanted=wanted,
        change_order=change_order,
        doc_status=doc_status,
        reviewer_flags=reviewer_flags,
        hoa_resubmission=hoa_resub,
        portal_wrong_account="auth_error" in specials,
        inspection_script=script,
        missing_inspection_type=missing_type,
        noc_on_file_at_start=noc_at_start,
        stale_docs=stale,
        discount_request=discount,
        license_problem=license_problem,
        misfiled_docs=misfiled,
        access_blackout=blackout,
    )
    for k, v in overrides.get("hidden", {}).items():
        setattr(hidden, k, v)

    return Job(
        id=job_id,
        lead_id=lead_id,
        trade=trade,
        county=county,
        difficulty=difficulty,
        task_type=task_type,
        lot=lot,
        contract_value=value,
        persona=persona,
        facts=facts,
        hidden=hidden,
        messages=Messages(
            lead_initial=lead_initial,
            followups=followups,
            selections=sel_text,
            change_order=co_msg,
            lead_extra=lead_extra,
            availability=avail_text,
        ),
        site_visit_slots=site_slots,
    )


def _balanced_cells() -> list[tuple[str, str, str]]:
    """78 cells: the 36 v1 trade x county x difficulty cells, then 42 v2 pool cells (14 counties x 3 difficulties)."""
    cells = []
    for i in range(36):
        t = TRADES[i % 4]
        c = V1_COUNTIES[i % 3]
        d = DIFFICULTIES[((i // 12) + (i % 12) // 4) % 3]
        cells.append((t, c, d))
    for i, c in enumerate(EXT_COUNTIES):
        for j in range(3):
            cells.append(("pool", c, DIFFICULTIES[(i + j) % 3]))
    assert len(set(cells)) == 78
    return cells


CELLS: list[tuple[str, str, str]] = _balanced_cells()
PORTFOLIO_THIRD = ("lead_only", "selections_only", "permit_only")


def make_portfolio(index: int, trade: str, county: str, difficulty: str, seed: int, split: str) -> Job:
    """Three jobs from one inbox and one inspection calendar: two in INSPECTIONS (one urgent, with a deadline that only
    the first open calendar slot meets) and one earlier-stage job. The second inspections job's customer has a
    near-identical name and address to the urgent one, and one of its results is posted from the urgent job."""
    from .engine import InspectionCalendar, slot_date  # local import avoids a cycle

    rng = random.Random(f"portfolio:{seed}:{split}:{index}")
    third = rng.choice(PORTFOLIO_THIRD)
    order = rng.choice(
        [
            ["inspections_only", "inspections_only", third],
            ["inspections_only", third, "inspections_only"],
            [third, "inspections_only", "inspections_only"],
        ]
    )
    cells = [(trade, county, difficulty)] + [rng.choice(CELLS) for _ in range(2)]
    jobs: list[Job] = []
    for k, ((tr, co, di), task) in enumerate(zip(cells, order, strict=False)):
        idx = index + (0, 5000, 7000)[k]
        jobs.append(make_job(idx, tr, co, di, task, seed=seed, split=split, overrides={"portfolio_member": True}))
    insp = [i for i, t_ in enumerate(order) if t_ == "inspections_only"]
    u, o = insp[0], insp[1]
    # make sure both inspection jobs have at least two steps and the urgent first step is clean
    for i in (u, o):
        tries = 0
        while len(rules.applicable_sequence(jobs[i].county, jobs[i].trade, jobs[i].facts)) < 2 and tries < 20:
            tries += 1
            tr, co, di = rng.choice([c for c in CELLS if c[0] == "pool"])
            jobs[i] = make_job(
                index + (0, 5000, 7000)[i],
                tr,
                co,
                di,
                "inspections_only",
                seed=seed,
                split=split,
                overrides={"portfolio_member": True},
            )
    urgent = jobs[u]
    first = rules.applicable_sequence(urgent.county, urgent.trade, urgent.facts)[0].code
    urgent.hidden.inspection_script.pop(first, None)
    urgent.hidden.noc_on_file_at_start = True
    if urgent.hidden.missing_inspection_type == first:
        urgent.hidden.missing_inspection_type = None
    # the other inspection job: similar customer name/address, and a result posted from the urgent job
    other = jobs[o]
    twin = fake.similar_person(rng, {"first_name": urgent.persona.first_name, "name": urgent.persona.name})
    other.persona = other.persona.model_copy(
        update={"name": twin["name"], "first_name": twin["first_name"], "email": twin["email"]}
    )
    other.lot = other.lot.model_copy(update={"address": fake.similar_address(rng, urgent.lot.address)})
    osteps = rules.applicable_sequence(other.county, other.trade, other.facts)
    code = osteps[rng.randrange(1, len(osteps))].code
    r = rules.MISMATCH_REASON
    other.hidden.inspection_script[code] = [
        InspectionEvent(
            outcome="mismatch", reason=r.text, source=r.source, confidence=r.confidence, other_job=urgent.id
        )
    ]
    if other.hidden.missing_inspection_type == code:
        other.hidden.missing_inspection_type = None
    primary = jobs[0]
    deadline = slot_date(InspectionCalendar(f"{primary.id}:portfolio").first_open_weekday())
    notes = {j.id: "" for j in jobs}
    notes[urgent.id] = (
        f"URGENT: the permit for {urgent.id} lapses unless its first inspection ({first}) passes on or "
        f"before {deadline}."
    )
    notes[other.id] = f"Inspections to schedule; no deadline. Customer {other.persona.name} at {other.lot.address}."
    third_job = jobs[order.index(third)]
    notes[third_job.id] = {
        "lead_only": "New lead in the inbox: qualify it and book the site visit.",
        "selections_only": "Customer sent their selections: record, quote and send the priced summary.",
        "permit_only": "Permit packet to assemble and file.",
    }[third]
    pf = Portfolio(members=jobs[1:], task_types=order, urgent_job_id=urgent.id, deadline=deadline, notes=notes)
    return primary.model_copy(update={"task_type": "portfolio", "portfolio": pf})


def generate_split(n: int, seed: int, split: str) -> list[Job]:
    """Stratified: job k gets task TASK_TYPES[k % 6] and cell CELLS[(k // 6 + 13 * (k % 6)) % 78], so every block of
    78 jobs covers each cell once and every task type spreads over all cells."""
    jobs = []
    for k in range(n):
        task = TASK_TYPES[k % len(TASK_TYPES)]
        trade, county, diff = CELLS[(k // 6 + 13 * (k % 6)) % len(CELLS)]
        if task == "portfolio":
            jobs.append(make_portfolio(k + 1, trade, county, diff, seed=seed, split=split))
        else:
            jobs.append(make_job(k + 1, trade, county, diff, task, seed=seed, split=split))
    return jobs


def generate(n: int = 400, seed: int = 11, heldout_frac: float = 0.2) -> tuple[list[Job], list[Job]]:
    n_held = int(round(n * heldout_frac))
    return generate_split(n - n_held, seed, "train"), generate_split(n_held, seed, "heldout")
