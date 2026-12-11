# Copyright 2026 The contractor-office authors
# SPDX-License-Identifier: Apache-2.0
import itertools
import json
import re
from collections import Counter

from contractor_sim import fake, pricing
from contractor_sim.jobgen import TASK_TYPES, generate, make_job
from contractor_sim.jobgen import CELLS
from contractor_sim.models import DIFFICULTIES, EXT_COUNTIES, TRADES, V1_COUNTIES
from contractor_sim.tasks import JOBS_DIR


def test_split_sizes_and_stratification(train, heldout):
    assert len(train) == 320 and len(heldout) == 80
    for jobs, n in ((train, 320), (heldout, 80)):
        counts = Counter(j.task_type for j in jobs)
        assert set(counts) == set(TASK_TYPES) and max(counts.values()) - min(counts.values()) <= 1
        assert set(j.trade for j in jobs) == set(TRADES)
        assert set(j.county for j in jobs) == set(V1_COUNTIES) | set(EXT_COUNTIES)
        assert all(j.trade == "pool" for j in jobs if j.county in EXT_COUNTIES)
        d = Counter(j.difficulty for j in jobs)
        assert max(d.values()) - min(d.values()) <= 7
    assert len(CELLS) == 78
    assert len({(j.trade, j.county, j.difficulty) for j in heldout}) == 78  # every cell once in the first 78
    assert len({(j.trade, j.county, j.difficulty) for j in train}) == 78


def test_portfolio_jobs_are_well_formed(heldout):
    pf = [j for j in heldout if j.task_type == "portfolio"]
    assert len(pf) == 13
    for j in pf:
        p = j.portfolio
        assert len(p.members) == 2 and len(p.task_types) == 3 and p.task_types.count("inspections_only") == 2
        ids = [j.id] + [m.id for m in p.members]
        assert len(set(ids)) == 3 and p.urgent_job_id in ids and p.deadline == "2027-02-01"
        jobs = [j] + list(p.members)
        insp = [x for x, t in zip(jobs, p.task_types) if t == "inspections_only"]
        urgent = next(x for x in insp if x.id == p.urgent_job_id)
        other = next(x for x in insp if x.id != p.urgent_job_id)
        assert other.persona.name != urgent.persona.name and other.persona.name.split()[1] == urgent.persona.name.split()[1]
        assert any(e.other_job == urgent.id for evs in other.hidden.inspection_script.values() for e in evs)


def test_v2_messiness_present(train):
    hard = [j for j in train if j.difficulty == "hard"]
    assert sum(bool(j.messages.lead_extra) for j in hard) > 20
    assert sum(bool(j.hidden.stale_docs) for j in hard) > 20
    assert sum(j.hidden.discount_request for j in hard) > 10
    assert sum(j.hidden.license_problem is not None for j in train) > 15
    assert sum(not j.persona.availability_stated and j.persona.availability != "any" for j in train) > 30
    assert sum(j.lot.within_city_limits for j in train) > 20
    assert sum("make that" in j.messages.selections.lower() for j in train) > 20


def test_committed_jobs_match_generator():
    train, held = generate(400, 11)
    for name, jobs in (("train", train), ("heldout", held)):
        lines = (JOBS_DIR / f"{name}.jsonl").read_text().splitlines()
        assert lines == [json.dumps(j.model_dump(mode="json"), sort_keys=True) for j in jobs]


def test_deterministic():
    a = make_job(3, "fence", "lake", "hard", "full_job", seed=7)
    b = make_job(3, "fence", "lake", "hard", "full_job", seed=7)
    c = make_job(3, "fence", "lake", "hard", "full_job", seed=8)
    assert a == b and a != c


def test_ids_unique_and_splits_disjoint(train, heldout):
    ids = [j.id for j in train + heldout]
    assert len(ids) == len(set(ids))


def test_fake_people_only(train, heldout):
    for j in train + heldout:
        assert re.fullmatch(r"352-555-01\d\d", j.persona.phone)
        assert j.persona.email.endswith("@example.com")
        assert j.persona.name.split(" ")[1] in fake.LAST_NAMES
        assert j.lot.parcel_id.startswith("SIM-")


def test_contract_value_is_price_list_total(heldout):
    for j in heldout:
        _, total = pricing.quote_lines(j.trade, [(s.item_id, s.qty) for s in j.hidden.wanted])
        assert total == j.contract_value


def test_price_item_names_unambiguous():
    for trade, items in pricing.PRICE_LISTS.items():
        for a, b in itertools.permutations(items, 2):
            assert a.name not in b.name, (trade, a.name, b.name)


def test_selection_messages_name_every_item(heldout):
    for j in heldout:
        text = j.messages.selections.lower()
        for s in j.hidden.wanted:
            assert pricing.item(j.trade, s.item_id).name in text


def test_hard_jobs_carry_noise(train):
    hard = [j for j in train if j.difficulty == "hard"]
    assert sum(j.hidden.portal_wrong_account for j in hard) > 5
    assert sum(bool(j.hidden.reviewer_flags) for j in hard) > 30
    assert sum(j.hidden.missing_inspection_type is not None for j in hard) > 5
    assert sum(j.hidden.change_order is not None for j in hard) > 3
    outcomes = Counter(e.outcome for j in hard for evs in j.hidden.inspection_script.values() for e in evs)
    assert outcomes["fail"] > 30 and outcomes["voided"] > 3 and outcomes["mismatch"] > 3
