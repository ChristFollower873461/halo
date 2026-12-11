# Copyright 2026 The contractor-office authors
# SPDX-License-Identifier: Apache-2.0
import hashlib
import json

from contractor_sim import rules

RULES_SHA256 = "972be1e5e5f5266870375d97942beb05c9d91115900f41905e8f3e193edef4c4"  # research/rules.json 2026-12-01, phone numbers removed


def _resolve(path: str):
    """Resolve 'county/trade/key[idx]' (optionally prefixed '<label>+') into the rules.json value."""
    path = path.split("+")[-1]
    data = rules.load_rules()
    for part in path.split("/"):
        if part.endswith("]"):
            key, idx = part[:-1].split("[")
            data = data[key][int(idx)]
        else:
            data = data[part]
    return data


def test_rules_file_is_verbatim_copy():
    assert hashlib.sha256(rules.RULES_PATH.read_bytes()).hexdigest() == RULES_SHA256


def test_every_doc_requirement_quotes_rules_json():
    n = 0
    for c in rules.COUNTY_KEYS:
        for t in rules.TRADE_KEYS:
            for r in rules.doc_requirements(c, t):
                assert _resolve(r.source) == r.source_text
                assert r.confidence == ("UNVERIFIED" if "UNVERIFIED" in r.source_text else "verified")
                n += 1
    assert n >= 60


def test_every_inspection_step_has_source_and_confidence():
    for c in rules.COUNTY_KEYS:
        for t in rules.TRADE_KEYS:
            steps = rules.inspection_sequence(c, t)
            assert steps
            for s in steps:
                assert s.source and s.confidence in ("verified", "UNVERIFIED")
                if not s.source.startswith("sim_generic"):
                    assert _resolve(s.source) == s.source_text
                    if "UNVERIFIED" in s.source_text:
                        assert s.confidence == "UNVERIFIED"


def test_marion_pool_uses_public_marion_phases():
    steps = rules.inspection_sequence("marion", "pool")
    assert [s.code for s in steps] == [
        "M-STEEL",
        "M-UGPLUMB",
        "M-UGELEC",
        "M-DECK",
        "M-BARRIER",
        "M-FELEC",
        "M-PFINAL",
    ]
    assert all(s.source.startswith("marion_county_fl/residential_in_ground_pool/inspections[") for s in steps)
    assert all(_resolve(s.source) == s.source_text for s in steps)
    assert all(s.confidence == "UNVERIFIED" for s in steps)  # county codes unverified, kept as such


def test_unverified_items_still_used():
    # Marion fence permit requirement is UNVERIFIED in rules.json: the sim still requires a permit
    req, conf, src, text = rules.permit_required("marion", "fence", {})
    assert req is True and conf == "UNVERIFIED" and "UNVERIFIED" in text
    # Alachua fence inspection list is UNVERIFIED but drives the sequence
    assert all(s.confidence == "UNVERIFIED" for s in rules.inspection_sequence("alachua", "fence"))


def test_lake_fence_exemption():
    assert rules.permit_required("lake", "fence", {"fence_height_ft": 6})[0] is False
    assert rules.permit_required("lake", "fence", {"fence_height_ft": 8})[0] is True
    assert rules.permit_required("lake", "fence", {"fence_height_ft": 6, "masonry": True})[0] is True
    assert rules.permit_required("lake", "fence", {"fence_height_ft": 5, "pool_barrier": True})[0] is True


def test_comment_and_fail_reasons_quote_rules():
    for c in rules.COUNTY_KEYS:
        for t in rules.TRADE_KEYS:
            for r in rules.doc_requirements(c, t):
                for status in ("missing", "expired", "unsigned", "reviewer_flag"):
                    reason = rules.plan_review_comment(c, t, r, status)
                    src_val = _resolve(reason.source)
                    assert reason.quote and reason.quote in src_val and reason.quote in reason.text
            for kind in ("steel", "final", "roof_final", "footing", "bonding"):
                for reason in rules.inspection_fail_reasons(c, t, kind):
                    assert reason.quote and reason.quote in _resolve(reason.source) and reason.quote in reason.text


def test_clause_extraction_from_compound_unverified_lines():
    _, line = rules.find_line("lake", "pool", "rejection_reasons", "code 81")
    assert (
        rules.clause(line, "code 81") == "code 81 field disapproval (e.g. drainage line intruding in pool excavation)"
    )
    assert rules.clause(line, "Zoning Clearance expired") == "Zoning Clearance expired (> 30 days)"
    _, line = rules.find_line("alachua", "pool", "rejection_reasons", "Pool barrier")
    assert rules.clause(line, "Pool barrier") == line  # verified single-reason lines stay whole
    _, line = rules.find_line("marion", "pool", "rejection_reasons", "Permit Inspection Record")
    assert rules.clause(line, "Building Safety-stamped plans").startswith("on-site inspection requires clear access")


def test_every_real_inspection_step_has_a_specific_fail_reason():
    for c in rules.COUNTY_KEYS:
        for t in rules.TRADE_KEYS:
            for s in rules.inspection_sequence(c, t):
                for r in rules.inspection_fail_reasons(c, t, s.kind):
                    assert not r.text.startswith("Failed: UNVERIFIED"), (c, t, s.code, r.text)


def test_noc_threshold_from_rules():
    for c in rules.COUNTY_KEYS:
        for t in rules.TRADE_KEYS:
            assert rules.noc_threshold(c, t) == rules.section(c, t)["noc"]["threshold_usd"] == 5000


def test_requirements_view_is_json_serializable():
    v = rules.requirements_view("lake", "pool", 60000, {"septic": True}).to_dict()
    json.dumps(v)
    assert v["noc_required"] and v["resubmittal_rule"]["doc_type"] == "bf31_transmittal"
    assert any(d["doc_type"] == "septic_approval" and d["applies"] for d in v["documents"])
