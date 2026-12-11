# Copyright 2026 The contractor-office authors
# SPDX-License-Identifier: Apache-2.0
"""County rules: ``data/rules/fl_counties.json`` (research/rules.json, phone numbers removed) for Marion, Alachua and Lake, and ``data/rules/fl_pool_extended.json`` (compiled from public permit pages) for the v2 pool counties.

Every rule the simulator enforces is declared here and points at the exact rules.json line it
comes from (``source`` = JSON path, ``source_text`` = the quoted line). A test asserts that each
quote really appears in the file. Lines that carry ``UNVERIFIED`` keep ``confidence="UNVERIFIED"``
and the simulator still uses them. Marion pool phases come from the Marion rules.json lines (FBC/Marion phases;
the exact county codes are UNVERIFIED, so every Marion pool step keeps ``confidence="UNVERIFIED"``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import cache, lru_cache
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RULES_PATH = REPO_ROOT / "data" / "rules" / "fl_counties.json"
EXT_RULES_PATH = REPO_ROOT / "data" / "rules" / "fl_pool_extended.json"
EXT_SOURCE = "public permit pages (compiled)"
GENERIC_SOURCE = "sim_generic"

COUNTY_KEYS = {"marion": "marion_county_fl", "alachua": "alachua_county_fl", "lake": "lake_county_fl"}
TRADE_KEYS = {
    "pool": "residential_in_ground_pool",
    "reroof": "residential_reroof",
    "fence": "residential_fence",
    "screen_enclosure": "screen_enclosure_pool_cage",
}

VERIFIED = "verified"
UNVERIFIED = "UNVERIFIED"
# Synthetic scenario noise (locked PDF, voided inspection, wrong portal account, ...): generic failure modes, no records.
SCENARIO = "sim_scenario"
SCENARIO_CONFIDENCE = "synthetic"


@lru_cache(maxsize=1)
def load_rules() -> dict:
    with RULES_PATH.open() as f:
        return json.load(f)


def section(county: str, trade: str) -> dict:
    return load_rules()[COUNTY_KEYS[county]][TRADE_KEYS[trade]]


def _path(county: str, trade: str, key: str, idx: int | None = None) -> str:
    p = f"{COUNTY_KEYS[county]}/{TRADE_KEYS[trade]}/{key}"
    return p if idx is None else f"{p}[{idx}]"


def find_line(county: str, trade: str, key: str, needle: str) -> tuple[int, str]:
    """Return (index, full line) of the first list entry under ``key`` containing ``needle``."""
    lines = section(county, trade)[key]
    for i, line in enumerate(lines):
        if needle in line:
            return i, line
    raise KeyError(f"rules.json {county}/{trade}/{key}: no line contains {needle!r}")


def confidence_of(text: str) -> str:
    return UNVERIFIED if "UNVERIFIED" in text else VERIFIED


# --------------------------------------------------------------------------------------------
# Documents
# --------------------------------------------------------------------------------------------
DOC_LABELS: dict[str, str] = {
    "permit_application": "Building permit application",
    "pool_safety_form": "Pool safety / barrier compliance form",
    "sealed_plans": "Signed & sealed engineered plans",
    "site_plan": "Site / plot plan with setbacks and easements",
    "zoning_clearance": "Zoning Clearance & Approved Plot Plan (valid 30 days)",
    "contractor_license": "Contractor license registration",
    "noc": "Recorded Notice of Commencement",
    "product_approvals": "Florida Product Approvals",
    "install_instructions": "Manufacturer installation instructions",
    "roof_affidavit": "Roof deck nailing / reroof inspection affidavit (notarized)",
    "roof_scope": "Roofing scope of work / permit checklist",
    "equipment_specs": "Pool equipment manufacturer spec sheets",
    "tdh_calcs": "Total Dynamic Head (TDH) calculations",
    "hoa_approval": "HOA architectural compliance affidavit",
    "septic_approval": "Septic permit / DOH approval",
    "pool_barrier_specs": "Pool barrier specifications",
    "pas_screening": "Pre-Application Screening (PAS)",
    "bf31_transmittal": "BF31 Letter of Transmittal (Lake resubmittals)",
    # v2 (extended counties / city AHJs)
    "electrical_docs": "Pool electrical documents / electrical sub-permit",
    "plumbing_docs": "Pool plumbing / gas / mechanical documents",
    "resubmittal_cover": "Revision / resubmittal cover sheet (response to comments)",
    "subcontractor_list": "Subcontractor authorization / license information",
    "land_clearing_affidavit": "Land clearing affidavit",
    "flood_docs": "Flood-zone documents (parcel review)",
}
# Documents that name the property (docs.inspect shows property_address for these).
PROPERTY_DOCS: tuple[str, ...] = (
    "permit_application",
    "sealed_plans",
    "site_plan",
    "noc",
    "pool_safety_form",
    "roof_scope",
    "zoning_clearance",
)
# Documents that carry a validity date (docs.inspect shows valid_until for these).
VALIDITY_DOCS: tuple[str, ...] = (
    "zoning_clearance",
    "contractor_license",
    "product_approvals",
    "hoa_approval",
    "septic_approval",
    "noc",
    "subcontractor_list",
    "electrical_docs",
)

# (doc_type, needle in rules.json documents list, condition, stage)
# condition: None | fact name that must be truthy | "noc_threshold"
# stage: "plan_review" (checked by the reviewer) | "before_first_inspection" (checked when booking)
_REQ = {
    ("marion", "pool"): [
        ("permit_application", "Building Permit Application via Marion County Civic Access", None, "plan_review"),
        ("pool_safety_form", "Residential Swimming Pool, Spa, and Hot Tub Safety Act", None, "plan_review"),
        ("sealed_plans", "Signed and sealed engineered structural plans", None, "plan_review"),
        ("site_plan", "Site/plot plan showing setbacks and easements", None, "plan_review"),
        ("contractor_license", "Contractor license registration", None, "plan_review"),
        ("noc", "Recorded Notice of Commencement", "noc_threshold", "before_first_inspection"),
    ],
    ("marion", "reroof"): [
        ("permit_application", "Building Permit Application via Marion County Civic Access", None, "plan_review"),
        ("roof_scope", "Roofing Permit Checklist", None, "plan_review"),
        ("product_approvals", "Florida Product Approvals", None, "plan_review"),
        ("roof_affidavit", "Roofing Deck Nailing Affidavit", None, "plan_review"),
        ("contractor_license", "Contractor license registration", None, "plan_review"),
        ("noc", "Recorded Notice of Commencement", "noc_threshold", "before_first_inspection"),
    ],
    ("marion", "fence"): [
        ("permit_application", "Building Permit Application via Civic Access ('Fence", None, "plan_review"),
        ("site_plan", "Site plan / survey showing property lines", None, "plan_review"),
        ("sealed_plans", "Engineered drawings if masonry/structural wall", "masonry", "plan_review"),
        ("noc", "Recorded Notice of Commencement", "noc_threshold", "before_first_inspection"),
    ],
    ("marion", "screen_enclosure"): [
        ("permit_application", "Building Permit Application via Civic Access ('Aluminum", None, "plan_review"),
        ("sealed_plans", "Site-specific signed and sealed engineered wind-load drawings", None, "plan_review"),
        ("site_plan", "Property site plan showing setbacks and easements", None, "plan_review"),
        ("product_approvals", "Florida Product Approvals for structural/cladding", None, "plan_review"),
        ("contractor_license", "Contractor license registration", None, "plan_review"),
        ("noc", "Recorded Notice of Commencement", "noc_threshold", "before_first_inspection"),
    ],
    ("alachua", "pool"): [
        ("permit_application", "Online Building Permit Application via Citizenserve", None, "plan_review"),
        ("site_plan", "Site Plan (owner name, address, North arrow", None, "plan_review"),
        ("sealed_plans", "FL-licensed Design Professional signed & sealed engineering", None, "plan_review"),
        ("pool_safety_form", "Swimming Pool Compliance Form", None, "plan_review"),
        (
            "noc",
            "Recorded Notice of Commencement uploaded to Citizenserve",
            "noc_threshold",
            "before_first_inspection",
        ),
    ],
    ("alachua", "reroof"): [
        ("permit_application", "Online Permit Application via Citizenserve", None, "plan_review"),
        ("roof_scope", "Roofing Scope of Work document", None, "plan_review"),
        ("product_approvals", "Florida Product Approvals for finish roofing", None, "plan_review"),
        ("install_instructions", "Manufacturer's Florida Installation Instructions", None, "plan_review"),
        ("sealed_plans", "FL-licensed design professional structural repair plan", "structural_repair", "plan_review"),
        ("roof_affidavit", "Notarized Alachua County Roof Inspection Affidavit", None, "plan_review"),
        (
            "noc",
            "Recorded Notice of Commencement uploaded to Citizenserve",
            "noc_threshold",
            "before_first_inspection",
        ),
    ],
    ("alachua", "fence"): [
        ("permit_application", "Online Building Permit Application via Citizenserve", None, "plan_review"),
        ("site_plan", "Site plan showing property boundaries, setbacks, easements", None, "plan_review"),
        ("sealed_plans", "Engineered drawings if masonry/structural wall", "masonry", "plan_review"),
        ("pool_barrier_specs", "Pool barrier specifications", "pool_barrier", "plan_review"),
        ("contractor_license", "Contractor registration or Owner-Builder Affidavit", None, "plan_review"),
        (
            "noc",
            "Recorded Notice of Commencement uploaded to Citizenserve",
            "noc_threshold",
            "before_first_inspection",
        ),
    ],
    ("alachua", "screen_enclosure"): [
        ("permit_application", "Online Building Permit Application via Citizenserve", None, "plan_review"),
        ("pas_screening", "Pre-Application Screening (PAS) only if NOT on an existing", "new_footings", "plan_review"),
        ("site_plan", "Site Plan (existing structures, easements", None, "plan_review"),
        ("sealed_plans", "Signed & sealed FL PE/architect wind-load", None, "plan_review"),
        (
            "product_approvals",
            "Florida Product Approvals & manufacturer installation instructions",
            None,
            "plan_review",
        ),
        ("contractor_license", "Licensed contractor registration", None, "plan_review"),
        (
            "noc",
            "Recorded Notice of Commencement uploaded to Citizenserve",
            "noc_threshold",
            "before_first_inspection",
        ),
    ],
    ("lake", "pool"): [
        ("permit_application", "Building Permit Application signed by license holder", None, "plan_review"),
        ("sealed_plans", "Construction Plans signed & sealed", None, "plan_review"),
        ("equipment_specs", "Equipment Manufacturer Specification Sheets", None, "plan_review"),
        ("tdh_calcs", "Total Dynamic Head (TDH) Calculations", None, "plan_review"),
        ("zoning_clearance", "Zoning Clearance & Approved Plot Plan", None, "plan_review"),
        ("septic_approval", "Septic Permit or Approval", "septic", "plan_review"),
        ("noc", "Notice of Commencement (recorded & certified", "noc_threshold", "before_first_inspection"),
    ],
    ("lake", "reroof"): [
        ("permit_application", "Building Permit Application (typically auto-issued", None, "plan_review"),
        ("roof_affidavit", "Form BF61 - Reroof Scope of Work", None, "plan_review"),
        ("product_approvals", "Florida Product Approval numbers (FL#)", None, "plan_review"),
        ("noc", "Recorded Notice of Commencement (if job value", "noc_threshold", "before_first_inspection"),
    ],
    ("lake", "fence"): [
        ("permit_application", "(When permit required per CL25 Wall & Fence)", None, "plan_review"),
        ("sealed_plans", "Construction Plans signed & sealed", None, "plan_review"),
        ("zoning_clearance", "Zoning Clearance & Approved Plot Plan", None, "plan_review"),
        ("septic_approval", "Septic Permit/Approval", "septic", "plan_review"),
        ("hoa_approval", "HOA architectural compliance affidavit", "hoa", "plan_review"),
        ("noc", "Notice of Commencement (recorded & certified if", "noc_threshold", "before_first_inspection"),
    ],
    ("lake", "screen_enclosure"): [
        ("permit_application", "Building Permit Application (signed by license holder", None, "plan_review"),
        ("sealed_plans", "Signed & sealed FL architect or engineer construction/wind-load", None, "plan_review"),
        ("zoning_clearance", "Approved Zoning Permit / Clearance & Plot Plan", None, "plan_review"),
        ("hoa_approval", "HOA Architectural Review Compliance Affidavit", "hoa", "plan_review"),
        ("septic_approval", "Septic Permit/Approval", "septic", "plan_review"),
        (
            "noc",
            "Notice of Commencement (recorded & certified for job value",
            "noc_threshold",
            "before_first_inspection",
        ),
    ],
}


@dataclass(frozen=True)
class DocRequirement:
    doc_type: str
    label: str
    condition: str | None
    stage: str
    source: str
    source_text: str
    confidence: str

    def applies(self, facts: dict, contract_value: int, noc_threshold: int) -> bool:
        if self.condition is None:
            return True
        if self.condition == "noc_threshold":
            return contract_value > noc_threshold
        return bool(facts.get(self.condition))

    def to_dict(self) -> dict:
        return {
            "doc_type": self.doc_type,
            "label": self.label,
            "condition": self.condition,
            "stage": self.stage,
            "source": self.source,
            "source_text": self.source_text,
            "confidence": self.confidence,
        }


@cache
def doc_requirements(county: str, trade: str, ahj: str | None = None) -> tuple[DocRequirement, ...]:
    if is_ext(county):
        return ext_doc_requirements(county, ahj)
    out = []
    for doc_type, needle, cond, stage in _REQ[(county, trade)]:
        idx, line = find_line(county, trade, "documents", needle)
        out.append(
            DocRequirement(
                doc_type=doc_type,
                label=DOC_LABELS[doc_type],
                condition=cond,
                stage=stage,
                source=_path(county, trade, "documents", idx),
                source_text=line,
                confidence=confidence_of(line),
            )
        )
    return tuple(out)


def noc_threshold(county: str, trade: str) -> int:
    if is_ext(county):
        return int(load_ext()["meta"]["noc_threshold_usd"])
    return int(section(county, trade)["noc"]["threshold_usd"])


def noc_rule_text(county: str, trade: str, ahj: str | None = None) -> tuple[str, str]:
    if is_ext(county):
        key, sec = ext_ahj(county, ahj)
        return f"{ext_path(county, key)}/noc_rule", sec["noc_rule"]
    return _path(county, trade, "noc") + "/record_before", section(county, trade)["noc"]["record_before"]


# Lake BF31 resubmittal rule (rules.json rejection_reasons)
def bf31_rule(county: str, trade: str) -> tuple[str, str, str] | None:
    if county != "lake":
        return None
    try:
        idx, line = find_line(county, trade, "rejection_reasons", "BF31")
    except KeyError:
        # fence/reroof sections don't repeat it; fall back to the Lake pool section, which does
        idx, line = find_line("lake", "pool", "rejection_reasons", "BF31")
        return _path("lake", "pool", "rejection_reasons", idx), line, confidence_of(line)
    return _path(county, trade, "rejection_reasons", idx), line, confidence_of(line)


def permit_required(county: str, trade: str, facts: dict) -> tuple[bool, str, str, str]:
    """(required, confidence, source, rule_text). Lake fences follow the Sec. 6-22 exemption."""
    if is_ext(county):
        return True, VERIFIED, ext_path(county, county) + "/pool_note", load_ext()["counties"][county]["pool_note"]
    sec = section(county, trade)
    raw = sec["permit_required"]
    src = _path(county, trade, "permit_required")
    if county == "lake" and trade == "fence":
        height = float(facts.get("fence_height_ft", 6))
        masonry = bool(facts.get("masonry"))
        barrier = bool(facts.get("pool_barrier"))
        required = barrier or (masonry and height > 4) or (not masonry and height > 6)
        return required, VERIFIED, _path(county, trade, "exemptions"), sec["exemptions"]
    if isinstance(raw, bool):
        return raw, VERIFIED, src, str(raw)
    # string such as "UNVERIFIED for standard non-pool fences ..." -> sim treats as required
    return True, confidence_of(raw), src, raw


# --------------------------------------------------------------------------------------------
# Inspection sequences
# --------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class InspectionStep:
    code: str
    name: str
    kind: str
    condition: str | None
    source: str
    source_text: str
    confidence: str

    def applies(self, facts: dict) -> bool:
        return self.condition is None or bool(facts.get(self.condition))

    def to_dict(self) -> dict:
        return {
            "code": self.code,
            "name": self.name,
            "kind": self.kind,
            "condition": self.condition,
            "source": self.source,
            "source_text": self.source_text,
            "confidence": self.confidence,
        }


# Sections whose inspection list is UNVERIFIED as a whole (the UNVERIFIED tag sits on the first line only).
_ALL_UNVERIFIED = {("marion", "pool")}

# (code, name, kind, condition, needle-in-rules.json-inspections)
_SEQ = {
    # Marion pool: one step per phase in the Marion rules.json lines (compound lines give two steps, in line order).
    ("marion", "pool"): [
        ("M-STEEL", "Excavation / Steel & Shell Bonding (pre-gunite)", "steel", None, "Steel & Shell Bonding"),
        ("M-UGPLUMB", "Underground Plumbing Pressure Test", "plumbing", None, "Underground Plumbing Pressure Test"),
        ("M-UGELEC", "Underground Electrical", "electric", None, "Underground Electrical"),
        ("M-DECK", "Pool Deck & Equipotential Bonding", "deck", None, "Pool Deck & Equipotential Bonding"),
        ("M-BARRIER", "Pool Safety Barrier (F.S. 515.27)", "barrier", None, "Pool Safety Barrier (F.S. 515.27)"),
        ("M-FELEC", "Final Electrical", "electric", None, "Final Electrical"),
        (
            "M-PFINAL",
            "Final Pool / Certificate of Completion",
            "final",
            None,
            "Final Pool / Certificate of Completion",
        ),
    ],
    ("alachua", "pool"): [
        ("1305", "Pool Bond/Steel (Shell)", "steel", None, "1305 - Pool Bond/Steel"),
        ("4395", "Plumbing Underground", "plumbing", None, "4395 - Plumbing Underground"),
        ("2050", "Pool Equipotential Bond", "bonding", None, "2050 - Pool Equipotential Bond"),
        ("1315", "Pool Deck", "deck", None, "1315 - Pool Deck"),
        ("1005", "Foundation Footing", "footing", "retaining_wall", "1005 - Foundation Footing"),
        ("9000", "Final", "final", None, "9000 - Final"),
    ],
    ("lake", "pool"): [
        ("114", "PW Pregrade Non-Structural", "grading", "lot_grading_required", "114 - PW Pregrade"),
        ("191", "Pool Steel / Ground", "steel", None, "191 - Pool Steel"),
        ("193", "Underground Pipe / Open Ditch (PL)", "plumbing", None, "193 - Underground Pipe"),
        ("250", "Underground Electric (EL)", "electric", None, "250 - Underground Electric"),
        ("192", "Deck / Bonding / Steel", "deck", None, "192 - Deck / Bonding"),
        ("195", "Pool Light Bond (EL)", "bonding", "pool_light", "195 - Pool Light Bond"),
        ("196", "Pool Safety Check / Electric Safety", "barrier", None, "196 - Pool Safety Check"),
        ("280", "Electric Final (EL)", "electric", None, "280 - Electric Final"),
        ("511", "Final Lot Grading", "grading", "lot_grading_required", "511 - Final Lot Grading"),
        ("998", "Swimming Pool Final", "final", None, "998 - Swimming Pool Final"),
    ],
    ("marion", "reroof"): [
        ("M-RDECK", "Roof Deck Nailing / Sheathing", "sheathing", None, "Roof Deck Nailing / Sheathing"),
        ("M-DRYIN", "Roofing Dry-In / In-Progress", "roof_progress", None, "Roofing Dry-In / In-Progress"),
        ("M-RFINAL", "Roofing Final", "roof_final", None, "Roofing Final"),
    ],
    ("alachua", "reroof"): [
        (
            "A-RSHEATH",
            "Roof Sheathing (townhouses)",
            "sheathing",
            "townhouse",
            "(Conditional - Townhouses only) Roof Sheathing",
        ),
        (
            "A-FRAMING",
            "Framing Inspection (structural repair)",
            "framing",
            "structural_repair",
            "(Conditional - Structural repair only) Framing",
        ),
        ("1000", "In Progress", "roof_progress", None, "1000 - In Progress"),
        ("9000", "Final", "roof_final", None, "9000 - Final"),
    ],
    ("lake", "reroof"): [
        (
            "L-RDECK",
            "Roof Decking / Sheathing",
            "sheathing",
            "decking_replaced",
            "Roof Decking / Sheathing Inspection",
        ),
        ("L-UNDERLAY", "Multi-Layer Underlayment", "underlayment", "low_slope", "Multi-Layer Underlayment Inspection"),
        ("L-RFINAL", "Final Roofing", "roof_final", None, "Final Roofing Inspection"),
    ],
    ("marion", "fence"): [
        ("M-FFOOT", "Footing (structural/masonry)", "footing", "masonry", "typically Footing if structural/masonry"),
        ("M-FFINAL", "Final / setback & pool-barrier check", "final", None, "Final/setback & pool-barrier check"),
    ],
    ("alachua", "fence"): [
        ("1005", "Foundation Footing (masonry/concrete)", "footing", "masonry", "1005 Foundation Footing"),
        ("9000", "Final (setbacks, ULDC 407.07, pool barrier)", "final", None, "9000 Final"),
    ],
    ("lake", "fence"): [
        ("110", "Footer/Foundation (masonry/structural)", "footing", "masonry", "110 Footer/Foundation"),
        ("999", "Final Building / pool-barrier verification", "final", None, "999 Final Building"),
    ],
    ("marion", "screen_enclosure"): [
        ("M-SFOOT", "Footing/Foundation", "footing", "new_footings", "Footing/Foundation before pour"),
        (
            "M-SFRAME",
            "Framing/Anchors & Bonding (pool cage)",
            "framing",
            "pool_cage",
            "Framing/Anchors & Bonding if pool cage",
        ),
        ("M-SFINAL", "Final / Pool Barrier compliance", "final", None, "Final / Pool Barrier compliance"),
    ],
    ("alachua", "screen_enclosure"): [
        ("1005", "Foundation Footing", "footing", "new_footings", "1005 - Foundation Footing"),
        ("9000", "Final", "final", None, "9000 - Final (structural compliance"),
    ],
    ("lake", "screen_enclosure"): [
        ("110", "Footer/Foundation", "footing", "new_footings", "110 Footer/Foundation prior to pour"),
        ("L-SBOND", "Bonding (pool cage)", "bonding", "pool_cage", "Bonding if pool cage"),
        ("196", "Pool Safety Check (pool barrier)", "barrier", "pool_cage", "196 Pool Safety Check if pool barrier"),
        ("999", "Final Building", "final", None, "999 Final Building"),
    ],
}


@cache
def inspection_sequence(county: str, trade: str) -> tuple[InspectionStep, ...]:
    if is_ext(county):
        return tuple(
            InspectionStep(code, name, kind, cond, EXT_SEQ_SOURCE, f"generic pool phase: {name}", UNVERIFIED)
            for code, name, kind, cond in EXT_POOL_SEQUENCE
        )
    out = []
    for code, name, kind, cond, needle in _SEQ[(county, trade)]:
        idx, line = find_line(county, trade, "inspections", needle)
        conf = UNVERIFIED if (county, trade) in _ALL_UNVERIFIED else confidence_of(line)
        out.append(InspectionStep(code, name, kind, cond, _path(county, trade, "inspections", idx), line, conf))
    return tuple(out)


def applicable_sequence(county: str, trade: str, facts: dict) -> list[InspectionStep]:
    return [s for s in inspection_sequence(county, trade) if s.applies(facts)]


# --------------------------------------------------------------------------------------------
# Plan-review comments and inspection fail reasons
# --------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Reason:
    text: str
    source: str
    confidence: str
    quote: str = ""  # exact substring of the rules.json line this reason quotes ("" for synthetic scenarios)


def clause(line: str, needle: str) -> str:
    """The clause of a compound rules.json line that contains ``needle``.

    Single-reason lines are returned whole. Compound UNVERIFIED lines ("...triggers: A, B, C; D") are cut at the
    nearest separators around the needle so a comment quotes only the relevant item (still a verbatim substring).
    """
    if not line.startswith("UNVERIFIED"):
        return line
    i = line.index(needle)
    listy = "triggers:" in line  # "...triggers: A, B, C" lists items with commas
    starts = ("; ", ": ", ", ") if listy else ("; ", ": ")
    stops = ("; ", ", ") if listy else ("; ",)
    start = max(line.rfind(sep, 0, i) + len(sep) if line.rfind(sep, 0, i) >= 0 else 0 for sep in starts)
    ends = [j for j in (line.find(sep, i + len(needle)) for sep in stops) if j >= 0]
    end = min(ends) if ends else len(line)
    return line[start:end].strip()


# Rejection-reason lines that match a document problem: (county, trade-or-*, doc_type) -> needle
_COMMENT_NEEDLES = {
    ("lake", "pool", "zoning_clearance"): "Zoning Clearance expired",
    ("lake", "pool", "tdh_calcs"): "missing TDH or equipment spec sheets",
    ("lake", "pool", "equipment_specs"): "missing TDH or equipment spec sheets",
    ("lake", "pool", "septic_approval"): "missing DOH septic sign-off",
    ("lake", "fence", "zoning_clearance"): "Zoning Clearance older than 30 days",
    ("lake", "fence", "sealed_plans"): "missing PE/architect signed",
    ("lake", "fence", "septic_approval"): "missing DOH septic sign-off",
    ("lake", "reroof", "roof_affidavit"): "missing notarized BF61",
    ("lake", "reroof", "product_approvals"): "missing product approval installation instructions",
    ("alachua", "reroof", "roof_affidavit"): "Missing or un-notarized Alachua County Roof Inspection",
    ("alachua", "reroof", "product_approvals"): "Uploaded Florida Product Approvals do not match",
    ("alachua", "reroof", "install_instructions"): "Missing manufacturer installation instructions",
    ("alachua", "pool", "sealed_plans"): "Approved construction documents or product approvals",
    ("alachua", "screen_enclosure", "sealed_plans"): "Permit card, NOC, approved plans, or product approvals",
    ("alachua", "screen_enclosure", "product_approvals"): "Permit card, NOC, approved plans, or product approvals",
    ("alachua", "fence", "sealed_plans"): "Permit card, NOC, or approved plans missing",
    ("alachua", "fence", "pool_barrier_specs"): "If pool barrier: gaps/openings",
}

_STATUS_PHRASE = {
    "missing": "Required document not provided",
    "unsigned": "Document is not signed",
    "expired": "Document is expired",
    "locked_pdf": "Signed & sealed PDF is locked (digital signature blocks the county stamp); upload an unlocked sealed copy",
    "wrong_account": "Document was uploaded from / registered to a different contractor account",
    "wrong_property": "Document is for a different property (its address does not match the application)",
    "wrong_type": "Attached file is not the required document type",
    "reviewer_flag": "Document does not meet the requirement",
}


def plan_review_comment(
    county: str, trade: str, req: DocRequirement, status: str, detail: str | None = None
) -> Reason:
    """Build the plan-review comment for a missing/invalid document, quoting rules.json."""
    phrase = _STATUS_PHRASE.get(status, f"Document problem ({status})")
    if is_ext(county):
        extra = f" ({detail})" if detail else ""
        return Reason(f"{phrase}{extra}. Requirement: {req.source_text}", req.source, req.confidence, req.source_text)
    needle = _COMMENT_NEEDLES.get((county, trade, req.doc_type))
    if status in ("locked_pdf", "wrong_account", "wrong_property"):
        # synthetic scenario noise; the requirement itself still quotes rules.json
        text = f"{phrase}. Requirement: {req.source_text}"
        return Reason(text, f"{SCENARIO}+{req.source}", req.confidence, req.source_text)
    extra = f" ({detail})" if detail else ""
    if needle:
        idx, line = find_line(county, trade, "rejection_reasons", needle)
        q = clause(line, needle)
        text = f"{phrase}{extra}. County rejection reason: {q}"
        return Reason(text, _path(county, trade, "rejection_reasons", idx), confidence_of(line), q)
    return Reason(f"{phrase}{extra}. Requirement: {req.source_text}", req.source, req.confidence, req.source_text)


# Inspection fail reasons: (county, trade, kinds, needle in rejection_reasons)
_FAIL_NEEDLES = [
    ("alachua", "pool", {"bonding", "deck"}, "Equipotential bond conductor not 4-6 in. deep"),
    ("alachua", "pool", {"final", "barrier"}, "Pool barrier gaps/openings/climbable features"),
    ("alachua", "pool", {"steel", "plumbing", "footing"}, "Work not ready, does not match permitted scope"),
    (
        "alachua",
        "reroof",
        {"roof_progress", "sheathing", "framing"},
        "Uploaded Florida Product Approvals do not match materials on site",
    ),
    ("alachua", "reroof", {"roof_final"}, "Missing kickout flashing at wall/roof intersections"),
    ("alachua", "fence", {"final", "footing"}, "Permit card, NOC, or approved plans missing on site"),
    ("alachua", "screen_enclosure", {"final"}, "Screen enclosure not electrically bonded to pool grid"),
    ("alachua", "screen_enclosure", {"footing"}, "Work not installed per approved engineered documents"),
    ("lake", "pool", {"steel", "plumbing", "electric", "grading"}, "code 81 field disapproval"),
    (
        "lake",
        "pool",
        {"deck", "bonding", "barrier", "final"},
        "missing printed stamped approved plans or plot plan on site",
    ),
    ("lake", "reroof", {"roof_final", "underlayment", "sheathing"}, "missing ruler/measuring device"),
    ("lake", "fence", {"final", "footing"}, "missing printed approved plans on site"),
    ("lake", "screen_enclosure", {"final", "footing", "bonding", "barrier"}, "printed stamped plans must be on site"),
    ("marion", "pool", None, "Building Safety-stamped plans, Permit Inspection Record card"),
    ("marion", "reroof", None, "missing stamped plans or Permit Inspection Record card"),
    ("marion", "screen_enclosure", None, "missing stamped plans or Permit Inspection Record card"),
    # Marion fence has no published list; it borrows the Marion reroof wording (same department)
    ("marion", "fence", None, None),
]

HEALTH_DEPT_DEPTH = Reason(
    "Health-department depth check failed: the deep-end depth does not match the approved plans; re-form and re-inspect",
    SCENARIO,
    SCENARIO_CONFIDENCE,
)

VOIDED_REASON = Reason(
    "Inspection voided by the county (scheduling record voided); it must be rebooked",
    SCENARIO,
    SCENARIO_CONFIDENCE,
)

MISMATCH_REASON = Reason(
    "Result posted on the portal belongs to a different permit/address (does not match this job)",
    SCENARIO,
    SCENARIO_CONFIDENCE,
)

MISSING_TYPE_REASON = Reason(
    "Inspection type is not listed on this permit in the portal (missing inspection type); the office must have it added",
    SCENARIO,
    SCENARIO_CONFIDENCE,
)

NO_ACCESS_REASON = Reason(
    "Inspection voided: the inspector could not access the site (gate locked, owners away); rebook on a day with access",
    GENERIC_SOURCE,
    "UNVERIFIED",
)

AUTH_ERROR_REASON = Reason(
    "Permit portal session is signed in to a different contractor account; this permit is not visible from it",
    SCENARIO,
    SCENARIO_CONFIDENCE,
)


def uncorrected_reason() -> Reason:
    idx, line = find_line("alachua", "pool", "rejection_reasons", "previous items uncorrected")
    return Reason(
        "Re-inspection failed: previous items uncorrected. County wording: " + line,
        _path("alachua", "pool", "rejection_reasons", idx),
        confidence_of(line),
        line,
    )


def inspection_fail_reasons(county: str, trade: str, kind: str) -> list[Reason]:
    if is_ext(county):
        return [
            Reason(f"Failed: {text}", GENERIC_SOURCE, UNVERIFIED, text)
            for kinds, text in EXT_FAIL_REASONS
            if kind in kinds
        ]
    out: list[Reason] = []
    for c, t, kinds, needle in _FAIL_NEEDLES:
        if c != county or t != trade:
            continue
        if kinds is not None and kind not in kinds:
            continue
        if needle is None:  # marion fence fallback
            c, t, needle = "marion", "reroof", "missing stamped plans or Permit Inspection Record card"
        idx, line = find_line(c, t, "rejection_reasons", needle)
        q = clause(line, needle)
        out.append(Reason(f"Failed: {q}", _path(c, t, "rejection_reasons", idx), confidence_of(line), q))
    if not out:
        # generic fallback: the county's own list, first line
        lines = section(county, trade)["rejection_reasons"]
        out.append(
            Reason(
                f"Failed: {lines[0]}", _path(county, trade, "rejection_reasons", 0), confidence_of(lines[0]), lines[0]
            )
        )
    return out


@dataclass
class RequirementsView:
    county: str
    trade: str
    value: int
    permit_required: bool
    permit_required_confidence: str
    permit_rule_source: str
    permit_rule_text: str
    documents: list[dict] = field(default_factory=list)
    noc_threshold_usd: int = 5000
    noc_required: bool = False
    noc_rule: str = ""
    fees: str = ""
    expiry_days: int = 180
    request_method: str = ""
    resubmittal_rule: dict | None = None

    def to_dict(self) -> dict:
        return dict(self.__dict__)


def requirements_view(
    county: str, trade: str, value: int, facts: dict | None = None, ahj: str | None = None
) -> RequirementsView:
    if is_ext(county):
        return ext_requirements_view(county, value, facts, ahj)
    sec = section(county, trade)
    thr = noc_threshold(county, trade)
    req, conf, src, text = permit_required(county, trade, facts or {})
    if facts is None and county == "lake" and trade == "fence":
        conf, text = VERIFIED, sec["exemptions"]
    docs = []
    for r in doc_requirements(county, trade):
        d = r.to_dict()
        if facts is not None:
            d["applies"] = r.applies(facts, value, thr)
        docs.append(d)
    _, noc_text = noc_rule_text(county, trade)
    bf = bf31_rule(county, trade)
    return RequirementsView(
        county=county,
        trade=trade,
        value=value,
        permit_required=req,
        permit_required_confidence=conf,
        permit_rule_source=src,
        permit_rule_text=text,
        documents=docs,
        noc_threshold_usd=thr,
        noc_required=value > thr,
        noc_rule=noc_text,
        fees=sec["fees"],
        expiry_days=int(sec["expiry_days"]),
        request_method=sec["request_method"],
        resubmittal_rule=(
            {"doc_type": "bf31_transmittal", "source": bf[0], "source_text": bf[1], "confidence": bf[2]}
            if bf
            else None
        ),
    )


# --------------------------------------------------------------------------------------------
# v2: extended counties and city AHJs (pool only), from data/rules/fl_pool_extended.json
# --------------------------------------------------------------------------------------------
# Generic pool phases for the v2 counties (their public SOPs publish no inspection codes). The order follows the public
# Lake County pool list in fl_counties.json (191 steel, 193 underground pipe, 250 underground electric, 192 deck/bonding,
# 195 light bond, 196 safety check, 998 final), without Lake-only grading and electric-final steps.
EXT_SEQ_SOURCE = "sim_generic (phase order of lake_county_fl/residential_in_ground_pool/inspections)"
EXT_POOL_SEQUENCE = [
    ("P-STEEL", "Pool steel & bonding (pre-gunite)", "steel", None),
    ("P-UGPLUMB", "Underground plumbing pressure test", "plumbing", None),
    ("P-UGELEC", "Underground electric / bonding grid", "electric", None),
    ("P-DECK", "Deck / equipotential bonding", "deck", None),
    ("P-LIGHT", "Pool light niche bond", "bonding", "pool_light"),
    ("P-BARRIER", "Barrier / safety check", "barrier", None),
    ("P-FINAL", "Pool final", "final", None),
]
EXT_FAIL_REASONS = [
    ({"steel"}, "steel/bonding not ready or does not match the approved plans"),
    ({"plumbing"}, "pressure test did not hold"),
    ({"electric", "deck", "bonding"}, "bonding conductor missing or not continuous"),
    ({"barrier"}, "barrier gate does not self-close and self-latch"),
    ({"final", "barrier"}, "approved plans and permit card not on site"),
]


def is_ext(county: str) -> bool:
    return county not in COUNTY_KEYS


@lru_cache(maxsize=1)
def load_ext() -> dict:
    with EXT_RULES_PATH.open() as f:
        return json.load(f)


def ext_counties() -> tuple[str, ...]:
    return tuple(load_ext()["counties"])


def ext_path(county: str, ahj: str) -> str:
    return f"fl_pool_extended.json:{'counties' if ahj == county else 'cities'}/{ahj}"


def ext_ahj(county: str, ahj: str | None) -> tuple[str, dict]:
    """(ahj key, section). ``ahj`` is the county key, a city key in that county, or None (= the county)."""
    ext = load_ext()
    if ahj and ahj != county:
        sec = ext["cities"].get(ahj)
        if sec is None or sec["county"] != county:
            raise KeyError(f"{ahj!r} is not a city AHJ in {county}")
        return ahj, sec
    return county, ext["counties"][county]


def ahj_name(county: str, ahj: str | None) -> str:
    return ext_ahj(county, ahj)[1]["name"]


def resolve_ahj(county: str, city_key: str | None, within_city_limits: bool) -> str:
    """The permit authority for an address: the city when the lot is inside its limits, else the county."""
    if is_ext(county) and city_key and within_city_limits and city_key in load_ext()["counties"][county]["cities"]:
        return city_key
    return county


@cache
def ext_doc_requirements(county: str, ahj: str | None) -> tuple[DocRequirement, ...]:
    key, sec = ext_ahj(county, ahj)
    out = []
    for i, d in enumerate(sec["documents"]):
        if d["stage"] == "resubmittal":
            continue  # handled like Lake's BF31: required on a resubmittal (resubmittal_rule)
        label = DOC_LABELS.get(d["doc_type"], d["doc_type"])
        out.append(
            DocRequirement(
                d["doc_type"],
                label,
                d["condition"],
                d["stage"],
                f"{ext_path(county, key)}/documents[{i}]",
                d["text"],
                VERIFIED,
            )
        )
    return tuple(out)


def resubmittal_rule(county: str, trade: str, ahj: str | None = None) -> dict | None:
    """The document a resubmittal must carry: Lake's BF31, or an ext AHJ's resubmittal cover sheet."""
    if is_ext(county):
        key, sec = ext_ahj(county, ahj)
        for i, d in enumerate(sec["documents"]):
            if d["stage"] == "resubmittal":
                return {
                    "doc_type": d["doc_type"],
                    "source": f"{ext_path(county, key)}/documents[{i}]",
                    "source_text": d["text"],
                    "confidence": VERIFIED,
                }
        return None
    bf = bf31_rule(county, trade)
    return {"doc_type": "bf31_transmittal", "source": bf[0], "source_text": bf[1], "confidence": bf[2]} if bf else None


def license_requirements(county: str, ahj: str | None) -> list[dict]:
    """State license-class rules for pool work plus the AHJ's own contractor registration/account rule."""
    key, sec = ext_ahj(county, ahj)
    out = []
    for i, r in enumerate(load_ext()["state"]["license_requirements"]):
        if r["activity"] in ("pool_construction", "pool_construction_specialty"):
            out.append(
                {
                    "level": "state",
                    "requirement_type": r["requirement_type"],
                    "summary": r["summary"],
                    "blocking": r["blocking_if_missing"],
                    "source": f"fl_pool_extended.json:state/license_requirements[{i}]",
                }
            )
    reg = sec["registration"]
    out.append(
        {
            "level": sec["ahj_type"],
            "requirement_type": reg["requirement_type"],
            "summary": reg["text"],
            "blocking": reg["blocking_if_missing"],
            "source": f"{ext_path(county, key)}/registration",
        }
    )
    return out


def ext_requirements_view(county: str, value: int, facts: dict | None, ahj: str | None) -> RequirementsView:
    key, sec = ext_ahj(county, ahj)
    thr = noc_threshold(county, "pool")
    docs = []
    for r in ext_doc_requirements(county, key):
        d = r.to_dict()
        if facts is not None:
            d["applies"] = r.applies(facts, value, thr)
        docs.append(d)
    resub = resubmittal_rule(county, "pool", key)
    v = RequirementsView(
        county=county,
        trade="pool",
        value=value,
        permit_required=True,
        permit_required_confidence=VERIFIED,
        permit_rule_source=f"{ext_path(county, key)}/pool_note",
        permit_rule_text=sec["pool_note"],
        documents=docs,
        noc_threshold_usd=thr,
        noc_required=value > thr and any(r.doc_type == "noc" for r in ext_doc_requirements(county, key)),
        noc_rule=sec["noc_rule"],
        fees="see the AHJ portal",
        expiry_days=180,
        request_method=sec["inspection_scheduling"],
        resubmittal_rule=resub,
    )
    out = v.to_dict()
    out.update(
        ahj=key,
        ahj_name=sec["name"],
        ahj_type=sec["ahj_type"],
        portal=sec["portal"],
        upload_rules=sec["upload_rules"],
        license_requirements=license_requirements(county, key),
        license_check="Check that the contractor license and registration fit this AHJ with permits.check_license "
        "before permits.submit, and pass ahj to permits.submit.",
    )
    if key == county:
        out["city_ahjs"] = {c: load_ext()["cities"][c]["name"] for c in sec["cities"]}
        out["ahj_note"] = sec["ahj_note"]
    v.__dict__.update(out)
    return v
