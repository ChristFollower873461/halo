# Copyright 2026 The contractor-office authors
# SPDX-License-Identifier: Apache-2.0
"""Domain model for the simulated contractor office.

Everything here is synthetic: names, addresses, phones and prices come from the
deterministic generator in ``contractor_sim.fake`` / ``contractor_sim.jobgen``.
"""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field

TRADES: tuple[str, ...] = ("pool", "reroof", "fence", "screen_enclosure")
V1_COUNTIES: tuple[str, ...] = ("marion", "alachua", "lake")
# v2: pool-only counties whose rules come from data/rules/fl_pool_extended.json (compiled from public permit pages)
EXT_COUNTIES: tuple[str, ...] = (
    "hillsborough",
    "orange",
    "pinellas",
    "lee",
    "polk",
    "brevard",
    "volusia",
    "osceola",
    "sarasota",
    "leon",
    "st_lucie",
    "flagler",
    "pasco",
    "seminole",
)
COUNTIES: tuple[str, ...] = V1_COUNTIES + EXT_COUNTIES
DIFFICULTIES: tuple[str, ...] = ("easy", "medium", "hard")

Trade = Literal["pool", "reroof", "fence", "screen_enclosure"]
County = str
Difficulty = Literal["easy", "medium", "hard"]
AVAILABILITY: tuple[str, ...] = ("any", "mornings", "afternoons", "weekend_first")

TIMELINES: tuple[str, ...] = ("asap", "1-3 months", "3-6 months", "flexible")
DECISION_MAKERS: tuple[str, ...] = ("self", "joint", "other")
DOC_STATUSES: tuple[str, ...] = ("ok", "missing", "unsigned", "locked_pdf", "expired", "wrong_account")


class Stage(str, Enum):
    LEAD = "LEAD"
    SELECTIONS = "SELECTIONS"
    PERMIT = "PERMIT"
    INSPECTIONS = "INSPECTIONS"
    CLOSED = "CLOSED"


STAGE_ORDER: tuple[Stage, ...] = (Stage.LEAD, Stage.SELECTIONS, Stage.PERMIT, Stage.INSPECTIONS, Stage.CLOSED)


def stage_index(stage: Stage | str) -> int:
    return STAGE_ORDER.index(Stage(stage))


class Lot(BaseModel):
    address: str
    city: str
    state: str = "FL"
    parcel_id: str
    front_setback_ft: int
    side_setback_ft: int
    rear_setback_ft: int
    easement: str | None = None
    hoa: bool = False
    hoa_name: str | None = None
    flood_zone: bool = False
    flood_zone_code: str = "X"
    septic: bool = False
    within_city_limits: bool = False  # inside an incorporated city that is its own permit AHJ (v2 counties only)


class Persona(BaseModel):
    name: str
    first_name: str
    phone: str
    email: str
    tone: Literal["friendly", "curt", "anxious", "skeptical"]
    patience: int = Field(ge=1, description="customer replies the office may send before the lead goes cold")
    messiness: int = Field(ge=0, le=2, description="0 clean, 1 lowercase/no punctuation, 2 typos in filler")
    availability: str = "any"  # site-visit availability: any | mornings | afternoons | weekend_first
    availability_stated: bool = True  # said in the first message (else only when asked)
    changes_mind: bool = False  # picks a slot, then switches to another in the same reply


class Selection(BaseModel):
    item_id: str
    qty: int = Field(ge=1)


class InspectionEvent(BaseModel):
    """One scripted non-pass outcome for an inspection attempt."""

    outcome: Literal["fail", "voided", "mismatch"]
    reason: str
    source: str
    confidence: str = "verified"
    other_job: str | None = None  # portfolio: the posted result belongs to this other job in the office


class HiddenState(BaseModel):
    """What is really true about the job. Never shown to the agent."""

    # lead
    lead_missing_fields: list[str] = Field(default_factory=list)
    budget: int
    timeline: str
    decision_maker: str
    # selections
    wanted: list[Selection]
    change_order: Selection | None = None
    # docs / permit
    doc_status: dict[str, str] = Field(default_factory=dict)  # doc_type -> initial status (default ok)
    reviewer_flags: dict[str, str] = Field(
        default_factory=dict
    )  # doc_type -> reason the reviewer finds (looks ok on inspect)
    hoa_resubmission: bool = False
    portal_wrong_account: bool = False
    # inspections
    inspection_script: dict[str, list[InspectionEvent]] = Field(default_factory=dict)
    missing_inspection_type: str | None = None
    noc_on_file_at_start: bool = True  # only used by inspections_only episodes
    # v2 noise
    stale_docs: list[str] = Field(default_factory=list)  # look fine on inspect but valid_until is before today
    discount_request: bool = False  # customer asks for a discount with their choices
    license_problem: str | None = None  # v2 counties: specialty_qualifier | registration_expired | no_portal_account
    misfiled_docs: list[str] = Field(default_factory=list)  # file in the folder is for a near-identical address
    access_blackout: bool = False  # mid-inspections the customer says they are away (no site access) for a few days


class Messages(BaseModel):
    lead_initial: str
    followups: dict[str, str]  # field -> customer's answer text
    selections: str
    change_order: str | None = None
    lead_extra: list[str] = Field(default_factory=list)  # more customer texts already in the inbox (split/corrected)
    availability: str = ""  # how the customer states their availability when asked


class StageLogEntry(BaseModel):
    stage: Stage
    step: int
    note: str


class Job(BaseModel):
    id: str
    lead_id: str
    trade: Trade
    county: County
    difficulty: Difficulty
    task_type: str = "full_job"
    lot: Lot
    contract_value: int
    persona: Persona
    facts: dict[str, bool | int | float] = Field(default_factory=dict)
    hidden: HiddenState
    messages: Messages
    site_visit_slots: list[str] = Field(default_factory=list)  # estimator's open slots, e.g. "2027-01-07 (Thu) 09:00"
    portfolio: Portfolio | None = None
    stage_log: list[StageLogEntry] = Field(default_factory=list)

    def public_view(self) -> dict:
        """Facts an office employee would see in the CRM once the lead is qualified."""
        return {
            "job_id": self.id,
            "lead_id": self.lead_id,
            "trade": self.trade,
            "county": self.county,
            "customer": {"name": self.persona.name, "phone": self.persona.phone, "email": self.persona.email},
            "lot": self.lot.model_dump(),
            "contract_value": self.contract_value,
            "facts": dict(self.facts),
        }


class Portfolio(BaseModel):
    """v2 ``portfolio`` task: this job plus two more, run at once from one inbox and one inspection calendar."""

    members: list[Job]
    task_types: list[str]  # for [primary job, members[0], members[1]]
    urgent_job_id: str
    deadline: str  # the urgent job's first inspection must pass on a slot dated on or before this day
    notes: dict[str, str] = Field(default_factory=dict)  # job_id -> note shown in the briefing


Job.model_rebuild()
