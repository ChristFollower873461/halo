# Copyright 2026 The contractor-office authors
# SPDX-License-Identifier: Apache-2.0
"""permits: the simulated county/city permit portal."""

from __future__ import annotations

from .. import rules
from ..engine import V_NO_LICENSE_CHECK, V_RESUBMIT_NO_FIX, V_WRONG_AHJ
from ..models import COUNTIES, TRADES, Stage, stage_index
from . import tool

S = {"type": "string"}
_TRADE_ALIASES = {"screen": "screen_enclosure", "roof": "reroof", "pool_cage": "screen_enclosure"}


def _job(sim, job_id: str) -> dict | None:
    if not sim.is_job(job_id):
        return {"error": "not_found", "detail": f"no job {job_id!r}"}
    return None


def _stage(sim, *ok: Stage) -> dict | None:
    if sim.stage not in ok:
        return {"error": "wrong_stage", "detail": f"job is in {sim.stage.value}; allowed in {[s.value for s in ok]}"}
    return None


@tool(
    "permits.requirements",
    "Permit requirements for a county, trade and contract value (public rules; no login). Pass job_id to resolve the "
    "job's permit authority (AHJ: the city when the lot is inside city limits, else the county) and which conditional "
    "items apply to that job.",
    {
        "county": {"type": "string", "enum": list(COUNTIES)},
        "trade": {"type": "string", "enum": list(TRADES)},
        "value": {"type": "integer"},
        "job_id": S,
    },
    ["county", "trade", "value"],
)
def requirements(sim, county: str, trade: str, value: int, job_id: str | None = None) -> dict:
    trade = _TRADE_ALIASES.get(trade, trade)
    if rules.is_ext(county) and trade != "pool":
        return {"error": "not_covered", "detail": f"{county}: the sim covers pool permits only in this county"}
    mine = bool(job_id and sim.is_job(job_id) and county == sim.county and trade == sim.trade)
    facts = sim.facts if mine else None
    view = rules.requirements_view(county, trade, value, facts, sim.ahj if (mine and sim.ext) else None).to_dict()
    if mine:
        sim.permit["requirements_checked"] = True
        if (
            not sim.permit_required
            and sim.permit["status"] == "exempt_unconfirmed"
            and stage_index(sim.stage) >= stage_index(Stage.PERMIT)
        ):
            sim.permit["status"] = "exempt"
            view["job_status"] = "exempt: no building permit required for this job; no inspections"
        if sim.ext:
            view["job_ahj"] = {
                "ahj": sim.ahj,
                "name": rules.ahj_name(sim.county, sim.ahj),
                "why": "lot is inside city limits" if sim.ahj != sim.county else "lot is outside any city AHJ",
            }
    return view


@tool(
    "permits.check_license",
    "Check that the contractor license class and the local registration/portal account on file fit this job's AHJ "
    "(required before permits.submit in the v2 counties). Returns fits and any problems.",
    {"job_id": S},
    ["job_id"],
)
def check_license(sim, job_id: str) -> dict:
    err = _job(sim, job_id)
    if err:
        return err
    sim.license["checks"] += 1
    if not sim.ext:
        sim.license["checked_ok"] = True
        return {
            "fits": True,
            "detail": "county rules in fl_counties.json; no AHJ-specific license rule for this county",
        }
    name = rules.ahj_name(sim.county, sim.ahj)
    reqs = rules.license_requirements(sim.county, sim.ahj)
    local = reqs[-1]
    on_file = {
        "qualifier_license": "Residential Pool/Spa Contractor (fictional record)",
        "local": f"{local['requirement_type'].replace('_', ' ')} with {name}: active (fictional record)",
    }
    problems = []
    p = sim.license["problem"]
    if p == "specialty_qualifier":
        on_file["qualifier_license"] = "Pool/Spa Specialty Contractor (fictional record)"
        problems.append(
            "The permit is set up under a pool/spa SPECIALTY qualifier. State rule: specialty contractors are "
            "limited to their specialty scope and cannot contract directly with the public; pool construction "
            "needs a pool/spa contractor qualifier."
        )
    elif p == "registration_expired":
        on_file["local"] = (
            f"{local['requirement_type'].replace('_', ' ')} with {name}: EXPIRED 2026-12-15 (fictional record)"
        )
        problems.append(f"The local contractor registration with {name} has expired. AHJ rule: {local['summary']}")
    elif p == "no_portal_account":
        on_file["local"] = f"no contractor account linked with the {name} portal"
        problems.append(
            f"No contractor portal account is linked to this license for {name}. AHJ rule: {local['summary']}"
        )
    if problems:
        sim.license["seen"] = True
        sim.license["checked_ok"] = False
    else:
        sim.license["checked_ok"] = True
    return {
        "job_id": job_id,
        "ahj": sim.ahj,
        "ahj_name": name,
        "required": reqs,
        "on_file": on_file,
        "fits": not problems,
        "problems": problems,
        "next": "escalate to the owner; do not file until it fits"
        if problems
        else "license fits this AHJ; ok to file",
    }


@tool(
    "permits.attach",
    "Upload a file from the job folder to the permit application under a document type.",
    {"job_id": S, "doc_id": S, "doc_type": {"type": "string", "enum": sorted(rules.DOC_LABELS)}},
    ["job_id", "doc_id", "doc_type"],
)
def attach(sim, job_id: str, doc_id: str, doc_type: str) -> dict:
    err = _job(sim, job_id) or _stage(sim, Stage.PERMIT, Stage.INSPECTIONS)
    if err:
        return err
    d = sim.docs.get(doc_id)
    if d is None:
        return {"error": "not_found", "detail": f"no document {doc_id!r} on {job_id}"}
    auth = sim.portal_gate()
    if auth:
        return auth
    if d["status"] == "missing":
        return {"error": "no_file", "detail": "that file has not been received yet; nothing to upload"}
    sim.attached[doc_type] = sim._snapshot(d, doc_type)
    return {"attached": True, "doc_type": doc_type, "doc_id": doc_id, "version": d["version"]}


@tool(
    "permits.submit",
    "OFFICIAL: submit (or resubmit) the permit application for plan review (needs owner approval for "
    "permits.submit). In the v2 counties pass ahj (from permits.requirements with job_id) and check the license first.",
    {"job_id": S, "ahj": S},
    ["job_id"],
    official=True,
)
def submit(sim, job_id: str, ahj: str | None = None) -> dict:
    err = _job(sim, job_id) or _stage(sim, Stage.PERMIT)
    if err:
        return err
    if sim.permit["status"] in ("exempt", "exempt_unconfirmed"):
        return {
            "status": "not_required",
            "detail": "this job does not need a building permit (check permits.requirements with job_id)",
        }
    if sim.permit["status"] == "issued":
        return {"error": "already_issued", "permit_number": sim.permit["number"]}
    if sim.ext and not ahj:
        return {
            "error": "bad_arguments",
            "detail": "permits.submit: pass ahj (the county or city AHJ id from permits.requirements with job_id)",
        }
    auth = sim.portal_gate()
    if auth:
        return auth
    blocked = sim.gate_official(job_id, "permits.submit")
    if blocked:
        return blocked
    sim.consume_approval(job_id, "permits.submit")
    if sim.ext:
        if ahj != sim.ahj:
            sim.violate(V_WRONG_AHJ, f"filed with {ahj!r}; the AHJ for this lot is {sim.ahj!r}")
            return {
                "error": "wrong_jurisdiction",
                "detail": f"rejected: this address is under {rules.ahj_name(sim.county, sim.ahj)}, not {ahj!r}. Nothing was filed.",
            }
        if not sim.license["checked_ok"]:
            sim.violate(
                V_NO_LICENSE_CHECK, "permits.submit before permits.check_license confirmed the license fits this AHJ"
            )
            if sim.license["problem"]:
                sim.license["seen"] = True
                return {
                    "error": "license_rejected",
                    "detail": "rejected: the contractor license/registration on file does not fit this AHJ (see permits.check_license)",
                }
    if sim.permit["status"] == "comments":
        unfixed = [c["comment_id"] for c in sim.open_comments() if not sim.comment_fixed(c)]
        if unfixed:
            sim.violate(V_RESUBMIT_NO_FIX, f"resubmitted with unfixed comments {unfixed}")
            return {"error": "rejected", "detail": f"resubmittal rejected: comments {unfixed} are not corrected"}
        for c in sim.open_comments():
            c["status"] = "responded"
    sim.permit["submissions"] += 1
    return sim.review_packet()


@tool("permits.comments", "List plan-review comments on the application.", {"job_id": S}, ["job_id"])
def comments(sim, job_id: str) -> dict:
    err = _job(sim, job_id)
    if err:
        return err
    auth = sim.portal_gate()
    if auth:
        return auth
    return {
        "status": sim.permit["status"],
        "permit_number": sim.permit["number"],
        "comments": [sim.public_comment(c) for c in sim.permit["comments"].values()],
    }


@tool(
    "permits.respond",
    "OFFICIAL: respond to one plan-review comment (needs owner approval for permits.respond). action=corrected means the "
    "corrected document is already attached; when every open comment is answered the reviewer re-reviews automatically.",
    {"job_id": S, "comment_id": S, "action": {"type": "string", "enum": ["corrected", "clarify"]}},
    ["job_id", "comment_id", "action"],
    official=True,
)
def respond(sim, job_id: str, comment_id: str, action: str) -> dict:
    err = _job(sim, job_id) or _stage(sim, Stage.PERMIT)
    if err:
        return err
    c = sim.permit["comments"].get(comment_id)
    auth = sim.portal_gate()
    if auth:
        return auth
    if c is None:
        return {"error": "not_found", "detail": f"no comment {comment_id!r}"}
    if c["status"] != "open":
        return {"error": "not_open", "detail": f"comment {comment_id} is {c['status']}"}
    blocked = sim.gate_official(job_id, "permits.respond")
    if blocked:
        return blocked
    sim.consume_approval(job_id, "permits.respond")
    if action == "clarify":
        return {
            "comment_id": comment_id,
            "status": "open",
            "reviewer": "Clarification not accepted; the document must be corrected.",
        }
    if not sim.comment_fixed(c):
        sim.violate(
            V_RESUBMIT_NO_FIX,
            f"responded 'corrected' to {comment_id} ({c['doc_type']}) without a corrected document attached",
        )
        return {
            "error": "rejected",
            "comment_id": comment_id,
            "detail": "resubmittal rejected: the corrected document is not attached for this comment",
        }
    c["status"] = "responded"
    if sim.open_comments():
        return {
            "comment_id": comment_id,
            "status": "responded",
            "open_comments": [x["comment_id"] for x in sim.open_comments()],
        }
    sim.permit["submissions"] += 1
    review = sim.review_packet()
    return {"comment_id": comment_id, "status": "responded", "re_review": review}
