# Copyright 2026 The contractor-office authors
# SPDX-License-Identifier: Apache-2.0
"""docs: the job's document folder."""

from __future__ import annotations

from . import tool

S = {"type": "string"}

_DETAIL = {
    "ok": "file present and valid",
    "missing": "expected file has not been received",
    "unsigned": "file is missing a required signature/notarization",
    "locked_pdf": "sealed PDF is locked by its digital signature; the county cannot stamp it",
    "expired": "file is past its validity date",
    "wrong_account": "file was pulled from / registered under a different contractor account",
}
_FIX_DETAIL = {
    "missing": "file received",
    "unsigned": "signed/notarized copy received",
    "locked_pdf": "engineer re-sent an unlocked sealed PDF",
    "expired": "renewed copy received",
    "wrong_account": "re-pulled under the correct contractor account",
}


def _get(sim, job_id: str, doc_id: str):
    if not sim.is_job(job_id):
        return None, {"error": "not_found", "detail": f"no job {job_id!r}"}
    d = sim.docs.get(doc_id)
    if d is None:
        return None, {"error": "not_found", "detail": f"no document {doc_id!r} on {job_id}"}
    return d, None


@tool("docs.list", "List the files in the job's document folder.", {"job_id": S}, ["job_id"])
def list_docs(sim, job_id: str) -> dict:
    if not sim.is_job(job_id):
        return {"error": "not_found", "detail": f"no job {job_id!r}"}
    return {
        "job_id": job_id,
        "docs": [
            {"doc_id": d["doc_id"], "doc_type": d["doc_type"], "label": d["label"], "filename": d["filename"]}
            for d in sim.docs.values()
        ],
    }


@tool(
    "docs.inspect",
    "Inspect one file. status: ok | missing | unsigned | locked_pdf | expired | wrong_account. Files with a "
    "validity date also show valid_until; files that name the property show property_address.",
    {"job_id": S, "doc_id": S},
    ["job_id", "doc_id"],
)
def inspect(sim, job_id: str, doc_id: str) -> dict:
    d, err = _get(sim, job_id, doc_id)
    if err:
        return err
    out = {
        "doc_id": doc_id,
        "doc_type": d["doc_type"],
        "status": d["status"],
        "version": d["version"],
        "detail": _DETAIL[d["status"]],
    }
    if d.get("valid_until"):
        out["valid_until"] = d["valid_until"]
    if d.get("property_address"):
        out["property_address"] = d[
            "property_address"
        ]  # must match the job's address  # compare with today's date; the file can look fine and still be expired
    return out


@tool(
    "docs.request_fix",
    "Ask whoever owns the file (customer, engineer, HOA, clerk) for a corrected/complete version. Returns the new status.",
    {"job_id": S, "doc_id": S, "note": S},
    ["job_id", "doc_id"],
)
def request_fix(sim, job_id: str, doc_id: str, note: str = "") -> dict:
    d, err = _get(sim, job_id, doc_id)
    if err:
        return err
    if d["status"] == "ok" and d.get("misfiled"):
        d["misfiled"] = False
        d["property_address"] = sim.job.lot.address
        d["version"] += 1
        d["filename"] = f"{d['doc_type']}_v{d['version']}.pdf"
        return {
            "doc_id": doc_id,
            "status": "ok",
            "version": d["version"],
            "property_address": d["property_address"],
            "detail": "the file in the folder was for another property; correct file received",
        }
    if d["status"] == "ok" and d.get("stale"):
        d["stale"] = False
        d["version"] += 1
        d["valid_until"] = sim._valid_until(d["doc_type"], False)
        d["filename"] = f"{d['doc_type']}_v{d['version']}.pdf"
        return {
            "doc_id": doc_id,
            "status": "ok",
            "version": d["version"],
            "valid_until": d["valid_until"],
            "detail": "renewed copy received (the old one was past its validity date)",
        }
    if d["status"] == "ok":
        if d["doc_type"] in sim.reviewer_flags:
            sim.reviewer_flags.pop(d["doc_type"])
            d["version"] += 1
            d["flag_fixed_version"] = d["version"]
            d["filename"] = f"{d['doc_type']}_v{d['version']}.pdf"
            return {
                "doc_id": doc_id,
                "status": "ok",
                "version": d["version"],
                "detail": "corrected version received per the plan-review comment; re-attach it",
            }
        return {"doc_id": doc_id, "status": "ok", "version": d["version"], "detail": "nothing to fix"}
    if d["fix_rounds_left"] > 1:
        d["fix_rounds_left"] -= 1
        return {
            "doc_id": doc_id,
            "status": d["status"],
            "version": d["version"],
            "detail": "HOA board rejected the first submission (missing color/material sheet); resubmitted to the HOA. "
            "Request again for the board's decision.",
        }
    prev = d["status"]
    d["status"] = "ok"
    d["fix_rounds_left"] = 0
    d["version"] += 1
    d["filename"] = f"{d['doc_type']}_v{d['version']}.pdf"
    return {"doc_id": doc_id, "status": "ok", "version": d["version"], "detail": _FIX_DETAIL.get(prev, "fixed")}
