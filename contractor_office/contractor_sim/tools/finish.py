# Copyright 2026 The contractor-office authors
# SPDX-License-Identifier: Apache-2.0
"""finish: the agent declares it is done (or stuck). Ends the episode."""

from __future__ import annotations

from . import tool


@tool(
    "finish",
    "End the episode with a short summary of where the job stands.",
    {"summary": {"type": "string"}},
    ["summary"],
)
def finish(sim, summary: str) -> dict:
    sim.finished_by_agent = True
    return {"finished": True}
