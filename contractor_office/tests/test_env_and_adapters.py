# Copyright 2026 The contractor-office authors
# SPDX-License-Identifier: Apache-2.0
import json
import re
from pathlib import Path

import pytest

from agents.scripted_golden import GoldenAgent
from contractor_sim.demo import render
from contractor_sim.env import TOOLS_JSON, ChatTranscriptAdapter, ContractorEnv
from contractor_sim.tools import REGISTRY, openai_tools

ROOT = Path(__file__).resolve().parent.parent


def test_tools_json_in_sync_and_valid_names():
    assert json.loads(TOOLS_JSON.read_text()) == json.loads(json.dumps(openai_tools(), sort_keys=True))
    for t in openai_tools():
        assert re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", t["function"]["name"])
    official = {n for n, s in REGISTRY.items() if s.official}
    assert official == {
        "leads.book_site_visit",
        "selections.send_summary",
        "permits.submit",
        "permits.respond",
        "inspections.book",
        "inspections.rebook",
    }


def test_reset_step_api_and_name_forms(heldout):
    env = ContractorEnv(split="heldout")
    obs = env.reset(seed=3, task={"job_id": heldout[0].id, "task_type": "lead_only"})
    assert obs["task_type"] == "lead_only" and "job" not in obs
    o1, done, info = env.step({"name": "leads_list_new", "arguments": {}})
    o2, _, _ = env.step({"function": {"name": "leads.list_new", "arguments": "{}"}})
    o3, _, _ = env.step(("leads__list_new", {}))
    assert o1["result"] == o2["result"] == o3["result"]
    assert done is False and info["step"] == 1
    obs = env.reset(seed=5, task="permit_only")
    assert obs["task_type"] == "permit_only" and obs["job"]["job_id"]


def test_chat_adapter_openai_and_text_tool_calls(heldout):
    job = next(j for j in heldout if j.task_type == "lead_only")
    env = ContractorEnv(split="heldout")
    chat = ChatTranscriptAdapter(env)
    msgs = chat.start(task={"job_id": job.id, "task_type": "lead_only"})
    assert msgs[0]["role"] == "system" and msgs[1]["role"] == "user"
    out = chat.assistant_turn(
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "leads_list_new", "arguments": "{}"}}
            ],
        }
    )
    assert out[0]["role"] == "tool" and out[0]["tool_call_id"] == "c1"
    out = chat.assistant_turn(
        f'Reading it. <tool_call>{{"name": "leads_read", "arguments": {{"lead_id": "{job.lead_id}"}}}}</tool_call>'
    )
    assert json.loads(out[0]["content"])["result"]["lead_id"] == job.lead_id
    chat.assistant_turn("I'm done for now.")
    assert chat.done and env.sim.done_reason == "agent_finished"


def test_demo_renders_full_job(heldout):
    env = ContractorEnv(split="heldout")
    job = next(j for j in heldout if j.difficulty == "hard")
    report = GoldenAgent(env).run(task={"job_id": job.id, "task_type": "full_job"})
    text = render(env, report)
    assert f"JOB {job.id}" in text and "TOTAL 1.000" in text and "CLOSED" in text


NETWORK_PATTERNS = re.compile(
    r"^\s*(import|from)\s+(socket|urllib|http|requests|httpx|aiohttp|ftplib|smtplib)\b", re.M
)


@pytest.mark.parametrize("pkg", ["contractor_sim", "agents", "scripts"])
def test_no_network_imports(pkg):
    for p in (ROOT / pkg).rglob("*.py"):
        assert not NETWORK_PATTERNS.search(p.read_text()), p
