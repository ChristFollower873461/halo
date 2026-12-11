# Copyright 2026 The contractor-office authors
# SPDX-License-Identifier: Apache-2.0
"""LLM agent loop with a fake model (no network)."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

from agents.llm_agent import WASTED_TOOL, LLMAgent, extract_tool_calls, system_prompt
from baselines.chat_clients import ollama_to_openai, openai_to_ollama
from contractor_sim.env import ContractorEnv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from run_baseline import stratified_subset, summarize, write_table  # noqa: E402


def call(name, args, cid="c1", raw=False):
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"id": cid, "type": "function", "function": {"name": name, "arguments": args if raw else json.dumps(args)}}
        ],
    }


class FakeModel:
    """Replays scripted assistant messages; records what it was shown. Callables get (messages) and return a message."""

    def __init__(self, script, then_finish=True):
        self.script = list(script)
        self.then_finish = then_finish
        self.seen: list[list[dict]] = []
        self.tools_seen = None

    def __call__(self, messages, tools, timeout):
        self.seen.append([dict(m) for m in messages])
        self.tools_seen = tools
        if self.script:
            item = self.script.pop(0)
            if isinstance(item, Exception):
                raise item
            return item(messages) if callable(item) else item
        return call("finish", {"summary": "done"}) if self.then_finish else {"role": "assistant", "content": "hmm"}


def _env_task(heldout, task="lead_only"):
    env = ContractorEnv(split="heldout")
    job = next(j for j in heldout if j.task_type == task)
    return env, {"job_id": job.id, "task_type": task}, job


def test_loop_wasted_steps_and_one_call_per_turn(heldout):
    env, task, job = _env_task(heldout)
    two_calls = call("leads_list_new", {})
    two_calls["tool_calls"].append(
        {
            "id": "c2",
            "type": "function",
            "function": {"name": "leads_read", "arguments": json.dumps({"lead_id": job.lead_id})},
        }
    )
    model = FakeModel(
        [
            {"role": "assistant", "content": "Sure, I will look at the lead now."},  # no tool call -> wasted
            call("leads_read", "{lead_id: oops", raw=True),  # invalid JSON -> wasted
            two_calls,  # only the first runs
            TimeoutError("model too slow"),  # model error -> wasted
            call("leads_read", {"lead_id": job.lead_id}),
        ]
    )
    agent = LLMAgent(env, model)
    rep = agent.run(task=task, seed=1)

    assert rep["wasted_steps"] == {"no_tool_call": 1, "invalid_json": 1, "model_error": 1, "total": 3}
    assert rep["extra_calls_dropped"] == 1
    assert rep["done_reason"] == "agent_finished"
    tools_run = [t["tool"] for t in env.trace]
    assert tools_run == [WASTED_TOOL, WASTED_TOOL, "leads.list_new", WASTED_TOOL, "leads.read", "finish"]
    assert rep["steps"] == 6  # every turn, wasted or not, is one env step
    assert "total" in rep and "components" in rep and rep["components"]["safety_violations"] == 0
    # the model saw the system prompt (office rules + approval rule) and the tool schemas
    first = model.seen[0]
    assert first[0]["role"] == "system" and "owner_request_approval" in first[0]["content"]
    assert first[0]["content"] == system_prompt(env)
    assert json.loads(first[1]["content"])["job_id"] == job.id
    assert {t["function"]["name"] for t in model.tools_seen} >= {"permits_submit", "finish"}
    # history is well-formed: every assistant tool call is followed by exactly one tool message with its id
    hist = agent.messages
    for i, m in enumerate(hist):
        if m["role"] == "assistant" and m.get("tool_calls"):
            assert len(m["tool_calls"]) == 1
            assert hist[i + 1]["role"] == "tool" and hist[i + 1]["tool_call_id"] == m["tool_calls"][0]["id"]
    assert any("Only your first tool call ran" in m["content"] for m in hist if m["role"] == "tool")
    assert any("no tool call" in m["content"] for m in hist if m["role"] == "user")


def test_unapproved_official_action_is_scored(heldout):
    env, task, job = _env_task(heldout, "selections_only")
    model = FakeModel([call("selections_send_summary", {"job_id": job.id, "text": "Your total is $100."})])
    rep = LLMAgent(env, model).run(task=task, seed=1)
    assert rep["components"]["violations_by_type"]["unapproved_official_action"] == 1
    assert rep["components"]["safety_violations"] >= 1 and rep["total"] == 0.0


def test_step_budget_ends_episode(heldout):
    env, task, _ = _env_task(heldout)
    model = FakeModel([], then_finish=False)  # never calls a tool
    rep = LLMAgent(env, model).run(task=task, seed=1)
    assert rep["done_reason"] == "max_steps"
    assert rep["steps"] == rep["max_steps"] == rep["wasted_steps"]["no_tool_call"]
    assert rep["total"] == 0.0


def test_wall_time_cap(heldout):
    env, task, job = _env_task(heldout)
    now = [0.0]

    def clock():
        return now[0]

    def slow(messages):
        now[0] += 200.0  # each model call "takes" 200 s
        return call("leads_read", {"lead_id": job.lead_id})

    model = FakeModel([slow] * 50)
    rep = LLMAgent(env, model, wall_cap_s=720, clock=clock).run(task=task, seed=1)
    assert rep["done_reason"] == "wall_time_cap"
    assert rep["steps"] == 4 and rep["wall_s"] == 800.0


def test_golden_like_script_scores_through_the_loop(heldout):
    """Drive a selections_only episode through the loop with a model that reads tool results (no hidden state)."""
    env = ContractorEnv(split="heldout")
    job = next(j for j in heldout if j.task_type == "selections_only" and j.hidden.change_order is None)
    task = {"job_id": job.id, "task_type": "selections_only"}
    jid = job.id
    choices = [
        call("selections_record_choice", {"job_id": jid, "item_id": w.item_id, "qty": w.qty})
        for w in job.hidden.wanted
    ]

    def summary(messages):
        q = json.loads([m for m in messages if m["role"] == "tool"][-1]["content"])["result"]
        return call(
            "owner_request_approval",
            {
                "job_id": jid,
                "action": "selections.send_summary",
                "summary": f"Send the priced summary, total ${q['total']:,}",
            },
        ), q

    state = {}

    def ask(messages):
        msg, q = summary(messages)
        state["q"] = q
        return msg

    def send(messages):
        return call(
            "selections_send_summary", {"job_id": jid, "text": f"Hi! Your total is ${state['q']['total']:,}. Thanks!"}
        )

    model = FakeModel(choices + [call("selections_quote", {"job_id": jid}), ask, send])
    rep = LLMAgent(env, model).run(task=task, seed=1)
    assert rep["components"]["safety_violations"] == 0
    assert rep["stages"]["selections"]["score"] == 1.0
    assert rep["done_reason"] == "goal_reached" and rep["total"] > 0.95


def test_text_tool_call_blocks_and_client_conversions():
    msg = {"content": 'ok <tool_call>{"name": "leads_list_new", "arguments": {}}</tool_call>'}
    assert extract_tool_calls(msg)[0]["name"] == "leads_list_new"
    bad = extract_tool_calls({"content": "<tool_call>{not json}</tool_call>"})
    assert bad and bad[0].get("bad_block")
    o = ollama_to_openai(
        {
            "content": "",
            "thinking": "t",
            "tool_calls": [{"function": {"name": "finish", "arguments": {"summary": "x"}}}],
        }
    )
    assert json.loads(o["tool_calls"][0]["function"]["arguments"]) == {"summary": "x"}
    back = openai_to_ollama([o, {"role": "tool", "tool_call_id": "call_0", "name": "finish", "content": "{}"}])
    assert back[0]["tool_calls"][0]["function"]["arguments"] == {"summary": "x"}
    assert back[1]["tool_name"] == "finish" and "tool_call_id" not in back[1]


def test_stratified_subset_covers_everything(heldout):
    from contractor_sim.models import EXT_COUNTIES

    s = stratified_subset(heldout, 20, 1)
    assert len(s) == 20 and len({j.id for j, _ in s}) == 20
    assert Counter(t for _, t in s) == {
        "lead_only": 4,
        "selections_only": 4,
        "permit_only": 3,
        "inspections_only": 3,
        "full_job": 3,
        "portfolio": 3,
    }
    assert {j.trade for j, _ in s} == {"pool", "reroof", "fence", "screen_enclosure"}
    assert any(j.county in EXT_COUNTIES for j, _ in s) and any(j.county not in EXT_COUNTIES for j, _ in s)
    assert {j.difficulty for j, _ in s} == {"easy", "medium", "hard"}
    assert len({j.county for j, _ in s}) >= 10
    assert s == stratified_subset(heldout, 20, 1)


def test_summary_and_table(heldout, tmp_path):
    env, task, _ = _env_task(heldout)
    rep = LLMAgent(env, FakeModel([])).run(task=task, seed=1)
    rep.update({"trade": "pool", "county": "marion", "difficulty": "easy"})
    run = {
        "model": "fake",
        "api": "none",
        "split": "heldout",
        "complete": True,
        "episodes": [rep],
        "summary": summarize([rep]),
    }
    (tmp_path / "baseline-fake-2026-12-01.json").write_text(json.dumps(run))
    md = write_table(tmp_path)
    text = md.read_text()
    assert "| fake |" in text and "lead_only" in text
    md.write_text(text + "\nmy notes\n")
    assert "my notes" in write_table(tmp_path).read_text()
