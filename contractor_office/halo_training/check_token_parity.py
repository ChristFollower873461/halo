# Copyright 2026 The contractor-office authors
# SPDX-License-Identifier: Apache-2.0
"""Check that Halo's offline GRPO rendering trains exactly the tokens the policy sampled.

    python contractor_office/halo_training/check_token_parity.py --model Qwen/Qwen3-4B-Instruct-2507

Builds a dataset row the way `make_offline_grpo_dataset.py` does (a mid-episode chat with tool results and one
assistant turn as raw text), renders it with Halo's own offline GRPO row renderer and tokenizer path, and compares
prompt + completion ids with the ids the engine saw at sampling time: the generation prompt, the sampled text, then
`<|im_end|>` (the stop token the engine sampled) and the `\n` the template writes after it (the one trained token
that was not sampled). Run inside the Halo image from the repository root. Exits non-zero on a mismatch, e.g. for a
template with a thinking switch.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from transformers import AutoTokenizer  # noqa: E402

from halo.data.pipeline.prompt_completion import tokenize_prompt_completions  # noqa: E402
from halo.data.turn_markers import resolve_eos_token_ids  # noqa: E402
from halo_training.engines import ChatRenderer  # noqa: E402
from halo_training.episodes import replay, specs_for_split  # noqa: E402
from scripts.training.grpo.offline import render_offline_grpo_row  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    args = p.parse_args()
    tok = AutoTokenizer.from_pretrained(args.model)
    spec = specs_for_split("train", 1)[0]
    call = lambda name, a: "<tool_call>\n" + json.dumps({"name": name, "arguments": a}) + "\n</tool_call>"  # noqa: E731
    prefix = [call("leads_list_new", {}), "Let me think.", call("leads_read", {"lead_id": "nope"})]
    state = replay(spec, prefix)
    cands = [call("leads_read", {"lead_id": "L-1"}), "I will finish now."]
    renderer = ChatRenderer(tok, state.env.tools)
    gen_prompt = renderer(state.messages)
    row = {
        "prompt": state.messages,
        "completions": [[{"role": "assistant", "content": c}] for c in cands],
        "rewards": [1.0, 0.0],
        "tools": json.dumps(state.env.tools),
    }
    rendered = render_offline_grpo_row(dict(row), tok, tools_field="tools", reasoning_effort_field=None)
    eos = resolve_eos_token_ids(tok)
    prompt_ids, completion_ids = tokenize_prompt_completions(
        rendered["prompt"],
        rendered["completions"],
        tok,
        max_prompt_length=None,
        max_completion_length=None,
        truncation_mode="keep_end",
        joint_boundary=False,
        eos_token_ids=eos,
    )
    end_of_turn = tok("<|im_end|>\n", add_special_tokens=False)["input_ids"]
    gen_ids = renderer.ids(gen_prompt)
    ok = True
    for cand, comp in zip(cands, completion_ids, strict=True):
        # what the engine saw and wrote: the generation prompt's ids, then the sampled turn up to its stop token
        sampled = gen_ids + tok(cand, add_special_tokens=False)["input_ids"]
        trained = prompt_ids + comp
        match = trained == sampled + end_of_turn
        print(
            json.dumps(
                {
                    "candidate": cand[:40],
                    "trained_equals_sampled_plus_end_of_turn": match,
                    "prompt_tokens": len(prompt_ids),
                    "completion_tokens": len(comp),
                    "completion_head": tok.decode(comp[:12]),
                    "trained_tail": tok.decode(trained[len(sampled) :]),
                }
            )
        )
        if not match:
            ok = False
            k = next(
                (i for i, (x, y) in enumerate(zip(trained, sampled + end_of_turn, strict=False)) if x != y),
                min(len(trained), len(sampled) + len(end_of_turn)),
            )
            print(
                "first difference at",
                k,
                repr(tok.decode(trained[max(0, k - 20) : k + 20])),
                "vs",
                repr(tok.decode((sampled + end_of_turn)[max(0, k - 20) : k + 20])),
            )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
