---
license: apache-2.0
task_categories:
  - reinforcement-learning
tags:
  - halo
  - white-circle-halo-competition
  - grpo
  - tool-use
configs:
  - config_name: round1
    data_files: round1/contractor-office-offline-grpo.jsonl
  - config_name: round2
    data_files: round2/contractor-office-offline-grpo-round2.jsonl
  - config_name: round3
    data_files: round3/round3-train.jsonl
---

# contractor-office-offline-grpo — offline GRPO groups from a contractor-office simulator

**Made for the White Circle Halo Competition (track `ft-hf`).** This is the full training set of https://huggingface.co/PhillyCheese111221/contractor-office-qwen3-4b-halo.

Each row is one group in Halo's offline GRPO format:
- `prompt`: the chat up to a branch turn (system prompt, task, tool calls and results so far);
- `completions`: candidate next assistant turns, one turn each (the raw text the model sampled);
- `rewards`: for each candidate, the simulator checker's score of the episode the policy then played to the end;
- `tools`: the 29 tool schemas, passed to the chat template;
- bookkeeping: `job_id`, `task_type`, `branch_turn`, `point`, `checker_totals`, `violations` (round 3 also `source`).

| Config | Policy that generated it | Groups | Reward |
|---|---|---|---|
| round1 | Qwen/Qwen3-4B-Instruct-2507 | 611 | checker score without its floor at 0 |
| round2 | round-1 model | 617 | same |
| round3 | a25 = 0.75 × round 1 + 0.25 × round 2 | 188 (141 new + 47 rescored from rounds 1–2; `round3-train.jsonl`, the file trained on; `round3.jsonl` = the 141 new) | same, floored at −0.5; groups with spread < 0.05 dropped |

Sidecar files per round: `*.base.jsonl` (the policy's own episode on each job), `*.playouts.jsonl` (every
playout's turns and checker report), `*.meta.json` (generation arguments), round 3 `*.points.jsonl`.

All customers, addresses and prices are fake (the sim's fake names, 555-01xx phones and example.com emails; one sampled turn in round 1 invents the placeholder address office@contractor.com); county rules come from public permit pages. Only train jobs
(`J-*`) appear; the 80 held-out jobs (`H-*`) are not in any file. Generated with vLLM 0.17.1 from the models above
only; no other model's output is in the data, labels or rewards. Code:
https://github.com/ChristFollower873461/halo/tree/work/contractor_office/halo_training/make_offline_grpo_dataset.py.

The submitted model is round 3. Rounds 1 and 2 data trained the earlier versions it starts from.
