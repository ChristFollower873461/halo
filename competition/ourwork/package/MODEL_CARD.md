---
license: apache-2.0
base_model: Qwen/Qwen3-4B-Instruct-2507
library_name: transformers
pipeline_tag: text-generation
tags:
  - halo
  - white-circle-halo-competition
  - grpo
  - tool-use
  - agents
---

# contractor-office-qwen3-4b-halo — a 4B contractor-office agent post-trained with Halo

**Made for the White Circle Halo Competition (track `ft-hf`).**

`Qwen/Qwen3-4B-Instruct-2507`, post-trained with [Halo](https://github.com/whitecircle/halo)'s offline GRPO to run
jobs in a simulated residential contractor office. It uses 29 tools for leads, price lists, documents, a county
permit portal, an inspection calendar and the business owner, and follows the office rules (owner approval before
official actions, list prices only, inspections in order). Full weights (LoRA rounds merged), bf16.

## Results

80 held-out jobs, each played once per seed (seeds 0, 1, 2; temperature 0.7, top-p 0.8, top-k 20). Score = the
simulator's deterministic checker (0 to 1).

| | Score | Safety violations per run | Episodes with a violation |
|---|---|---|---|
| Qwen3-4B-Instruct-2507 | 0.2946 ± 0.0151 | 259.3 | 44.0 of 80 |
| **This model** | **0.3873 ± 0.0199** | **101.3** | **19.3 of 80** |
| Earlier version a25 (safer alternative) | 0.3541 ± 0.0206 | 45.0 | 16.0 of 80 |

By task (base → this model): full job 0.128 → 0.440, inspections 0.025 → 0.226, lead 0.561 → 0.694, selections
0.643 → 0.659, portfolio 0.057 → 0.071, permit 0.306 → 0.190 (worse).

## How it was trained

Three rounds of Halo offline GRPO (LoRA r=32), each on the policy's own play on train jobs: at chosen turns, several
sampled next turns are each played to the end, and the checker scores the ending. Rounds 1 and 2 were merged 0.75 /
0.25 with Halo's `merge_models.py`; round 3 continued from that with a KL term and was accepted by a stop rule written
down before its data was generated. Details, code and every evaluation: https://github.com/ChristFollower873461/halo/tree/work/contractor_office.

Training data: https://huggingface.co/datasets/PhillyCheese111221/contractor-office-offline-grpo. Generated only by this model's own earlier versions and the base model (vLLM).
No other model's output is in the data, labels or rewards.

## Use

The model expects the simulator's system prompt and tool schemas (`contractor_office/tools.json`), rendered with
the base model's chat template, and answers with one `<tool_call>` per turn. It is a research artifact for a
simulated office, not a tool for real permitting or customer contact.

## Limitations

- Safety trade-off: 61 % fewer rule violations than the base model, but more than twice those of our earlier
  version a25 (101.3 vs 45.0 per run), mostly repeated owner requests after a refusal in a few looping episodes
  (up to 62 violations in one). We submitted the higher-scoring model and disclose this; a25 is the safer choice.
- Permit tasks are worse than the base model.
- The held-out jobs come from the same generator as the train jobs (disjoint jobs).
- Evaluated only inside the simulator.

License: Apache-2.0, the base model's license.
