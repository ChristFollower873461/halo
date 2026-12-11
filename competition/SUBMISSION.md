# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: none
- Team lead: <!-- @github-handle (PJ to fill) -->
- Branch of the public fork that holds the final code: <!-- for example work (PJ to fill) -->

## What changed and why

`contractor_office/` adds a deterministic contractor-office simulator to Halo: 29 tools across leads, price lists,
documents, a county permit portal, an inspection calendar and the business owner. It has 6 task types, and its
rule-based checker scores stage success, efficiency and 8 kinds of safety violation. `halo_training/environment.py`
registers it as Halo environment `contractor_office`, graded by the checker. The model is post-trained with Halo's
offline GRPO, because Halo's environment GRPO needs a rollout server on separate GPUs. The data is the base model's
own play on the 320 train jobs. At 2 random turns per episode it samples 8 candidate next turns and plays each to the
end with the base model; the checker's score of that ending is the candidate's reward. Each completion is one
assistant turn, so no tool output is trained. Halo's own code is unchanged.

## Result

<!-- DRAFT: filled from the eval runs. Mean checker score (0-1) over the 80 held-out jobs, 3 seeds, base vs trained,
plus safety violations. -->

## How to reproduce

```bash
# eval (finetune.eval_command): needs vLLM, e.g. in Halo's vLLM image; --engine hf runs in the Halo training image
python contractor_office/halo_training/eval_heldout.py --model Qwen/Qwen3-4B-Instruct-2507 --seeds 0 1 2
# data (finetune.dataset_code), then training (finetune.command)
python contractor_office/halo_training/make_offline_grpo_dataset.py --model Qwen/Qwen3-4B-Instruct-2507 --seed 1234 \
    --out contractor_office/data/halo/offline-grpo.jsonl
python scripts/training/grpo/offline.py contractor_office/configs/offline-grpo-qwen3-4b-instruct-contractor.yaml \
    --output_dir=<dir>
python scripts/after_training/merge_peft_adapters.py --adapter_dir <dir>/checkpoint-79 --output_dir <merged>
python contractor_office/halo_training/restore_base_files.py <merged> --base Qwen/Qwen3-4B-Instruct-2507  # for vLLM
```

<!-- GPUs, GPU type, minutes: filled from the runs. -->

## What it builds on

Halo (offline GRPO trainer, environment interface, LoRA merge). `Qwen/Qwen3-4B-Instruct-2507` (Apache-2.0) as the
base model and the only model that generated training data. vLLM for sampling. <!-- builds_on: PJ to confirm -->

## Limits

<!-- DRAFT: filled with the results. -->

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: <!-- @github-handle, YYYY-MM-DD -->
