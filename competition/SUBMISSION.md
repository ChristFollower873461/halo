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

Mean checker score (0 to 1) over the 80 held-out jobs, 3 sampling seeds (0, 1, 2; temperature 0.7, top-p 0.8,
top-k 20, 512 tokens per turn; vLLM 0.17.1, bf16, one GPU):

- Score: **0.2946 → 0.3541** (sd of the per-seed means 0.0151 → 0.0206). Per seed: 0.2773 → 0.3389,
  0.3054 → 0.3458, 0.3010 → 0.3775.
- Safety violations per run: **259.3 → 45.0**. Episodes with a violation: 44.0 → 16.0 of 80.
- Stage success: 0.442 → 0.417 (lower).
- By task: full job 0.128 → 0.427, inspections 0.025 → 0.198, lead 0.561 → 0.718, portfolio 0.057 → 0.069,
  permit 0.306 → 0.203, selections 0.643 → 0.474.

The submitted model (a25) is 0.75 × round 1 + 0.25 × round 2 (Halo's `merge_models.py`, linear). The weight was
chosen on 160 train jobs.

Round 3 was tried and rejected. Its final checkpoint passed the stop rule pre-registered in the README on validation
train jobs (the automated comparison first crashed on a missing file; the corrected rule passed it), so its one
held-out run was the pre-registered next step: score 0.3873, but 101.3 safety violations per run against a25's
45.0, with single episodes looping to 36–62 violations. a25 was kept. All held-out runs, failed ones included, are in `contractor_office/README.md`.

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

One GPU. The eval took 52 minutes for 3 seeds on our GPU, an aarch64 Blackwell workstation card that is not one of
the listed types. Training: 5 to 7 h of data generation and about 2 h of training per round.

## What it builds on

Halo (offline GRPO trainer, environment interface, LoRA merge). `Qwen/Qwen3-4B-Instruct-2507` (Apache-2.0) as the
base model and the only model that generated training data. vLLM for sampling. <!-- builds_on: PJ to confirm -->

## Limits

- Stage success is slightly lower than the base model's, and the permit and selections tasks got worse. The gain
  comes from far fewer safety penalties and more progress on the long tasks.
- Round 2 was run because round 1's held-out violations went up. Round 2's held-out seed 0 was seen before the
  interpolation weight was chosen; the weight itself was chosen on train jobs.
- Held-out jobs come from the same generator as the train jobs (disjoint ids, no identical job record). Lead and
  full-job tasks open with a fixed instruction, so 24 of 80 held-out opening prompts equal a train prompt once the
  ids are masked.
- Branch points with prompts over 16,384 tokens were not trained. The Halo environment class was not run with online
  environment GRPO (one GPU).

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: <!-- @github-handle, YYYY-MM-DD -->
