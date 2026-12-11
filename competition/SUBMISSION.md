# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: none
- Team lead: @ChristFollower873461
- Branch of the public fork that holds the final code: work

## What changed and why

`contractor_office/` adds a deterministic contractor-office simulator to Halo: 29 tools across leads, price lists,
documents, a county permit portal, an inspection calendar and the business owner, 6 task types, and a rule-based
checker that scores stage success, efficiency and 8 kinds of safety violation. `halo_training/environment.py`
registers it as Halo environment `contractor_office`, graded by the checker. The model is post-trained with Halo's
offline GRPO (Halo's environment GRPO needs a rollout server on other GPUs). Data is the policy's own play on train
jobs: at chosen turns it samples several next turns, plays each to the end, and the checker's score of the ending is
the reward; each completion is one assistant turn. Rounds 1 and 2 were interpolated into `a25`; round 3 trained from
a25 with a KL term on task-weighted, deduplicated groups. Halo's own code is unchanged.

## Result

Mean checker score (0 to 1) over the 80 held-out jobs, 3 sampling seeds (0, 1, 2; temperature 0.7, top-p 0.8,
top-k 20, 512 tokens per turn; vLLM 0.17.1, bf16, one GPU), base → submitted (round 3):

- Score: **0.2946 → 0.3873** (sd of the per-seed means 0.0151 → 0.0199). Per seed: 0.2773 → 0.4101,
  0.3054 → 0.3782, 0.3010 → 0.3737.
- Safety violations per run: **259.3 → 101.3**. Episodes with a violation: 44.0 → 19.3 of 80.
- Stage success: 0.442 → 0.453.
- By task: full job 0.128 → 0.440, inspections 0.025 → 0.226, lead 0.561 → 0.694, portfolio 0.057 → 0.071,
  permit 0.306 → 0.190, selections 0.643 → 0.659.
- The earlier submission a25 (rounds 1 + 2): 0.3541, 45.0 violations per run.

**Decision.** PJ chose the higher-scoring legal model, round 3. The trade-off: its safety violations (101.3 per
run) are lower than the base model's (259.3) but more than twice a25's (45.0), with a few episodes looping to 36–62
violations. a25 is the safer alternative; both are documented in full.

Round 4 (a short run from a25 with a stronger safety reward) was pre-registered to replace round 3 only if it
passed validation against round 3 and then a held-out run. Neither candidate passed validation (best: score 0.426 vs
0.441, though violations fell to 16.0 vs 49.5 per run), so held-out was not run. The pre-registered rule held;
round 3 remains the submission.

Round 3 was accepted by a stop rule pre-registered before its rollouts, on validation train jobs (J-0001..J-0080),
then run once on held-out. All held-out runs, including rejected ones, are in `contractor_office/README.md`. The pipeline first reported no passing candidate; that was a crash in the stop-rule script (a results file it needed failed to copy), not the rule. Rerun on the same files, round 3's final checkpoint passed every criterion; held-out was then started by hand. Both outputs are in `competition/ourwork/results/round3/`.

## How to reproduce

```bash
# eval (finetune.eval_command / run.command): needs vLLM, e.g. in Halo's vLLM image; --engine hf runs in the Halo training image
python contractor_office/halo_training/eval_heldout.py --model PhillyCheese111221/contractor-office-qwen3-4b-halo --seeds 0 1 2
python contractor_office/halo_training/eval_heldout.py --model Qwen/Qwen3-4B-Instruct-2507 --seeds 0 1 2   # baseline
# data (finetune.dataset_code), then training (finetune.command)
python contractor_office/halo_training/make_offline_grpo_dataset.py --model Qwen/Qwen3-4B-Instruct-2507 --seed 1234 \
    --out contractor_office/data/halo/offline-grpo.jsonl
python scripts/training/grpo/offline.py contractor_office/configs/offline-grpo-qwen3-4b-instruct-contractor.yaml \
    --output_dir=<dir>
python scripts/after_training/merge_peft_adapters.py --adapter_dir <dir>/checkpoint-79 --output_dir <merged>
python contractor_office/halo_training/restore_base_files.py <merged> --base Qwen/Qwen3-4B-Instruct-2507  # for vLLM
# rounds 2 and 3, interpolation: the full chain is finetune.command in submission.yaml
```

One GPU. The eval took 52 minutes for 3 seeds on our GPU, an aarch64 Blackwell workstation card that is not one of
the listed types. Training: 2.5 to 7 h of data generation and 2 to 3 h of training per round, three rounds.

## What it builds on

Halo (offline GRPO trainer, environment interface, LoRA merge). `Qwen/Qwen3-4B-Instruct-2507` (Apache-2.0) as the
base model; the model's own earlier rounds generated the rest of the training data. vLLM for sampling. Nothing else
reused (`builds_on` is empty).

## Limits

- Permit tasks score lower than the base model. Against a25, round 3 has more than twice the held-out violations
  (101.3 vs 45.0 per run), mostly repeated owner requests after a refusal; on validation they were equal.
- Exact customer choices are almost never recorded (1 of 1,034 round-3 selections playouts).
- Every train job, validation included, was seen in earlier rounds; round 2 was run after round 1's held-out result.
- Held-out jobs come from the same generator as the train jobs (disjoint ids, no identical job record); 24 of 80
  held-out opening prompts equal a train prompt once ids are masked (fixed task instruction).
- Branch points with prompts over 16,384 tokens were not trained. The Halo environment class was not run with
  online environment GRPO (one GPU).

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules accepted by: @ChristFollower873461 (on registration). Terms reviewed against this submission on 2026-12-11; no
  conflict found.
