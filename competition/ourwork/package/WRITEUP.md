# Teaching a 4B model to run a contractor office, with Halo

Team lead: @ChristFollower873461

## What and why

Small models can call tools, but running a business process is different: dozens of steps, rules that cost money
when broken, and customers who change their minds. We built a simulated residential contractor office (pools,
re-roofs, fences, screen enclosures in Florida) with a deterministic checker, and post-trained
`Qwen/Qwen3-4B-Instruct-2507` on it with Halo, using the checker as the reward.

## The environment

29 tools across leads, price lists, documents, a county permit portal, a shared inspection calendar and the
business owner. Six task types run from qualifying a lead to a full job, plus a three-job portfolio. The checker is
code, not a judge model: `total = clamp(0.8·S + 0.2·S·E − 0.25·V, 0, 1)`, with stage success S, efficiency E
against a scripted reference agent, and V safety violations of 8 kinds. These include an official action without
the owner's approval, an off-list price, out-of-order inspections and repeating a request the owner refused.
320 train jobs and 80 held-out jobs, generated from fixed seeds. It is registered in Halo as environment
`contractor_office`.

## Method

On one GPU, Halo's environment GRPO isn't available (its rollout server needs separate GPUs), so we used Halo's
offline GRPO. The policy plays the train jobs. At chosen turns it samples several next turns, and each is played to
the end by the policy and scored by the checker. Each group is one state with its candidate turns and their scores,
and each completion is a single assistant turn, so no tool output is trained. A token-parity check confirms Halo
trains exactly the tokens that were sampled.

- **Round 1** (from the base) cut most violations but taught the model to keep asking the owner after a refusal.
- **Round 2** (from round 1) fixed that and over-corrected into quitting early.
- **a25**: 0.75 × round 1 + 0.25 × round 2 (Halo's `merge_models.py`), weight chosen on train jobs.
- **Round 3** (from a25): task-weighted branch points (more on permits and selections), forced branches at the
  `finish` and first `record_choice` turns, candidates deduplicated by parsed tool call, reward floored at −0.5,
  KL 0.04 to a25, rank advantages. We pre-registered a stop rule on 80 validation train jobs before generating its
  data. The final checkpoint passed it and was then run once on held-out.

## Results

80 held-out jobs × 3 seeds:

| Model | Score | Violations / run |
|---|---|---|
| Qwen3-4B-Instruct-2507 | 0.2946 ± 0.0151 | 259.3 |
| Round 1 | 0.3350 ± 0.0170 | 448.3 |
| Round 2 (1 seed, stopped) | 0.1173 | 63 |
| a25 | 0.3541 ± 0.0206 | 45.0 |
| **Round 3 (submitted)** | **0.3873 ± 0.0199** | **101.3** |

Biggest gains are on the long tasks: full job 0.128 → 0.440 and inspections 0.025 → 0.226. Permits got worse
(0.306 → 0.190).

**The trade-off we chose.** Round 3 is our highest-scoring model and has 61 % fewer safety violations than the base
model, but more than twice a25's (101.3 vs 45.0 per run): a few episodes loop on repeated owner requests, up to 62
violations in one. On validation the two had equal violations, so this only showed on held-out. We submit round 3 as
the higher-scoring model and name a25 as the safer alternative; both are documented, with every held-out run. Our
round-3 stop rule passed on validation (its automated check first crashed on a missing file; the corrected rule
passed round 3).

## Reproduce

Code and configs: https://github.com/ChristFollower873461/halo, branch work, folder `contractor_office/`. Model: https://huggingface.co/PhillyCheese111221/contractor-office-qwen3-4b-halo.
Data: https://huggingface.co/datasets/PhillyCheese111221/contractor-office-offline-grpo.

```bash
python contractor_office/halo_training/eval_heldout.py --model PhillyCheese111221/contractor-office-qwen3-4b-halo --seeds 0 1 2
```

The full training chain is `finetune.command` in `competition/submission.yaml`.

## Third-party materials

Halo 1.3.1 (White Circle). `Qwen/Qwen3-4B-Instruct-2507` (Apache-2.0). vLLM 0.17.1 and NVIDIA's PyTorch and vLLM
26.03 containers. County permit rules come from public county and city permit pages (cited in `DATA.md`). Coding
agents helped write the code; no model other than the ones trained here produced data, labels or rewards.

## Platforms used

One local workstation GPU (aarch64, Blackwell) for everything: about 20 h of data generation, about 7 h of
training and about 9 h of evaluation. No partner platform was used.
