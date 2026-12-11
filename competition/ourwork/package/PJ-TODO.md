# What PJ still owes before the cutoff: Sun Dec 13, 11:59 PM PT (Mon Dec 14, 7:59 AM UTC)

Submission is decided: round 3 (`r3-final`), held-out 0.3873, violations 101.3 per run, disclosed with a25 as the
safer alternative. Round 4 did not pass; nothing else is training. Nothing is pushed or uploaded yet.

1. **Public git identity.** Our commits on `work` use the placeholder `contractor-office authors
   <contractor-office@example.com>`. Pick the public name and email (e.g. a GitHub noreply); everyone who committed
   since base_commit counts toward the 4-person team.
2. **competition/SUBMISSION.md**: fill Team lead (@handle), the public fork's branch, and the Acknowledgment line
   (@handle, date) after reading the Terms. Put the same team lead in the writeup.
3. **competition/submission.yaml**: confirm `builds_on` (our answer: nothing beyond Halo and the base model) and
   decide `trajectories` (agent session logs: attach after a secret scan, or leave empty).
4. **Hugging Face, public** (cards drafted here; both must say "White Circle Halo Competition"):
   - Model: merged round 3, on the workstation at `~/halo-comp/out/r3-final` (7.6 GB). `MODEL_CARD.md`.
   - Dataset: round 1-3 groups + sidecars from `~/halo-comp/out/data-v1`, `data-v2`, `data-v3`
     (round-3 training file: `data-v3/round3-train.jsonl`). `DATASET_CARD.md`.
   Then fill `finetune.checkpoint`, `finetune.dataset` and the `<checkpoint repo>` in `run.command`.
5. **Writeup** on an HF Space or Lovable, public without sign-in: `WRITEUP.md` (fill URLs, team lead). Put its
   address in `writeup`.
6. **X post**: `X_POST.md` (check the White Circle handle). Put its address in `finetune.post`.
7. **Final commit**: set `final_review: true`, run the privacy gate on the final tree, then push `work` to the
   public fork well before the cutoff (the App reads pushes about every 30 min). Push nothing after the cutoff.
