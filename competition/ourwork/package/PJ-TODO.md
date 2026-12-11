# What PJ has to decide or fill before the final push

Cutoff: Dec 13, 11:59 PM PT. Nothing is pushed or uploaded yet.

1. **Commit identity.** Our commits use the placeholder `contractor-office authors <contractor-office@example.com>`.
   Pick the public name and email (for example a GitHub noreply address). Everyone who committed since base_commit
   counts toward the 4-person team cap.
2. **competition/SUBMISSION.md**: Team lead (@handle), the public fork's branch, and the Acknowledgment line
   (@handle, date) after reading the Terms. Copy the team lead into the writeup.
3. **competition/submission.yaml**:
   - `builds_on`: anything else reused (our answer: nothing beyond Halo and the base model).
   - `trajectories`: whether to attach agent session logs (scan and redact first).
   - After the uploads: `finetune.checkpoint`, `finetune.dataset`, `run.command` (`<checkpoint repo>`),
     `writeup`, `finetune.post`.
   - `final_review: true` in the final commit only.
4. **Hugging Face** (public, cards in this folder):
   - Model: the merged round-3 model, on the workstation at `~/halo-comp/out/r3-final`, 7.6 GB.
   - Dataset: round1, round2 and round3 groups plus sidecars, from `~/halo-comp/out/data-v1`, `data-v2` and
     `data-v3`.
5. **Writeup** (HF Space or Lovable, public without sign-in): `WRITEUP.md`.
6. **X post**: `X_POST.md`. The handle and hashtag are unverified.
7. **Push** to the public fork, after a privacy gate on the final tree.
8. **Open call:** round 3 replaced a25 by the pre-registered rule (held-out score). Its held-out violations are 101.3
   per run against a25's 45.0. Submitting a25 instead would mean overriding the rule on held-out results, which
   the README would have to disclose.
