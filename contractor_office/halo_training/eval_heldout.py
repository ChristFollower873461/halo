# Copyright 2026 The contractor-office authors
# SPDX-License-Identifier: Apache-2.0
"""Score a model on the contractor-office held-out jobs with the deterministic checker.

    python contractor_office/halo_training/eval_heldout.py --model Qwen/Qwen3-4B-Instruct-2507 --seeds 0 1 2

Every held-out job (80, `data/jobs/heldout.jsonl`) runs once per seed with its own task type. The seed fixes the
sampling; the episodes themselves are the same for every seed. The score of an episode is the checker's `total`
(0 to 1, SCORING.md); a safety violation costs 0.25 of it and is also counted. Prints one JSON summary and writes
per-episode reports under --out (outside the repository by default). A LoRA run is merged first
(scripts/after_training/merge_peft_adapters.py). The model's chat template must have no thinking switch
(check_token_parity.py).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from halo_training.engines import ChatRenderer, Sampling, make_engine  # noqa: E402
from halo_training.episodes import Episode, read_job_ids, run_episodes, specs_for_split, summarize  # noqa: E402


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", required=True, help="Hub id or local path of the policy.")
    p.add_argument("--revision", default=None)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--engine", choices=["vllm", "hf"], default="vllm")
    p.add_argument("--n", type=int, default=0, help="First n jobs only (0 = all).")
    p.add_argument("--job_ids_file", default=None, help="Only these jobs of the split (one id per line).")
    p.add_argument(
        "--split",
        choices=["heldout", "train"],
        default="heldout",
        help="heldout for the result; train only for choosing between candidates without the held-out set.",
    )
    p.add_argument("--max_model_len", type=int, default=32768)
    p.add_argument("--max_tokens", type=int, default=512, help="Cap per assistant turn.")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top_p", type=float, default=0.8)
    p.add_argument("--top_k", type=int, default=20)
    p.add_argument("--gpu_memory_utilization", type=float, default=0.5)
    p.add_argument("--max_concurrency", type=int, default=32, help="Episodes in flight at once (vLLM).")
    p.add_argument("--out", default="/tmp/contractor-office-eval")
    return p.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    if (Path(args.model) / "adapter_config.json").exists():
        raise SystemExit(
            f"{args.model} is a LoRA adapter: merge it with scripts/after_training/merge_peft_adapters.py"
        )
    kwargs = (
        {"max_model_len": args.max_model_len, "gpu_memory_utilization": args.gpu_memory_utilization}
        if args.engine == "vllm"
        else {}
    )
    engine = make_engine(args.engine, args.model, revision=args.revision, **kwargs)
    sampling = Sampling(args.temperature, args.top_p, args.top_k, args.max_tokens)
    specs = specs_for_split(args.split, args.n or None, job_ids=read_job_ids(args.job_ids_file))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    per_seed = {}
    for seed in args.seeds:
        t0 = time.time()
        episodes = [Episode.start(s) for s in specs]
        renderer = ChatRenderer(engine.tokenizer, episodes[0].env.tools)
        run_episodes(
            episodes,
            engine,
            sampling,
            renderer,
            args.max_model_len - args.max_tokens,
            base_seed=seed,
            max_concurrency=args.max_concurrency,
            log=lambda m, seed=seed: print(f"[seed {seed}] {m}", file=sys.stderr, flush=True),
        )
        reports = [ep.report() for ep in episodes]
        summary = summarize(reports)
        summary["wall_s"] = round(time.time() - t0, 1)
        per_seed[seed] = summary
        (out_dir / f"episodes-seed{seed}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in reports))
        print(
            f"[seed {seed}] mean_total={summary['mean_total']:.4f} violations={summary['violations']} "
            f"wall={summary['wall_s']}s",
            file=sys.stderr,
            flush=True,
        )
    if hasattr(engine, "shutdown"):
        engine.shutdown()
    means = [s["mean_total"] for s in per_seed.values()]
    viol = [s["violations"] for s in per_seed.values()]
    result = {
        "model": args.model,
        "revision": args.revision,
        "engine": args.engine,
        "split": args.split,
        "job_ids_file": args.job_ids_file,
        "n_jobs": len(specs),
        "seeds": args.seeds,
        "sampling": {
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "max_tokens": args.max_tokens,
        },
        "mean_total": statistics.mean(means),
        "std_total": statistics.stdev(means) if len(means) > 1 else 0.0,
        "min_total": min(means),
        "max_total": max(means),
        "violations_per_seed": viol,
        "mean_violations": statistics.mean(viol),
        "per_seed": per_seed,
    }
    (out_dir / "summary.json").write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k != "per_seed"}))
    return result


if __name__ == "__main__":
    main()
