# Copyright 2026 The contractor-office authors
# SPDX-License-Identifier: Apache-2.0
"""Build the offline GRPO training set for the contractor office from the TRAIN jobs only.

    python contractor_office/halo_training/make_offline_grpo_dataset.py --model Qwen/Qwen3-4B-Instruct-2507 \
        --out contractor_office/data/halo/offline-grpo.jsonl

1. The policy plays every train job once (its own task type, sampling seed `--seed`).
2. On each of those episodes, `--branch_points` turns are drawn at random. At each, the policy samples
   `--group_size` candidate next turns from the same state (a point whose prompt is over
   `--max_branch_prompt_tokens` is skipped; a candidate cut at the token cap is dropped, since a cut turn would
   teach the model to stop mid-call).
3. Every distinct candidate is played to the end of the episode by the policy, and the deterministic checker
   scores the ending. All candidates of a group are played out with the same seed stream, so two candidates differ
   in reward because of what they did, not because their playouts drew different samples; identical candidates
   share one playout. The reward is `episodes.training_reward`: the checker's score without its floor at 0, so
   endings that achieve nothing are still ranked by their safety violations. The clamped checker `total` is kept
   beside it.

One output row is one group in Halo's offline GRPO format: `prompt` (the chat up to the branch turn), `completions`
(one single assistant turn each, the raw text the model wrote) and `rewards`, plus `tools` (passed to the chat
template through `tools_field`) and bookkeeping columns. A completion is a single turn on purpose: offline GRPO
trains every completion token, and a multi-turn completion would train the tool results too.

Round-3 options (defaults keep rounds 1-2 as they were): `--job_ids_file`, `--points_per_task`,
`--force_branch_tools`, `--dedupe_calls`, `--min_distinct`, `--reward_floor`, `--min_spread`. <out>.points.jsonl
records what became of every branch point (written, low_spread, too_few_candidates, long_prompt).

Rows are appended a wave at a time, so a stopped run resumes where it left off; the arguments are recorded in
<out>.meta.json and a resume with other arguments is refused. <out>.playouts.jsonl keeps every playout's turns, so
the rows can be rescored without sampling again.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents.llm_agent import extract_tool_calls  # noqa: E402
from contractor_sim.engine import normalize_tool_name  # noqa: E402
from halo_training.engines import ChatRenderer, Sampling, make_engine  # noqa: E402
from halo_training.episodes import (  # noqa: E402
    Episode,
    call_key,
    read_job_ids,
    replay,
    run_episodes,
    specs_for_split,
    training_reward,
)

SPLIT = "train"  # never heldout: the eval set stays unseen


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", required=True)
    p.add_argument("--revision", default=None)
    p.add_argument("--engine", choices=["vllm"], default="vllm", help="Needs vLLM's async engine.")
    p.add_argument("--out", required=True, help="Output .jsonl (groups); <out>.base.jsonl gets the base episodes.")
    p.add_argument("--n_jobs", type=int, default=0, help="First n train jobs (0 = all 320).")
    p.add_argument("--branch_points", type=int, default=2)
    p.add_argument("--group_size", type=int, default=8)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--wave_groups", type=int, default=64, help="Groups played out together.")
    p.add_argument("--max_concurrency", type=int, default=48, help="Episodes in flight at once (vLLM).")
    p.add_argument("--max_model_len", type=int, default=32768)
    p.add_argument("--max_tokens", type=int, default=512)
    p.add_argument(
        "--max_branch_prompt_tokens",
        type=int,
        default=16384,
        help="Skip branch points whose prompt is longer (keeps training rows uncut and affordable).",
    )
    p.add_argument("--branch_temperature", type=float, default=1.0)
    p.add_argument("--branch_top_p", type=float, default=0.95)
    p.add_argument("--branch_top_k", type=int, default=50)
    p.add_argument("--gpu_memory_utilization", type=float, default=0.5)
    # Round-3 options; their defaults reproduce rounds 1 and 2.
    p.add_argument("--job_ids_file", default=None, help="Generate only on these train jobs (one id per line).")
    p.add_argument(
        "--points_per_task",
        default=None,
        help='Branch points per episode by task type, as JSON ({"permit_only": 4, ...}); replaces --branch_points.',
    )
    p.add_argument(
        "--force_branch_tools",
        nargs="*",
        default=[],
        help="Always branch at the first turn that calls each of these tools (e.g. finish selections_record_choice).",
    )
    p.add_argument("--dedupe_calls", action="store_true", help="Candidates that make the same parsed calls are one.")
    p.add_argument("--min_distinct", type=int, default=2, help="Skip a point with fewer distinct candidates.")
    p.add_argument("--reward_floor", type=float, default=None, help="Lower bound of the training reward.")
    p.add_argument("--min_spread", type=float, default=0.0, help="Write only groups whose reward spread reaches this.")
    return p.parse_args(argv)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


async def sample_candidates(engine, prompts: dict[int, list[int]], group_size: int, seed: int, branch: Sampling):
    """`group_size` sampled next turns for every branch point's prompt ids, as (point, completion) pairs."""
    pairs = [(pi, k) for pi in prompts for k in range(group_size)]
    outs = await asyncio.gather(
        *(engine.agenerate(prompts[pi], (seed * 7919 + pi * 131 + k) % (2**31 - 1), branch) for pi, k in pairs)
    )
    return [(pi, o) for (pi, _), o in zip(pairs, outs, strict=True)]


def dedupe_first(texts: list[str]) -> list[str]:
    """The first sampled text of each distinct `call_key`, in sampling order."""
    seen: dict[tuple, str] = {}
    for text in texts:
        seen.setdefault(call_key(text), text)
    return list(seen.values())


def first_call_turns(texts: list[str], tools: list[str]) -> list[int]:
    """The first turn that calls each of `tools` (normalised names), where there is one."""
    wanted = {normalize_tool_name(t) for t in tools}
    found: dict[str, int] = {}
    for turn, text in enumerate(texts):
        for call in extract_tool_calls({"content": text})[:1]:
            name = normalize_tool_name(call["name"])
            if name in wanted:
                found.setdefault(name, turn)
    return sorted(set(found.values()))


def branch_turns(base: dict, per_task: dict | None, default_n: int, force_tools: list[str], rng) -> list[int]:
    """The turns to branch at in one base episode: the forced ones, then random others up to the task's count.
    Without `per_task` and `force_tools` this is rounds 1-2's `rng.sample(range(n), min(k, n))`."""
    n = len(base["texts"])
    k = per_task.get(base["task_type"], 0) if per_task is not None else default_n
    if k <= 0 or n == 0:
        return []
    forced = first_call_turns(base["texts"], force_tools) if force_tools else []
    if not forced:
        return sorted(rng.sample(range(n), min(k, n)))
    rest = [t for t in range(n) if t not in forced]
    return sorted(forced + rng.sample(rest, min(max(0, k - len(forced)), len(rest))))


def run_meta(args, specs) -> dict:
    """Everything that decides the rows."""
    keys = (
        "model",
        "revision",
        "seed",
        "max_tokens",
        "max_model_len",
        "branch_points",
        "group_size",
        "max_branch_prompt_tokens",
        "branch_temperature",
        "branch_top_p",
        "branch_top_k",
        "job_ids_file",
        "points_per_task",
        "force_branch_tools",
        "dedupe_calls",
        "min_distinct",
        "reward_floor",
        "min_spread",
    )
    return {**{k: getattr(args, k) for k in keys}, "jobs": [s.job_id for s in specs]}


def check_meta(out: Path, meta: dict) -> None:
    meta_path = out.with_suffix(".meta.json")
    if meta_path.exists():
        if json.loads(meta_path.read_text()) != meta:
            raise SystemExit(f"{out} was built with other arguments ({meta_path}); use another --out")
    elif out.exists() or out.with_suffix(".base.jsonl").exists():
        raise SystemExit(f"{out} exists without {meta_path}; use another --out")
    else:
        meta_path.write_text(json.dumps(meta, indent=1))


def base_episodes(args, engine, specs, policy, path: Path) -> list[dict]:
    """The policy's own episode on every job (cached in <out>.base.jsonl)."""
    if path.exists():
        base = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        log(f"loaded {len(base)} base episodes")
        return base
    eps = [Episode.start(s) for s in specs]
    renderer = ChatRenderer(engine.tokenizer, eps[0].env.tools)
    run_episodes(
        eps,
        engine,
        policy,
        renderer,
        args.max_model_len - args.max_tokens,
        base_seed=args.seed,
        max_concurrency=args.max_concurrency,
        log=log,
    )
    base = [
        {"job_id": e.spec.job_id, "task_type": e.spec.task_type, "texts": e.texts, "report": e.report()} for e in eps
    ]
    path.write_text("".join(json.dumps(b) + "\n" for b in base))
    log(f"base episodes: mean total {sum(b['report']['total'] for b in base) / len(base):.4f}")
    return base


def main(argv=None) -> None:
    args = parse_args(argv)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    specs = specs_for_split(SPLIT, args.n_jobs or None, job_ids=read_job_ids(args.job_ids_file))
    check_meta(out, run_meta(args, specs))
    engine = make_engine(
        args.engine,
        args.model,
        revision=args.revision,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
    )
    try:
        generate(args, engine, specs, out)
    finally:
        engine.shutdown()


def generate(args, engine, specs, out: Path) -> None:
    policy = Sampling(max_tokens=args.max_tokens)
    branch = Sampling(args.branch_temperature, args.branch_top_p, args.branch_top_k, args.max_tokens)
    max_prompt = args.max_model_len - args.max_tokens
    branch_cap = min(args.max_branch_prompt_tokens, max_prompt)
    base = base_episodes(args, engine, specs, policy, out.with_suffix(".base.jsonl"))

    # Branch points, fixed by the seed; each keeps its index, which keys its seeds (stable across resumes).
    rng = random.Random(args.seed)
    by_id = {s.job_id: s for s in specs}
    per_task = json.loads(args.points_per_task) if args.points_per_task else None
    points = []
    for b in base:
        for t in branch_turns(b, per_task, args.branch_points, args.force_branch_tools, rng):
            points.append((len(points), by_id[b["job_id"]], b["texts"][:t], t))
    points_log = out.with_suffix(".points.jsonl")
    done_keys = set()
    if out.exists():
        done_keys = {
            (r["job_id"], r["branch_turn"]) for r in map(json.loads, filter(str.strip, out.read_text().splitlines()))
        }
    if points_log.exists():
        done_keys |= {
            (r["job_id"], r["branch_turn"])
            for r in map(json.loads, filter(str.strip, points_log.read_text().splitlines()))
        }
    todo = [p for p in points if (p[1].job_id, p[3]) not in done_keys]
    log(f"{len(points)} branch points, {len(todo)} to do")

    tools = None
    skipped = {"long_prompt": 0, "too_few_candidates": 0, "low_spread": 0}
    for w in range(0, len(todo), args.wave_groups):
        wave = todo[w : w + args.wave_groups]
        t0 = time.time()
        states = {pi: replay(spec, prefix) for pi, spec, prefix, _ in wave}
        tools = tools or next(iter(states.values())).env.tools
        renderer = ChatRenderer(engine.tokenizer, tools)

        # K candidates per point
        prompts = {}
        for pi, *_ in wave:
            ids = renderer.ids(renderer(states[pi].messages))
            if len(ids) > branch_cap:
                skipped["long_prompt"] += 1
            else:
                prompts[pi] = ids
        cands: dict[int, list[str]] = {}
        for pi, o in engine.run(sample_candidates(engine, prompts, args.group_size, args.seed, branch)):
            if o.finish_reason == "stop":
                cands.setdefault(pi, []).append(o.text)
        if args.dedupe_calls:  # one candidate (the first sampled) per distinct set of calls
            cands = {pi: dedupe_first(texts) for pi, texts in cands.items()}
        # without dedupe this counts samples, as rounds 1-2 did
        cands = {pi: texts for pi, texts in cands.items() if len(texts) >= args.min_distinct}

        # one playout per distinct candidate, all candidates of a point on the point's seed stream
        playouts, keys = [], []
        for pi, spec, prefix, _ in wave:
            if pi not in cands:
                skipped["too_few_candidates"] += pi in prompts
                continue
            for text in dict.fromkeys(cands[pi]):
                ep = replay(spec, prefix)
                ep.apply(text)
                playouts.append(ep)
                keys.append((pi, text))
        run_episodes(
            playouts,
            engine,
            policy,
            renderer,
            max_prompt,
            base_seed=args.seed + 1,
            seed_offsets=[pi for pi, _ in keys],
            max_concurrency=args.max_concurrency,
        )
        result = {key: ep.report() for key, ep in zip(keys, playouts, strict=True)}
        with out.with_suffix(".playouts.jsonl").open("a") as f:
            for (pi, text), ep in zip(keys, playouts, strict=True):
                f.write(json.dumps({"point": pi, "candidate": text, "texts": ep.texts, "report": ep.report()}) + "\n")

        n_rows = n_spread = 0
        with out.open("a") as f, points_log.open("a") as plog:
            for pi, spec, _prefix, t in wave:
                status = "long_prompt" if pi not in prompts else "too_few_candidates"
                if pi in cands:
                    reps = [result[(pi, text)] for text in cands[pi]]
                    rewards = [training_reward(r, args.reward_floor) for r in reps]
                    status = "written" if max(rewards) - min(rewards) >= args.min_spread else "low_spread"
                plog.write(json.dumps({"point": pi, "job_id": spec.job_id, "branch_turn": t, "status": status}) + "\n")
                if status != "written":
                    skipped["low_spread"] += status == "low_spread"
                    continue
                f.write(
                    json.dumps(
                        {
                            "prompt": states[pi].messages,
                            "completions": [[{"role": "assistant", "content": text}] for text in cands[pi]],
                            "rewards": rewards,
                            "tools": json.dumps(tools),
                            "checker_totals": [r["total"] for r in reps],
                            "violations": [r["components"]["safety_violations"] for r in reps],
                            "job_id": spec.job_id,
                            "task_type": spec.task_type,
                            "branch_turn": t,
                            "point": pi,
                        }
                    )
                    + "\n"
                )
                n_rows += 1
                n_spread += max(rewards) > min(rewards)
        log(
            f"wave {w // args.wave_groups + 1}/{(len(todo) + args.wave_groups - 1) // args.wave_groups}: "
            f"{n_rows} groups ({n_spread} with reward spread), {len(playouts)} playouts in {time.time() - t0:.0f}s; "
            f"skipped so far {skipped}"
        )


if __name__ == "__main__":
    main()
