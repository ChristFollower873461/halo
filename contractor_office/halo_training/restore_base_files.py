# Copyright 2026 The contractor-office authors
# SPDX-License-Identifier: Apache-2.0
"""Put the base release's config and tokenizer files into a merged LoRA checkpoint.

    python contractor_office/halo_training/restore_base_files.py <merged_dir> --base Qwen/Qwen3-4B-Instruct-2507

LoRA training changes neither the architecture nor the tokenizer, but the Transformers 5 that Halo saves with
writes both in its own layout, which the Transformers 4 in vLLM images misreads: `extra_special_tokens` as a list
(the tokenizer fails to load) and the RoPE base only under `rope_parameters` (Transformers 4 then falls back to the
default `rope_theta` of 10,000 instead of the release's 5,000,000, and the model writes noise on long prompts).
This checks that the saved config describes the same model as the base one, then copies the base release's
config, generation config and tokenizer files over the saved ones and drops the separate `chat_template.jinja`
once it matches the base template. It refuses on any difference that matters.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from huggingface_hub import snapshot_download

FILES = [
    "config.json",
    "generation_config.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "vocab.json",
    "merges.txt",
]
# Config keys whose layout differs between the Transformers versions, not their meaning.
LAYOUT_KEYS = {
    "dtype",
    "torch_dtype",
    "transformers_version",
    "layer_types",
    "rope_parameters",
    "rope_theta",
    "rope_scaling",
}


def same_model(base: dict, saved: dict) -> list[str]:
    """Differences between the two configs that would change the model (empty when they describe the same one)."""
    diffs = [k for k in set(base) | set(saved) if k not in LAYOUT_KEYS and base.get(k) != saved.get(k)]
    rope = (saved.get("rope_parameters") or {}).get("rope_theta", saved.get("rope_theta"))
    if rope != base.get("rope_theta"):
        diffs.append(f"rope_theta {rope} != {base.get('rope_theta')}")
    if set(saved.get("layer_types") or ["full_attention"]) != {"full_attention"}:
        diffs.append("layer_types")
    return diffs


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("merged_dir")
    p.add_argument("--base", required=True)
    p.add_argument("--revision", default=None)
    args = p.parse_args()
    merged = Path(args.merged_dir)
    base = Path(snapshot_download(args.base, revision=args.revision, allow_patterns=FILES))
    diffs = same_model(
        json.loads((base / "config.json").read_text()), json.loads((merged / "config.json").read_text())
    )
    if diffs:
        raise SystemExit(f"{merged} does not describe the same model as {args.base}: {diffs}")
    base_template = json.loads((base / "tokenizer_config.json").read_text()).get("chat_template")
    saved = merged / "chat_template.jinja"
    if saved.exists():
        if saved.read_text() != base_template:
            raise SystemExit(f"{saved} differs from the base template; not touching the checkpoint")
        saved.unlink()
    for name in FILES:
        if (base / name).exists():
            shutil.copyfile(base / name, merged / name)
    print(f"restored {args.base} config and tokenizer files into {merged}")


if __name__ == "__main__":
    main()
