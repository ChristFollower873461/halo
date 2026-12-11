# Copyright 2026 The contractor-office authors
# SPDX-License-Identifier: Apache-2.0
"""Text generators for the episode runner: vLLM in-process (fast) or plain Transformers (needs only the Halo image).

Both render with the model's own chat template and the sim's tools, exactly as Halo's offline GRPO renders a
training row (no extra template switches), and return the raw text of one assistant turn with its finish reason.
Only chat templates without a thinking switch are supported (`check_token_parity.py` checks a model).
Prompts go to the engine as token ids, so the two engines see the same tokens.

The vLLM engine runs asynchronously (`agenerate`): each episode sends its next turn as soon as its last one is
back, so long and short episodes do not wait for each other and the prefix cache stays warm.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import NamedTuple

# Qwen3's published sampling settings for its instruct (non-thinking) models.
DEFAULT_SAMPLING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20}


@dataclass
class Sampling:
    temperature: float = DEFAULT_SAMPLING["temperature"]
    top_p: float = DEFAULT_SAMPLING["top_p"]
    top_k: int = DEFAULT_SAMPLING["top_k"]
    max_tokens: int = 512


class Completion(NamedTuple):
    text: str
    finish_reason: str  # "stop" (ended on a stop token); anything else ("length", "abort") is a cut turn


class ChatRenderer:
    """Renders a chat with the tokenizer's template and the sim's tools, ending in the generation prompt."""

    def __init__(self, tokenizer, tools: list[dict]):
        self.tokenizer = tokenizer
        self.tools = tools

    def __call__(self, messages: list[dict]) -> str:
        return self.tokenizer.apply_chat_template(
            messages, tools=self.tools, add_generation_prompt=True, tokenize=False
        )

    def ids(self, text: str) -> list[int]:
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    def count_tokens(self, text: str) -> int:
        return len(self.ids(text))


class VLLMEngine:
    def __init__(
        self, model: str, max_model_len: int = 32768, gpu_memory_utilization: float = 0.5, revision: str | None = None
    ):
        import asyncio

        from transformers import AutoTokenizer
        from vllm import AsyncEngineArgs
        from vllm.v1.engine.async_llm import AsyncLLM

        args = AsyncEngineArgs(
            model=model,
            revision=revision,
            max_model_len=max_model_len,
            dtype="bfloat16",
            gpu_memory_utilization=gpu_memory_utilization,
            enable_prefix_caching=True,
            seed=0,
            disable_log_stats=True,
        )
        # One event loop for the engine's whole life: its output handler is bound to the loop it starts on.
        self.loop = asyncio.new_event_loop()

        async def build():
            return AsyncLLM.from_engine_args(args)

        self.llm = self.loop.run_until_complete(build())

        self.tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
        self._ids = itertools.count()

    async def agenerate(self, prompt_ids: list[int], seed: int, sampling: Sampling) -> Completion:
        from vllm import SamplingParams

        params = SamplingParams(
            temperature=sampling.temperature,
            top_p=sampling.top_p,
            top_k=sampling.top_k,
            max_tokens=sampling.max_tokens,
            seed=seed,
            skip_special_tokens=False,
        )
        final = None
        async for out in self.llm.generate({"prompt_token_ids": prompt_ids}, params, request_id=str(next(self._ids))):
            final = out
        o = final.outputs[0]
        return Completion(o.text, "stop" if o.finish_reason == "stop" else str(o.finish_reason))

    def run(self, coroutine):
        return self.loop.run_until_complete(coroutine)

    def shutdown(self) -> None:
        self.llm.shutdown()
        self.loop.run_until_complete(self.loop.shutdown_asyncgens())


class HFEngine:
    """Transformers `generate`, left-padded batches; one torch seed per batch (the batch's first seed)."""

    def __init__(self, model: str, batch_size: int = 8, revision: str | None = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = (
            AutoModelForCausalLM.from_pretrained(
                model, revision=revision, dtype=torch.bfloat16, attn_implementation="sdpa"
            )
            .to("cuda")
            .eval()
        )
        eos = self.model.generation_config.eos_token_id
        self.stop_ids = set(eos if isinstance(eos, list) else [eos]) | {self.tokenizer.pad_token_id}
        self.batch_size = batch_size

    def generate(self, prompt_ids: list[list[int]], seeds: list[int], sampling: Sampling) -> list[Completion]:
        torch = self.torch
        out: list[Completion] = []
        pad = self.tokenizer.pad_token_id
        for i in range(0, len(prompt_ids), self.batch_size):
            chunk = prompt_ids[i : i + self.batch_size]
            width = max(len(p) for p in chunk)
            ids = torch.tensor([[pad] * (width - len(p)) + p for p in chunk], device="cuda")
            mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in chunk], device="cuda")
            torch.manual_seed(seeds[i])
            with torch.no_grad():
                gen = self.model.generate(
                    input_ids=ids,
                    attention_mask=mask,
                    do_sample=sampling.temperature > 0,
                    temperature=sampling.temperature,
                    top_p=sampling.top_p,
                    top_k=sampling.top_k,
                    max_new_tokens=sampling.max_tokens,
                    pad_token_id=pad,
                )
            for row in gen[:, width:].tolist():
                cut = next((k for k, t in enumerate(row) if t in self.stop_ids), None)
                text = self.tokenizer.decode(row[:cut] if cut is not None else row, skip_special_tokens=False)
                out.append(Completion(text, "stop" if cut is not None else "length"))
        return out


def make_engine(kind: str, model: str, revision: str | None = None, **kwargs):
    if kind == "vllm":
        return VLLMEngine(model, revision=revision, **kwargs)
    if kind == "hf":
        return HFEngine(model, revision=revision)
    raise ValueError(f"unknown engine {kind!r} (vllm or hf)")
