#!/usr/bin/env python3
"""Sample a checkpoint hosted on Tinker — no local GPU, no big download.

This is how the netconfig-demo harness tests the published NetConfig
checkpoints: the Inkling 2 Mini base is ~53 GB in bf16, so local
serving wants 32 GB+ RAM. Sampling the hosted checkpoint on Tinker's
free tier costs $0 and needs nothing but an API key.

Usage:
    export TINKER_API_KEY=...
    python sample_model.py --model-path tinker://.../sampler_weights/final \
        --prompt "Is this instance valid for /native/interface/GigabitEthernet? ..."
"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True, help="tinker:// sampler path")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--max-tokens", type=int, default=512)
    args = ap.parse_args()

    if not os.environ.get("TINKER_API_KEY"):
        print("Set TINKER_API_KEY first.", file=sys.stderr)
        return 2

    import tinker
    from tinker import types
    from tinker_cookbook import renderers

    service = tinker.ServiceClient()
    sampling = service.create_sampling_client(model_path=args.model_path).result()
    tokenizer = sampling.get_tokenizer()
    renderer = renderers.get_renderer("tml_v0", tokenizer)

    prompt = renderer.build_generation_prompt(
        [{"role": "user", "content": args.prompt}]
    )
    result = await sampling.sample_async(
        prompt=prompt,
        num_samples=1,
        sampling_params=types.SamplingParams(
            max_tokens=args.max_tokens,
            temperature=0.0,  # greedy — the pinned protocol in our benchmarks
            stop=renderer.get_stop_sequences(),
        ),
    )
    tokens = result.sequences[0].tokens
    parsed, _ = renderer.parse_response(tokens)
    print(parsed["content"])
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
