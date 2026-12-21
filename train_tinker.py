#!/usr/bin/env python3
"""Minimal Tinker SFT run — the NetConfig recipe, shrunk to one file.

Trains a LoRA adapter (rank 32) on Inkling 2 Mini using ONLY Tinker's
free PEFT model ID. There is no paid fallback: if the free ID is
rejected, the run stops and your balance is untouched.

Data: chat-format JSONL, one {"messages": [...]} conversation per
line. Loss is computed on assistant messages only.

Usage:
    export TINKER_API_KEY=...
    python train_tinker.py --data sample_data.jsonl

This is the cookbook version of the loop. If you want to write the
loop yourself, the primitives are just:
    training.forward_backward(batch, "cross_entropy")
    training.optim_step(types.AdamParams(learning_rate=...))
    training.save_state("final")
See the Tinker SDK cheatsheet:
https://tinker-docs.thinkingmachines.ai/tinker/sdk-cheatsheet/index.md
"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path

FREE_MODEL_ID = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
BASE_MODEL_NAME = "thinkingmachines/Inkling-2-Mini"

BATCH_SIZE = 32
NUM_EPOCHS = 1
LORA_RANK = 32
LEARNING_RATE = 5.4e-4  # cookbook get_lr() for Inkling 2 Mini in our runs
MAX_LENGTH = 4096


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="sample_data.jsonl")
    ap.add_argument("--log-path", default="tinker-demo-logs")
    args = ap.parse_args()

    if not os.environ.get("TINKER_API_KEY"):
        print("Set TINKER_API_KEY first.", file=sys.stderr)
        return 2
    if not Path(args.data).exists():
        print(f"{args.data} missing.", file=sys.stderr)
        return 2

    from tinker_cookbook import model_info
    from tinker_cookbook.renderers import TrainOnWhat
    from tinker_cookbook.supervised import train
    from tinker_cookbook.supervised.data import FromConversationFileBuilder
    from tinker_cookbook.supervised.types import ChatDatasetBuilderCommonConfig

    renderer_name = model_info.get_recommended_renderer_name(BASE_MODEL_NAME)

    common = ChatDatasetBuilderCommonConfig(
        model_name_for_tokenizer=BASE_MODEL_NAME,
        renderer_name=renderer_name,  # "tml_v0" for Inkling 2 Mini
        max_length=MAX_LENGTH,
        batch_size=BATCH_SIZE,
        train_on_what=TrainOnWhat.ALL_ASSISTANT_MESSAGES,
    )
    dataset = FromConversationFileBuilder(
        file_path=args.data,
        common_config=common,
        test_size=0,
    )

    config = train.Config(
        log_path=args.log_path,
        model_name=FREE_MODEL_ID,  # free tier only — $0
        dataset_builder=dataset,
        learning_rate=LEARNING_RATE,
        lr_schedule="linear",
        num_epochs=NUM_EPOCHS,
        lora_rank=LORA_RANK,
        save_every=250,
        eval_every=0,
    )
    print(f"model: {config.model_name}  epochs: {NUM_EPOCHS}  "
          f"batch: {BATCH_SIZE}  lora_rank: {LORA_RANK}")
    asyncio.run(train.main(config))
    print("done. Checkpoints + metrics under:", args.log_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
