#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

from hrm_mt.checkpoint import load_model_checkpoint
from hrm_mt.generation import greedy_translate_batch
from hrm_mt.tokenizer import TranslationTokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Translate with a trained HRM KO<->EN model.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--direction", choices=["ko2en", "en2ko"], required=True)
    parser.add_argument("--text", action="append", help="Repeat for multiple inputs; otherwise read stdin")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=192)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required by this inference script")
    device = torch.device("cuda")
    tokenizer = TranslationTokenizer(args.tokenizer)
    model, state = load_model_checkpoint(args.checkpoint, device)
    if model.cfg.vocab_size != tokenizer.vocab_size:
        raise ValueError(
            f"Tokenizer vocab={tokenizer.vocab_size}, model vocab={model.cfg.vocab_size}"
        )

    texts = args.text
    if not texts:
        texts = [line.rstrip("\n") for line in sys.stdin if line.strip()]
    if not texts:
        raise ValueError("Provide --text or pipe one sentence per line to stdin")

    outputs: list[str] = []
    for start in range(0, len(texts), args.batch_size):
        outputs.extend(
            greedy_translate_batch(
                model,
                tokenizer,
                texts[start : start + args.batch_size],
                args.direction,
                device,
                max_new_tokens=args.max_new_tokens,
            )
        )
    for output in outputs:
        print(output)


if __name__ == "__main__":
    main()
