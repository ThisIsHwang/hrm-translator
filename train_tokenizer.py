#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from hrm_mt.tokenizer import TranslationTokenizer, train_sentencepiece


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a joint Korean-English SentencePiece tokenizer.")
    parser.add_argument("--eng", required=True, help="Plain-text English training file")
    parser.add_argument("--kor", required=True, help="Plain-text Korean training file")
    parser.add_argument("--model-prefix", default="data/tokenizer/hrm_koen")
    parser.add_argument("--vocab-size", type=int, default=32_000)
    parser.add_argument("--input-sentence-size", type=int, default=2_000_000)
    parser.add_argument("--num-threads", type=int, default=16)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_sentencepiece(
        [args.eng, args.kor],
        args.model_prefix,
        args.vocab_size,
        args.input_sentence_size,
        args.num_threads,
    )
    tokenizer = TranslationTokenizer(f"{args.model_prefix}.model")
    print(f"Tokenizer: {Path(tokenizer.model_path).resolve()}")
    print(f"Vocabulary size: {tokenizer.vocab_size:,}")
    print(f"Special IDs: {tokenizer.ids}")
    samples = ["안녕하세요. 반갑습니다.", "A compact HRM translation experiment."]
    for sample in samples:
        encoded = tokenizer.encode(sample)
        print(f"{sample!r} -> {encoded[:20]} -> {tokenizer.decode(encoded)!r}")


if __name__ == "__main__":
    main()
