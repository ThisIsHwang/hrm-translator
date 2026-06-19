#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
import unicodedata
from pathlib import Path

import numpy as np
from tqdm import tqdm

from hrm_mt.data import META_DTYPE, paired_lines
from hrm_mt.tokenizer import TranslationTokenizer


SPACE_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    return SPACE_RE.sub(" ", text).strip()


def pair_hash(eng: str, kor: str) -> int:
    digest = hashlib.blake2b(
        f"{eng}\u241f{kor}".encode("utf-8"), digest_size=8
    ).digest()
    return int.from_bytes(digest, "little", signed=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tokenize WMT bitext into a memory-mapped HRM dataset.")
    parser.add_argument("--eng", required=True)
    parser.add_argument("--kor", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-seq-len", type=int, default=512)
    parser.add_argument("--directions", choices=["both", "ko2en", "en2ko"], default="both")
    parser.add_argument("--max-pairs", type=int, default=0, help="0 means all pairs")
    parser.add_argument("--shuffle-buffer", type=int, default=0, help="Reserved; examples remain source order")
    parser.add_argument("--deduplicate", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-char-ratio", type=float, default=8.0)
    parser.add_argument("--max-chars", type=int, default=4_000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.shuffle_buffer:
        print("Note: --shuffle-buffer is not used; training shuffles indices in the DataLoader.")
    tokenizer = TranslationTokenizer(args.tokenizer)
    output_dir = Path(args.output_dir)
    temporary_dir = output_dir.with_name(output_dir.name + ".building")
    shutil.rmtree(temporary_dir, ignore_errors=True)
    temporary_dir.mkdir(parents=True, exist_ok=True)

    tokens_path = temporary_dir / "tokens.bin"
    metadata: list[tuple[int, int, int, int]] = []
    seen: set[int] | None = set() if args.deduplicate else None
    offset = 0
    stats = {
        "pairs_seen": 0,
        "pairs_kept": 0,
        "examples_written": 0,
        "empty": 0,
        "duplicate": 0,
        "char_filter": 0,
        "token_length_filter": 0,
        "tokens_written": 0,
        "directions": args.directions,
        "max_seq_len": args.max_seq_len,
    }

    directions = (
        ["ko2en", "en2ko"] if args.directions == "both" else [args.directions]
    )
    with tokens_path.open("wb") as token_file:
        iterator = paired_lines(args.eng, args.kor)
        for eng_raw, kor_raw in tqdm(iterator, desc="building", unit="pairs"):
            stats["pairs_seen"] += 1
            if args.max_pairs and stats["pairs_seen"] > args.max_pairs:
                break
            eng = clean_text(eng_raw)
            kor = clean_text(kor_raw)
            if not eng or not kor:
                stats["empty"] += 1
                continue
            if len(eng) > args.max_chars or len(kor) > args.max_chars:
                stats["char_filter"] += 1
                continue
            ratio = max(len(eng), len(kor)) / max(1, min(len(eng), len(kor)))
            if ratio > args.max_char_ratio:
                stats["char_filter"] += 1
                continue
            if seen is not None:
                fingerprint = pair_hash(eng, kor)
                if fingerprint in seen:
                    stats["duplicate"] += 1
                    continue
                seen.add(fingerprint)

            pair_examples = 0
            for direction in directions:
                source, target = (kor, eng) if direction == "ko2en" else (eng, kor)
                result = tokenizer.make_training_example(
                    source, target, direction, args.max_seq_len
                )
                if result is None:
                    stats["token_length_filter"] += 1
                    continue
                full_tokens, prefix_length = result
                array = np.asarray(full_tokens, dtype=np.uint32)
                array.tofile(token_file)
                direction_code = 0 if direction == "ko2en" else 1
                metadata.append((offset, len(full_tokens), prefix_length, direction_code))
                offset += len(full_tokens)
                stats["examples_written"] += 1
                stats["tokens_written"] += len(full_tokens)
                pair_examples += 1
            if pair_examples:
                stats["pairs_kept"] += 1

    if not metadata:
        raise RuntimeError("No examples were written. Check paths, tokenizer, and max length.")
    meta_array = np.asarray(metadata, dtype=META_DTYPE)
    np.save(temporary_dir / "meta.npy", meta_array, allow_pickle=False)
    del metadata

    with (temporary_dir / "stats.json").open("w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    shutil.rmtree(output_dir, ignore_errors=True)
    temporary_dir.rename(output_dir)

    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print(f"Dataset written to {output_dir.resolve()}")


if __name__ == "__main__":
    main()
