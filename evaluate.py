#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import sacrebleu
import torch
from tqdm import tqdm

from hrm_mt.checkpoint import load_model_checkpoint
from hrm_mt.data import open_text
from hrm_mt.generation import greedy_translate_batch
from hrm_mt.tokenizer import TranslationTokenizer


def read_lines(path: str | Path) -> list[str]:
    with open_text(path) as f:
        return [line.rstrip("\n\r") for line in f]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate greedy WMT translation with BLEU and chrF.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--eng", required=True)
    parser.add_argument("--kor", required=True)
    parser.add_argument("--direction", choices=["ko2en", "en2ko", "both"], default="both")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--output-dir", default="eval_outputs")
    return parser.parse_args()


def evaluate_direction(
    direction: str,
    eng: list[str],
    kor: list[str],
    model,
    tokenizer: TranslationTokenizer,
    device: torch.device,
    batch_size: int,
    max_new_tokens: int,
    output_dir: Path,
) -> dict[str, float | int | str]:
    sources, references = (kor, eng) if direction == "ko2en" else (eng, kor)
    hypotheses: list[str] = []
    for start in tqdm(range(0, len(sources), batch_size), desc=direction):
        hypotheses.extend(
            greedy_translate_batch(
                model,
                tokenizer,
                sources[start : start + batch_size],
                direction,
                device,
                max_new_tokens=max_new_tokens,
            )
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    hypothesis_path = output_dir / f"{direction}.hyp.txt"
    with hypothesis_path.open("w", encoding="utf-8") as f:
        for hypothesis in hypotheses:
            f.write(hypothesis.replace("\n", " ") + "\n")

    bleu_tokenizer = "13a" if direction == "ko2en" else "intl"
    bleu = sacrebleu.corpus_bleu(
        hypotheses,
        [references],
        tokenize=bleu_tokenizer,
        lowercase=False,
    )
    chrf = sacrebleu.corpus_chrf(hypotheses, [references], word_order=2)
    exact = sum(h.strip() == r.strip() for h, r in zip(hypotheses, references))
    return {
        "direction": direction,
        "sentences": len(sources),
        "bleu": round(bleu.score, 3),
        "bleu_tokenizer": bleu_tokenizer,
        "chrf2": round(chrf.score, 3),
        "exact_match": round(exact / max(1, len(sources)), 5),
        "hypotheses": str(hypothesis_path),
    }


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    eng = read_lines(args.eng)
    kor = read_lines(args.kor)
    if len(eng) != len(kor):
        raise ValueError(f"Line-count mismatch: eng={len(eng)}, kor={len(kor)}")

    device = torch.device("cuda")
    tokenizer = TranslationTokenizer(args.tokenizer)
    model, _ = load_model_checkpoint(args.checkpoint, device)
    if model.cfg.vocab_size != tokenizer.vocab_size:
        raise ValueError("Checkpoint/tokenizer vocabulary mismatch")

    directions = ["ko2en", "en2ko"] if args.direction == "both" else [args.direction]
    output_dir = Path(args.output_dir)
    results = [
        evaluate_direction(
            direction,
            eng,
            kor,
            model,
            tokenizer,
            device,
            args.batch_size,
            args.max_new_tokens,
            output_dir,
        )
        for direction in directions
    ]
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
