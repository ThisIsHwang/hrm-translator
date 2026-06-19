#!/usr/bin/env python3
from __future__ import annotations

import argparse
import random
from collections import defaultdict
from pathlib import Path

from datasets import load_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download and document-split WMT24++ en-ko_KR.")
    parser.add_argument("--output-dir", default="data/raw/wmt24pp")
    parser.add_argument("--dev-fraction", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def sanitize(text: str) -> str:
    return " ".join(str(text).replace("\t", " ").split())


def write_split(rows: list[dict], name: str, output_dir: Path) -> None:
    with (output_dir / f"{name}.eng").open("w", encoding="utf-8") as eng_f, (
        output_dir / f"{name}.kor"
    ).open("w", encoding="utf-8") as kor_f:
        for row in rows:
            eng_f.write(sanitize(row["source"]) + "\n")
            kor_f.write(sanitize(row["target"]) + "\n")


def main() -> None:
    args = parse_args()
    if not 0.0 < args.dev_fraction < 1.0:
        raise ValueError("--dev-fraction must be between 0 and 1")
    dataset = load_dataset("google/wmt24pp", "en-ko_KR", split="train")
    rows = [dict(row) for row in dataset if not bool(row.get("is_bad_source", False))]

    by_document: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_document[str(row["document_id"])].append(row)
    documents = list(by_document)
    random.Random(args.seed).shuffle(documents)
    target_dev = round(len(rows) * args.dev_fraction)
    dev_docs: set[str] = set()
    dev_count = 0
    for document in documents:
        if dev_count >= target_dev:
            break
        dev_docs.add(document)
        dev_count += len(by_document[document])

    dev_rows = [row for row in rows if str(row["document_id"]) in dev_docs]
    test_rows = [row for row in rows if str(row["document_id"]) not in dev_docs]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_split(dev_rows, "dev", output_dir)
    write_split(test_rows, "test", output_dir)
    print(
        f"WMT24++ en-ko_KR: total={len(rows)}, dev={len(dev_rows)}, "
        f"test={len(test_rows)}, documents={len(documents)}"
    )
    print(f"Written to {output_dir.resolve()}")


if __name__ == "__main__":
    main()
