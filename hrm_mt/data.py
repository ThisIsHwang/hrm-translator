from __future__ import annotations

import gzip
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence, TextIO

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset, Sampler


META_DTYPE = np.dtype(
    [
        ("offset", "<u8"),
        ("length", "<u4"),
        ("prefix_length", "<u4"),
        ("direction", "u1"),
    ]
)


def open_text(path: str | Path) -> TextIO:
    path = Path(path)
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return path.open("r", encoding="utf-8", errors="replace")


def paired_lines(path_a: str | Path, path_b: str | Path) -> Iterator[tuple[str, str]]:
    with open_text(path_a) as fa, open_text(path_b) as fb:
        line_number = 0
        while True:
            a = fa.readline()
            b = fb.readline()
            if not a and not b:
                return
            line_number += 1
            if not a or not b:
                raise ValueError(
                    f"Parallel files have different line counts near line {line_number}: "
                    f"{path_a} vs {path_b}"
                )
            yield a.rstrip("\n\r"), b.rstrip("\n\r")


class BinaryTranslationDataset(Dataset[dict[str, object]]):
    """Memory-mapped variable-length token examples."""

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        meta_path = self.directory / "meta.npy"
        tokens_path = self.directory / "tokens.bin"
        if not meta_path.is_file() or not tokens_path.is_file():
            raise FileNotFoundError(
                f"Missing meta.npy or tokens.bin in {self.directory}. Run build_dataset.py."
            )
        self.meta = np.load(meta_path, mmap_mode="r")
        if self.meta.dtype != META_DTYPE:
            raise ValueError(f"Unexpected metadata dtype: {self.meta.dtype}")
        self.tokens = np.memmap(tokens_path, mode="r", dtype=np.uint32)
        self.lengths = np.asarray(self.meta["length"], dtype=np.int64) - 1

    def __len__(self) -> int:
        return int(self.meta.shape[0])

    def __getitem__(self, index: int) -> dict[str, object]:
        row = self.meta[index]
        offset = int(row["offset"])
        length = int(row["length"])
        tokens = np.asarray(self.tokens[offset : offset + length], dtype=np.int64).copy()
        return {
            "tokens": torch.from_numpy(tokens),
            "prefix_length": int(row["prefix_length"]),
            "direction": int(row["direction"]),
        }


class LengthBucketBatchSampler(Sampler[list[int]]):
    """Shuffle examples, sort within large pools, then emit near-length batches."""

    def __init__(
        self,
        lengths: Sequence[int] | np.ndarray,
        batch_size: int,
        bucket_size_multiplier: int = 100,
        shuffle: bool = True,
        drop_last: bool = False,
        seed: int = 42,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.lengths = np.asarray(lengths, dtype=np.int64)
        self.batch_size = batch_size
        self.pool_size = max(batch_size, batch_size * bucket_size_multiplier)
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        n = len(self.lengths)
        if self.drop_last:
            return n // self.batch_size
        return (n + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[list[int]]:
        rng = random.Random(self.seed + self.epoch)
        indices = list(range(len(self.lengths)))
        if self.shuffle:
            rng.shuffle(indices)

        batches: list[list[int]] = []
        for start in range(0, len(indices), self.pool_size):
            pool = indices[start : start + self.pool_size]
            pool.sort(key=lambda idx: int(self.lengths[idx]))
            for batch_start in range(0, len(pool), self.batch_size):
                batch = pool[batch_start : batch_start + self.batch_size]
                if len(batch) == self.batch_size or not self.drop_last:
                    batches.append(batch)
        if self.shuffle:
            rng.shuffle(batches)
        yield from batches


@dataclass
class TranslationCollator:
    pad_id: int
    pad_to_multiple: int = 8

    def __call__(self, examples: list[dict[str, object]]) -> dict[str, Tensor]:
        if not examples:
            raise ValueError("Empty batch")
        input_lengths = [int(ex["tokens"].shape[0]) - 1 for ex in examples]  # type: ignore[index,union-attr]
        max_length = max(input_lengths)
        if self.pad_to_multiple > 1:
            max_length = (
                (max_length + self.pad_to_multiple - 1) // self.pad_to_multiple
            ) * self.pad_to_multiple

        batch = len(examples)
        input_ids = torch.full((batch, max_length), self.pad_id, dtype=torch.long)
        labels = torch.full((batch, max_length), -100, dtype=torch.long)
        attention_mask = torch.zeros((batch, max_length), dtype=torch.bool)
        prefix_lengths = torch.empty(batch, dtype=torch.long)
        directions = torch.empty(batch, dtype=torch.long)

        for row, example in enumerate(examples):
            full = example["tokens"]
            assert isinstance(full, Tensor)
            prefix_length = int(example["prefix_length"])
            seq_length = full.numel() - 1
            if not (2 <= prefix_length <= seq_length):
                raise ValueError(
                    f"Invalid prefix_length={prefix_length} for input length={seq_length}"
                )
            input_ids[row, :seq_length] = full[:-1]
            labels[row, :seq_length] = full[1:]
            # The <sep> query (index prefix_length-1) predicts the first response token.
            labels[row, : prefix_length - 1] = -100
            attention_mask[row, :seq_length] = True
            prefix_lengths[row] = prefix_length
            directions[row] = int(example["direction"])

        if labels.ne(-100).sum() == 0:
            raise ValueError("Batch contains no response tokens")
        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask,
            "prefix_lengths": prefix_lengths,
            "directions": directions,
        }
