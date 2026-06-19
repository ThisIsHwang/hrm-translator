from __future__ import annotations

from typing import Iterable

import torch
from torch import Tensor

from .model import HRMTranslationModel
from .tokenizer import TranslationTokenizer


@torch.inference_mode()
def greedy_translate_batch(
    model: HRMTranslationModel,
    tokenizer: TranslationTokenizer,
    texts: list[str],
    direction: str,
    device: torch.device,
    max_new_tokens: int = 192,
) -> list[str]:
    if not texts:
        return []
    model.eval()
    max_source_tokens = max(1, model.cfg.max_seq_len - max_new_tokens - 3)
    sequences = [tokenizer.make_prefix(text, direction, max_source_tokens) for text in texts]
    prefix_lengths = [len(sequence) for sequence in sequences]
    finished = [False] * len(sequences)

    forbidden = [
        tokenizer.ids.pad,
        tokenizer.ids.bos,
        tokenizer.ids.ko2en,
        tokenizer.ids.en2ko,
        tokenizer.ids.sep,
    ]

    for _ in range(max_new_tokens):
        active_capacity = [model.cfg.max_seq_len - len(sequence) for sequence in sequences]
        if max(active_capacity) <= 0:
            break
        max_len = max(len(sequence) for sequence in sequences)
        input_ids = torch.full(
            (len(sequences), max_len), tokenizer.ids.pad, dtype=torch.long, device=device
        )
        attention_mask = torch.zeros(
            (len(sequences), max_len), dtype=torch.bool, device=device
        )
        last_positions = torch.empty(len(sequences), dtype=torch.long, device=device)
        for row, sequence in enumerate(sequences):
            length = len(sequence)
            input_ids[row, :length] = torch.tensor(sequence, dtype=torch.long, device=device)
            attention_mask[row, :length] = True
            last_positions[row] = length - 1

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(
                input_ids,
                torch.tensor(prefix_lengths, dtype=torch.long, device=device),
                attention_mask,
                bp_steps=model.cfg.bp_max_steps,
            )
        next_logits = logits[
            torch.arange(len(sequences), device=device), last_positions
        ].float()
        next_logits[:, forbidden] = -torch.inf
        next_tokens = next_logits.argmax(dim=-1).tolist()

        all_finished = True
        for row, token_id in enumerate(next_tokens):
            if finished[row]:
                continue
            if len(sequences[row]) >= model.cfg.max_seq_len:
                finished[row] = True
                continue
            sequences[row].append(int(token_id))
            if token_id == tokenizer.ids.eos:
                finished[row] = True
            else:
                all_finished = False
        if all_finished:
            break

    outputs: list[str] = []
    for sequence, prefix_length in zip(sequences, prefix_lengths):
        generated = sequence[prefix_length:]
        if tokenizer.ids.eos in generated:
            generated = generated[: generated.index(tokenizer.ids.eos)]
        outputs.append(tokenizer.decode(generated))
    return outputs


def batched(iterable: list[str], batch_size: int) -> Iterable[list[str]]:
    for start in range(0, len(iterable), batch_size):
        yield iterable[start : start + batch_size]
