#!/usr/bin/env python3
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import time
from pathlib import Path
from typing import Iterator

import torch
from torch import Tensor
from torch.optim import AdamW
from torch.utils.data import DataLoader

from hrm_mt.config import ExperimentConfig, load_config, save_config
from hrm_mt.data import (
    BinaryTranslationDataset,
    LengthBucketBatchSampler,
    TranslationCollator,
)
from hrm_mt.model import HRMTranslationModel
from hrm_mt.tokenizer import TranslationTokenizer
from hrm_mt.utils import (
    atomic_torch_save,
    cosine_learning_rate,
    seed_everything,
    set_optimizer_lr,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train HRM-Text-style bidirectional KO<->EN MT.")
    parser.add_argument("--config", default="configs/h100_small.yaml")
    parser.add_argument("--resume", default=None, help="Checkpoint path or 'latest'")
    return parser.parse_args()


def move_batch(batch: dict[str, Tensor], device: torch.device) -> dict[str, Tensor]:
    return {
        name: tensor.to(device, non_blocking=True)
        for name, tensor in batch.items()
    }


def make_loader(
    dataset: BinaryTranslationDataset,
    cfg: ExperimentConfig,
    training: bool,
) -> tuple[DataLoader, LengthBucketBatchSampler]:
    batch_size = cfg.data.micro_batch_size if training else cfg.data.eval_batch_size
    sampler = LengthBucketBatchSampler(
        dataset.lengths,
        batch_size=batch_size,
        bucket_size_multiplier=cfg.data.bucket_size_multiplier,
        shuffle=training,
        drop_last=training,
        seed=cfg.train.seed + (0 if training else 10_000),
    )
    loader = DataLoader(
        dataset,
        batch_sampler=sampler,
        collate_fn=TranslationCollator(cfg.data.pad_id, cfg.data.pad_to_multiple),
        num_workers=cfg.data.num_workers,
        pin_memory=cfg.data.pin_memory,
        persistent_workers=cfg.data.num_workers > 0,
    )
    return loader, sampler


def infinite_batches(
    loader: DataLoader,
    sampler: LengthBucketBatchSampler,
    start_epoch: int = 0,
) -> Iterator[dict[str, Tensor]]:
    epoch = start_epoch
    while True:
        sampler.set_epoch(epoch)
        yield from loader
        epoch += 1


@torch.inference_mode()
def evaluate_loss(
    model: HRMTranslationModel,
    loader: DataLoader,
    device: torch.device,
    max_batches: int,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    total_correct = 0
    for index, cpu_batch in enumerate(loader):
        if index >= max_batches:
            break
        batch = move_batch(cpu_batch, device)
        with torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=device.type == "cuda",
        ):
            _, metrics = model.compute_loss(
                batch["input_ids"],
                batch["labels"],
                batch["prefix_lengths"],
                batch["attention_mask"],
                bp_steps=model.cfg.bp_max_steps,
            )
        total_loss += float(metrics["loss_sum"].item())
        total_tokens += int(metrics["token_count"].item())
        total_correct += int(metrics["correct"].item())
    model.train()
    mean_loss = total_loss / max(1, total_tokens)
    return {
        "loss": mean_loss,
        "ppl": math.exp(min(20.0, mean_loss)),
        "token_accuracy": total_correct / max(1, total_tokens),
        "tokens": float(total_tokens),
    }


def resolve_resume(value: str | None, output_dir: Path) -> Path | None:
    if value is None:
        return None
    if value == "latest":
        candidates = sorted(output_dir.glob("step_*.pt"))
        if not candidates:
            raise FileNotFoundError(f"No step_*.pt checkpoints in {output_dir}")
        return candidates[-1]
    path = Path(value)
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def prune_checkpoints(output_dir: Path, keep: int) -> None:
    checkpoints = sorted(output_dir.glob("step_*.pt"))
    for checkpoint in checkpoints[:-keep] if keep > 0 else checkpoints:
        checkpoint.unlink(missing_ok=True)


def checkpoint_payload(
    model: HRMTranslationModel,
    optimizer: AdamW,
    cfg: ExperimentConfig,
    step: int,
    best_validation_loss: float,
) -> dict:
    return {
        "step": step,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "model_config": model.config_dict(),
        "experiment_config": cfg.to_dict(),
        "best_validation_loss": best_validation_loss,
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    if args.resume is not None:
        cfg.train.resume = args.resume
    if not torch.cuda.is_available():
        raise RuntimeError("This training recipe expects a CUDA GPU (H100 recommended).")

    device = torch.device("cuda")
    seed_everything(cfg.train.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    tokenizer = TranslationTokenizer(cfg.data.tokenizer_model)
    cfg.model.vocab_size = tokenizer.vocab_size
    cfg.data.pad_id = tokenizer.ids.pad
    output_dir = Path(cfg.train.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, output_dir / "resolved_config.yaml")

    train_set = BinaryTranslationDataset(cfg.data.train_dir)
    valid_set = BinaryTranslationDataset(cfg.data.valid_dir)
    train_loader, train_sampler = make_loader(train_set, cfg, training=True)
    valid_loader, _ = make_loader(valid_set, cfg, training=False)
    if len(train_loader) == 0:
        raise RuntimeError("Training dataset is smaller than one drop-last batch")

    # Initialize directly on the H100; large truncated-normal initialization is
    # much faster than creating all parameters on CPU and copying afterward.
    with torch.device(device):
        model = HRMTranslationModel(cfg.model)
    optimizer = AdamW(
        model.parameters(),
        lr=cfg.train.learning_rate,
        betas=(cfg.train.beta1, cfg.train.beta2),
        weight_decay=cfg.train.weight_decay,
        fused=True,
    )

    start_step = 0
    best_validation_loss = float("inf")
    resume_path = resolve_resume(cfg.train.resume, output_dir)
    if resume_path is not None:
        state = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        start_step = int(state["step"])
        best_validation_loss = float(state.get("best_validation_loss", float("inf")))
        if "torch_rng_state" in state:
            torch.set_rng_state(state["torch_rng_state"])
        if state.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng_state"])
        print(f"Resumed from {resume_path} at optimizer step {start_step}")

    raw_model = model
    if cfg.train.compile:
        model = torch.compile(model, mode=cfg.train.compile_mode, dynamic=True)

    print(f"CUDA device: {torch.cuda.get_device_name(0)}")
    print(f"Parameters: {raw_model.num_parameters():,}")
    print(f"Train examples: {len(train_set):,}; validation examples: {len(valid_set):,}")
    print(
        f"Micro-batch={cfg.data.micro_batch_size}, accumulation={cfg.train.grad_accum_steps}, "
        f"effective examples/step={cfg.data.micro_batch_size * cfg.train.grad_accum_steps}"
    )

    batch_iterator = infinite_batches(train_loader, train_sampler)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    interval_loss = 0.0
    interval_tokens = 0
    interval_correct = 0
    interval_start = time.perf_counter()

    for step in range(start_step, cfg.train.max_steps):
        learning_rate = cosine_learning_rate(
            step,
            cfg.train.max_steps,
            cfg.train.warmup_steps,
            cfg.train.learning_rate,
            cfg.train.min_learning_rate,
        )
        set_optimizer_lr(optimizer, learning_rate)
        bp_steps = raw_model.credit_horizon(step, cfg.train.max_steps)
        step_loss_sum = 0.0
        step_tokens = 0
        step_correct = 0

        for _micro in range(cfg.train.grad_accum_steps):
            batch = move_batch(next(batch_iterator), device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss, metrics = model.compute_loss(
                    batch["input_ids"],
                    batch["labels"],
                    batch["prefix_lengths"],
                    batch["attention_mask"],
                    bp_steps=bp_steps,
                )
                scaled_loss = loss / cfg.train.grad_accum_steps
            scaled_loss.backward()
            step_loss_sum += float(metrics["loss_sum"].item())
            step_tokens += int(metrics["token_count"].item())
            step_correct += int(metrics["correct"].item())

        grad_norm = torch.nn.utils.clip_grad_norm_(
            raw_model.parameters(), cfg.train.grad_clip
        )
        if not torch.isfinite(grad_norm):
            optimizer.zero_grad(set_to_none=True)
            raise FloatingPointError(f"Non-finite gradient norm at step {step + 1}: {grad_norm}")
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        interval_loss += step_loss_sum
        interval_tokens += step_tokens
        interval_correct += step_correct
        completed_step = step + 1

        if completed_step % cfg.train.log_every == 0:
            elapsed = time.perf_counter() - interval_start
            mean_loss = interval_loss / max(1, interval_tokens)
            peak_gib = torch.cuda.max_memory_allocated() / (1024**3)
            print(
                json.dumps(
                    {
                        "step": completed_step,
                        "loss": round(mean_loss, 5),
                        "ppl": round(math.exp(min(20.0, mean_loss)), 3),
                        "token_acc": round(interval_correct / max(1, interval_tokens), 4),
                        "response_tokens_per_s": round(interval_tokens / max(elapsed, 1e-6), 1),
                        "lr": learning_rate,
                        "bp_steps": bp_steps,
                        "grad_norm": round(float(grad_norm), 4),
                        "peak_memory_gib": round(peak_gib, 2),
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
            interval_loss = 0.0
            interval_tokens = 0
            interval_correct = 0
            interval_start = time.perf_counter()
            torch.cuda.reset_peak_memory_stats()

        if completed_step % cfg.train.eval_every == 0:
            metrics = evaluate_loss(
                raw_model, valid_loader, device, cfg.train.eval_batches
            )
            print(json.dumps({"step": completed_step, "validation": metrics}), flush=True)
            if metrics["loss"] < best_validation_loss:
                best_validation_loss = metrics["loss"]
                atomic_torch_save(
                    checkpoint_payload(
                        raw_model, optimizer, cfg, completed_step, best_validation_loss
                    ),
                    output_dir / "best.pt",
                )

        if completed_step % cfg.train.save_every == 0:
            atomic_torch_save(
                checkpoint_payload(
                    raw_model, optimizer, cfg, completed_step, best_validation_loss
                ),
                output_dir / f"step_{completed_step:08d}.pt",
            )
            prune_checkpoints(output_dir, cfg.train.keep_last_checkpoints)

    atomic_torch_save(
        checkpoint_payload(
            raw_model, optimizer, cfg, cfg.train.max_steps, best_validation_loss
        ),
        output_dir / "final.pt",
    )
    print(f"Training complete. Final checkpoint: {output_dir / 'final.pt'}")


if __name__ == "__main__":
    main()
