from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModelConfig:
    vocab_size: int = 32_000
    d_model: int = 768
    n_heads: int = 12
    n_layers_per_module: int = 4
    ff_multiplier: float = 4.0
    max_seq_len: int = 512
    rope_theta: float = 10_000.0
    norm_eps: float = 1e-6
    dropout: float = 0.0
    h_cycles: int = 2
    l_cycles: int = 3
    bp_min_steps: int = 2
    bp_max_steps: int = 5
    credit_warmup_ratio: float = 0.20
    gradient_checkpointing: bool = True
    tie_embeddings: bool = False

    def validate(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if self.h_cycles < 1 or self.l_cycles < 1:
            raise ValueError("h_cycles and l_cycles must both be >= 1")
        total_steps = self.h_cycles * (self.l_cycles + 1)
        if not (2 <= self.bp_min_steps <= self.bp_max_steps <= total_steps):
            raise ValueError(
                f"credit horizon must satisfy 2 <= min <= max <= {total_steps}"
            )


@dataclass
class DataConfig:
    train_dir: str = "data/processed/train"
    valid_dir: str = "data/processed/valid"
    tokenizer_model: str = "data/tokenizer/hrm_koen.model"
    pad_id: int = 0
    micro_batch_size: int = 8
    eval_batch_size: int = 8
    bucket_size_multiplier: int = 100
    num_workers: int = 4
    pin_memory: bool = True
    pad_to_multiple: int = 8


@dataclass
class TrainConfig:
    output_dir: str = "runs/hrm_koen_small"
    seed: int = 42
    max_steps: int = 20_000
    grad_accum_steps: int = 8
    learning_rate: float = 3e-4
    min_learning_rate: float = 3e-5
    warmup_steps: int = 1_000
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    log_every: int = 10
    eval_every: int = 500
    eval_batches: int = 100
    save_every: int = 500
    keep_last_checkpoints: int = 3
    compile: bool = False
    compile_mode: str = "default"
    resume: str | None = None


@dataclass
class ExperimentConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def validate(self) -> None:
        self.model.validate()
        if self.data.micro_batch_size < 1 or self.train.grad_accum_steps < 1:
            raise ValueError("batch sizes and grad accumulation must be positive")
        if self.train.max_steps < 1:
            raise ValueError("max_steps must be positive")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _merge_dataclass(instance: Any, values: dict[str, Any]) -> Any:
    allowed = set(instance.__dataclass_fields__)
    unknown = set(values) - allowed
    if unknown:
        raise KeyError(f"Unknown config fields for {type(instance).__name__}: {sorted(unknown)}")
    for key, value in values.items():
        setattr(instance, key, value)
    return instance


def load_config(path: str | Path) -> ExperimentConfig:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    cfg = ExperimentConfig()
    _merge_dataclass(cfg.model, raw.get("model", {}))
    _merge_dataclass(cfg.data, raw.get("data", {}))
    _merge_dataclass(cfg.train, raw.get("train", {}))
    cfg.validate()
    return cfg


def save_config(cfg: ExperimentConfig, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg.to_dict(), f, sort_keys=False, allow_unicode=True)
