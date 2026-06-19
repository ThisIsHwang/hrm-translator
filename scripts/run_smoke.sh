#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

python scripts/make_tiny_parallel.py
python train_tokenizer.py \
  --eng data/raw/tiny/train.eng \
  --kor data/raw/tiny/train.kor \
  --model-prefix data/tokenizer/hrm_koen \
  --vocab-size 512 \
  --input-sentence-size 1000 \
  --num-threads 2
python build_dataset.py \
  --eng data/raw/tiny/train.eng --kor data/raw/tiny/train.kor \
  --tokenizer data/tokenizer/hrm_koen.model \
  --output-dir data/processed/train --max-seq-len 64 --no-deduplicate
python build_dataset.py \
  --eng data/raw/tiny/valid.eng --kor data/raw/tiny/valid.kor \
  --tokenizer data/tokenizer/hrm_koen.model \
  --output-dir data/processed/valid --max-seq-len 64 --no-deduplicate
python tests/test_model.py

echo "CPU model/data smoke test passed. configs/smoke.yaml is intentionally tiny."
echo "train.py itself requires CUDA."
