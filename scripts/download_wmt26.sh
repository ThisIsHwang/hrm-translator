#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-mini}"
JOBS="${JOBS:-8}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if ! command -v mtdata >/dev/null 2>&1; then
  echo "mtdata not found. Run: pip install 'mtdata[hf,xlsx]==0.5.1'" >&2
  exit 1
fi

case "$MODE" in
  mini)
    OUT="data/raw/wmt26-mini"
    mkdir -p "$(dirname "$OUT")"
    mtdata get -l eng-kor --merge -o "$OUT" --train \
      OPUS-opus100_train-1-eng-kor \
      OPUS-ted2020-v1-eng-kor \
      OPUS-globalvoices-v2018q4-eng-kor \
      OPUS-tatoeba-v20230412-eng-kor \
      OPUS-wikimedia-v20230407-eng-kor \
      Neulab-tedtalks_train-1-eng-kor
    ;;
  full)
    OUT="data/raw/wmt26-full"
    RECIPE_DIR="data/recipes/wmt26"
    mkdir -p "$RECIPE_DIR" "$(dirname "$OUT")"
    RECIPE="$RECIPE_DIR/mtdata.recipes.wmt26-constrained.yml"
    if [[ ! -f "$RECIPE" ]]; then
      python - "$RECIPE" <<'PY'
from pathlib import Path
from urllib.request import urlretrieve
import sys
urlretrieve(
    "https://www.statmt.org/wmt26/mtdata/mtdata.recipes.wmt26-constrained.yml",
    sys.argv[1],
)
PY
    fi
    MTDATA_RECIPES="$RECIPE_DIR" mtdata get-recipe \
      -ri wmt26-eng-kor -o "$OUT" --merge -j "$JOBS"
    ;;
  *)
    echo "Usage: $0 [mini|full]" >&2
    exit 2
    ;;
esac

echo "Prepared $OUT"
echo "English: $OUT/train.eng"
echo "Korean : $OUT/train.kor"
