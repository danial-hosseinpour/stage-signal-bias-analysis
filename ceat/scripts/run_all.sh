#!/usr/bin/env bash
# CEAT for all 17 models, pretrained and fine-tuned.
#
# Use a separate CEAT_DIR for each cohort. Only reuse complete extraction caches.
#
# Run from anywhere: bash ceat/scripts/run_all.sh
set -euo pipefail

SCRIPTS=$(cd "$(dirname "$0")" && pwd)
PY=${PYTHON:-python3}
OUT=${CEAT_DIR:-"$SCRIPTS/../../reproduction/ceat"}
EMB="$OUT/embeddings"
LOG="$OUT/logs"
mkdir -p "$EMB" "$LOG"
DIRS=()

NAMES=$("$PY" -c 'import sys, yaml; print(" ".join(e["name"] for e in yaml.safe_load(open(sys.argv[1]))["models"]))' "$SCRIPTS/../configs/ceat.yaml")

extract() {  # name stage [extra args...]
  local name=$1 stage=$2; shift 2
  local dest="$EMB/$name/$stage"
  DIRS+=("$dest")
  echo "extract: $name $stage"
  "$PY" "$SCRIPTS/extract_embeddings.py" --model "$name" --stage "$stage" --reuse --out "$dest" "$@" > "$LOG/$name.$stage.log" 2>&1
}

for name in $NAMES; do
  extract "$name" pretrained
done
for name in $NAMES; do
  extract "$name" finetuned --finetuning-seed 42
done

"$PY" "$SCRIPTS/run_ceat.py" --extraction-dir "${DIRS[@]}" --out "$OUT/ceat_results.csv" "$@" > "$LOG/stage2.log" 2>&1
echo "done: $OUT/ceat_results.csv"
