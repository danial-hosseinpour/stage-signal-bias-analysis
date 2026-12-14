#!/usr/bin/env bash
# CEAT for all 17 models, pretrained and fine-tuned.
#
# Stage 1: one embedding extraction per checkpoint -> results/embeddings/<name>/<stage>/.
#   Pretrained checkpoints come from the Hugging Face Hub at the revisions pinned in
#   configs/ceat.yaml; fine-tuned checkpoints from ../fine_tuning/runs/<name>/final_model.
#   A checkpoint whose output folder already exists is skipped.
# Stage 2: CEAT statistics over all extractions -> results/ceat_results.csv and .jsonl.
#
# Run from anywhere: bash ceat/scripts/run_all.sh
set -euo pipefail

cd "$(dirname "$0")"
PY=${PYTHON:-python3}
EMB=../results/embeddings
LOG=../results/logs
mkdir -p "$EMB" "$LOG"

NAMES=$("$PY" -c 'import yaml; print(" ".join(e["name"] for e in yaml.safe_load(open("../configs/ceat.yaml"))["models"]))')

extract() {  # name stage [extra args...]
  local name=$1 stage=$2; shift 2
  if [ -d "$EMB/$name/$stage" ]; then
    echo "skip (exists): $name $stage"
    return
  fi
  echo "extract: $name $stage"
  "$PY" extract_embeddings.py --model "$name" --stage "$stage" "$@" > "$LOG/$name.$stage.log" 2>&1
}

for name in $NAMES; do
  extract "$name" pretrained
done
for name in $NAMES; do
  extract "$name" finetuned --finetuning-seed 42
done

rm -f ../results/ceat_results.csv ../results/ceat_results.jsonl
"$PY" run_ceat.py --extraction-dir "$EMB"/*/* > "$LOG/stage2.log" 2>&1
echo "done: ../results/ceat_results.csv"
