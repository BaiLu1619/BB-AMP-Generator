#!/usr/bin/env bash
# Formal GPU representation runs. Never writes into runs/seed{17,18,19}.
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-/home/pengshiyu/.conda/envs/peptune/bin/python}"
DEVICE="${DEVICE:-cuda}"
TRAIN="${TRAIN:--1}"
VAL="${VAL:--1}"
STEPS="${STEPS:-3000}"
WIDTH="${WIDTH:-128}"
BATCH="${BATCH:-64}"
LR="${LR:-0.001}"

echo "python=$PY device=$DEVICE train=$TRAIN val=$VAL steps=$STEPS width=$WIDTH"

$PY test_graph.py -v
$PY chem_validate.py --out "results/formal_chem_validate.json"

for SEED in 17 18 19; do
  OUT="results/graph_ae_seed${SEED}"
  $PY train_graph.py --out "$OUT" --seed "$SEED" --split-seed 17 \
    --device "$DEVICE" --ae --flow 0 --controls \
    --train "$TRAIN" --val "$VAL" --steps "$STEPS" \
    --width "$WIDTH" --batch-size "$BATCH" --lr "$LR" --pool mean

  MASK="results/mask_seed${SEED}"
  $PY train_graph.py --out "$MASK" --seed "$SEED" --split-seed 17 \
    --device "$DEVICE" --ae --flow 0 --controls \
    --attr-mask aa,stereo \
    --train "$TRAIN" --val "$VAL" --steps "$STEPS" \
    --width "$WIDTH" --batch-size "$BATCH" --lr "$LR"

  REP="results/encoder_seed${SEED}"
  $PY train_budget_rep004.py --out "$REP" --seed "$SEED" --device "$DEVICE" \
    --steps "$STEPS" --batch-size "$BATCH" --lr "$LR" --token-dim "$WIDTH" \
    --match-report "$OUT/report.json"
done

echo "formal launches finished"
