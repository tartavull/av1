#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

TRAIN_SAMPLES="${TRAIN_SAMPLES:-60000}"
VAL_SAMPLES="${VAL_SAMPLES:-10000}"
TEST_SAMPLES="${TEST_SAMPLES:-10000}"
DIGITS_PER_SAMPLE="${DIGITS_PER_SAMPLE:-3}"
BATCH_SIZE="${BATCH_SIZE:-64}"
EPOCHS="${EPOCHS:-30}"
DEVICE="${DEVICE:-cpu}"
OUT_DIR="${OUT_DIR:-runs/full_auto}"
DATA_ROOT="${DATA_ROOT:-data/raw/full}"
GENERATOR_CMD="${GENERATOR_CMD:-./target/release/mnist_av1}"

mkdir -p "$DATA_ROOT/train" "$DATA_ROOT/val" "$DATA_ROOT/test"
mkdir -p "$OUT_DIR"

echo "[full] start: $(date -u +'%Y-%m-%dT%H:%M:%SZ')"
echo "[full] config: train=$TRAIN_SAMPLES val=$VAL_SAMPLES test=$TEST_SAMPLES batch=$BATCH_SIZE epochs=$EPOCHS device=$DEVICE"

python -m av1seq.generate_dataset \
  --split train \
  --samples "$TRAIN_SAMPLES" \
  --seed 101 \
  --digits-per-sample "$DIGITS_PER_SAMPLE" \
  --generator-command "$GENERATOR_CMD" \
  --output-dir "$DATA_ROOT/train"

python -m av1seq.generate_dataset \
  --split val \
  --samples "$VAL_SAMPLES" \
  --seed 102 \
  --digits-per-sample "$DIGITS_PER_SAMPLE" \
  --generator-command "$GENERATOR_CMD" \
  --output-dir "$DATA_ROOT/val"

python -m av1seq.generate_dataset \
  --split test \
  --samples "$TEST_SAMPLES" \
  --seed 103 \
  --digits-per-sample "$DIGITS_PER_SAMPLE" \
  --generator-command "$GENERATOR_CMD" \
  --output-dir "$DATA_ROOT/test"

python -m av1seq.train \
  --train-manifest "$DATA_ROOT/train/manifest.csv" \
  --val-manifest "$DATA_ROOT/val/manifest.csv" \
  --batch-size "$BATCH_SIZE" \
  --epochs "$EPOCHS" \
  --device "$DEVICE" \
  --out-dir "$OUT_DIR"

python -m av1seq.eval \
  --checkpoint "$OUT_DIR/best.pt" \
  --test-manifest "$DATA_ROOT/test/manifest.csv" \
  --batch-size "$BATCH_SIZE" \
  --device "$DEVICE" \
  --output-json "$OUT_DIR/test_metrics.json"

echo "[full] done: $(date -u +'%Y-%m-%dT%H:%M:%SZ')"
