# AV1 Digits: Generator + Byte-Level Sequence Model

This repo contains:

- A Rust generator that emits tiny AV1 WebM videos of MNIST digit sequences.
- A Python/PyTorch model that reads raw WebM bytes and predicts the 3-digit sequence.
- A Nix flake development environment with all dependencies.

## Generator mode (Rust)

The current generator is intentionally fixed to the lowest-rate mode used in experiments:

- `1 fps`
- `1 second` per digit
- `1 kbps` target bitrate
- fixed scale `1` (`28x28` frames)

Generate samples:

```bash
cargo run -- --samples 10 --digits-per-sample 3 --output-dir out --seed 7
```

Example output filename:

```text
sample_0001_897_1fps_1s_0001kbps.webm
```

## Nix flake environment

Enter the dev shell:

```bash
nix develop
```

The shell provides:

- `cargo`, `rustc`
- `ffmpeg-full`
- `python312` + `torch`, `numpy`, `pandas`, `pytest`, `rich`, `scikit-learn`, `tqdm`
- `PYTHONPATH=python`
- `PYTORCH_ENABLE_MPS_FALLBACK=1`

Convenience aliases in shell:

- `gen-train`, `gen-val`, `gen-test`
- `train-byte`, `eval-byte`, `predict-byte`

## Python package layout

- `python/av1seq/generate_dataset.py`: calls Rust generator and writes `manifest.csv`
- `python/av1seq/dataset.py`: byte tokenizer + manifest dataset loader
- `python/av1seq/model.py`: transformer encoder/decoder byte model
- `python/av1seq/train.py`: training loop + checkpointing
- `python/av1seq/eval.py`: test evaluation + confusion matrices
- `python/av1seq/predict.py`: inference CLI for one `.webm`

## Dataset generation

Generate split manifests with production-ish sizes:

```bash
python -m av1seq.generate_dataset --split train --samples 200000 --seed 101 --output-dir data/raw/train
python -m av1seq.generate_dataset --split val --samples 20000 --seed 102 --output-dir data/raw/val
python -m av1seq.generate_dataset --split test --samples 20000 --seed 103 --output-dir data/raw/test
```

Each split writes:

- `*.webm` videos
- `manifest.csv` with columns: `path,label,d1,d2,d3,num_bytes`

## Training

```bash
python -m av1seq.train \
  --train-manifest data/raw/train/manifest.csv \
  --val-manifest data/raw/val/manifest.csv \
  --batch-size 64 \
  --epochs 30 \
  --device cpu \
  --out-dir runs/byteformer_v1
```

`max_bytes` is resolved automatically to the smallest value that is larger than the largest manifest sample (and on MPS, also divisible by `--mla-latent-dim`).

Artifacts:

- `runs/byteformer_v1/best.pt`
- `runs/byteformer_v1/history.json`
- `runs/byteformer_v1/train_config.json`

## Evaluation

```bash
python -m av1seq.eval \
  --checkpoint runs/byteformer_v1/best.pt \
  --test-manifest data/raw/test/manifest.csv \
  --device cpu \
  --output-json runs/byteformer_v1/test_metrics.json
```

Metrics reported:

- `digit_acc`
- `sequence_acc`
- `nll`
- per-position confusion matrices

## Prediction

```bash
python -m av1seq.predict \
  --checkpoint runs/byteformer_v1/best.pt \
  --input out/sample_0001_897_1fps_1s_0001kbps.webm \
  --device cpu
```

Output is JSON with predicted digits and confidence per position.

## Tests

```bash
PYTHONPATH=python pytest -q python/tests
cargo fmt --all -- --check
cargo clippy --all-targets --all-features
cargo test
```
