from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from av1seq.dataset import tokenize_bytes
from av1seq.utils import load_model_from_checkpoint, resolve_device


def predict_file(
    checkpoint_path: Path,
    input_path: Path,
    device_name: str = "cpu",
) -> dict:
    device = resolve_device(device_name)
    model, checkpoint = load_model_from_checkpoint(checkpoint_path, device)

    max_bytes = int(checkpoint["model_config"]["max_bytes"])
    raw_bytes = input_path.read_bytes()
    input_ids, attention_mask = tokenize_bytes(raw_bytes, max_bytes=max_bytes)

    with torch.no_grad():
        logits = model(
            input_ids=input_ids.unsqueeze(0).to(device),
            attention_mask=attention_mask.unsqueeze(0).to(device),
        )[0]
        probabilities = torch.softmax(logits, dim=-1)

    pred_digits = probabilities.argmax(dim=-1).tolist()
    confidence = probabilities.max(dim=-1).values.tolist()

    return {
        "input_path": str(input_path.resolve()),
        "predicted_digits": pred_digits,
        "predicted_sequence": "".join(str(d) for d in pred_digits),
        "confidence": [float(c) for c in confidence],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict digit sequence from AV1 WebM file")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = predict_file(args.checkpoint, args.input, args.device)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
