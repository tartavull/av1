from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from av1seq.dataset import WebmByteDataset
from av1seq.metrics import RunningMetrics, finalize_running_metrics, update_running_metrics
from av1seq.utils import load_model_from_checkpoint, resolve_device, save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate byte-level AV1 sequence predictor")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--test-manifest", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    parser.add_argument("--output-json", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)

    model, checkpoint = load_model_from_checkpoint(args.checkpoint, device)
    max_bytes = int(checkpoint["model_config"]["max_bytes"])

    test_dataset = WebmByteDataset(args.test_manifest, max_bytes=max_bytes)
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    confusions = [torch.zeros((10, 10), dtype=torch.long) for _ in range(3)]
    running = RunningMetrics()

    with torch.no_grad():
        model.eval()
        for batch in test_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            targets = batch["targets"].to(device)

            logits = model(input_ids=input_ids, attention_mask=attention_mask)
            update_running_metrics(running, logits, targets)

            predictions = logits.argmax(dim=-1)
            for position in range(3):
                t = targets[:, position].cpu()
                p = predictions[:, position].cpu()
                for target_digit, pred_digit in zip(t, p, strict=False):
                    confusions[position][int(target_digit), int(pred_digit)] += 1

    metrics = finalize_running_metrics(running)
    metrics["confusion_matrix"] = [matrix.tolist() for matrix in confusions]

    print("Evaluation metrics:")
    print(f"digit_acc: {metrics['digit_acc']:.6f}")
    print(f"sequence_acc: {metrics['sequence_acc']:.6f}")
    print(f"nll: {metrics['nll']:.6f}")

    if args.output_json is not None:
        save_json(args.output_json, metrics)


if __name__ == "__main__":
    main()
