from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from av1seq.dataset import WebmByteDataset, load_manifest
from av1seq.metrics import RunningMetrics, finalize_running_metrics, update_running_metrics
from av1seq.model import ByteFormerConfig, ByteSequencePredictor
from av1seq.utils import resolve_device, save_json, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train byte-level AV1 sequence predictor")
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--val-manifest", type=Path, required=True)
    parser.add_argument("--test-manifest", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--embed-dim", type=int, default=192)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--num-encoder-layers", type=int, default=8)
    parser.add_argument("--num-decoder-layers", type=int, default=2)
    parser.add_argument("--ffn-dim", type=int, default=768)
    parser.add_argument("--mla-latent-dim", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--warmup-epochs", type=int, default=1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    parser.add_argument("--progress", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


def serialize_args(args: argparse.Namespace) -> dict:
    serialized: dict = {}
    for key, value in vars(args).items():
        serialized[key] = str(value) if isinstance(value, Path) else value
    return serialized


def build_scheduler(
    optimizer: AdamW,
    total_steps: int,
    warmup_steps: int,
) -> LambdaLR:
    total_steps = max(1, total_steps)
    warmup_steps = max(0, warmup_steps)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)

        if total_steps <= warmup_steps:
            return 1.0

        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(max(progress, 0.0), 1.0)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return LambdaLR(optimizer, lr_lambda=lr_lambda)


def run_epoch(
    model: ByteSequencePredictor,
    loader: DataLoader,
    device: torch.device,
    optimizer: AdamW | None,
    scheduler: LambdaLR | None,
    grad_clip: float,
    stage_name: str,
    epoch: int,
    show_progress: bool,
) -> dict:
    training = optimizer is not None
    model.train(mode=training)

    running = RunningMetrics()
    iterator = loader
    progress_bar = None

    if show_progress:
        progress_bar = tqdm(loader, desc=f"epoch {epoch:03d} {stage_name}", leave=False)
        iterator = progress_bar

    for step_index, batch in enumerate(iterator, start=1):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        targets = batch["targets"].to(device)

        if training:
            optimizer.zero_grad(set_to_none=True)

        logits = model(input_ids=input_ids, attention_mask=attention_mask)
        loss = update_running_metrics(running, logits, targets)

        if training:
            loss.backward()
            if grad_clip > 0 and device.type != "mps":
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()

        if progress_bar is not None and step_index % 10 == 0:
            avg_nll = running.nll_sum / max(1, running.nll_count)
            progress_bar.set_postfix(nll=f"{avg_nll:.3f}")

    if progress_bar is not None:
        progress_bar.close()

    return finalize_running_metrics(running)


def sequence_error(metrics: dict) -> float:
    return 1.0 - metrics["sequence_acc"]


def find_largest_num_bytes(manifest_paths: list[Path]) -> tuple[int, Path]:
    largest_num_bytes = -1
    largest_path: Path | None = None

    for manifest_path in manifest_paths:
        for row in load_manifest(manifest_path):
            if row.num_bytes > largest_num_bytes:
                largest_num_bytes = row.num_bytes
                largest_path = row.path

    if largest_path is None:
        raise ValueError("manifests contain no rows")

    return largest_num_bytes, largest_path


def round_up_to_multiple(value: int, multiple: int) -> int:
    if value <= 0:
        raise ValueError("value must be > 0")
    if multiple <= 0:
        raise ValueError("multiple must be > 0")
    return ((value + multiple - 1) // multiple) * multiple


def resolve_auto_max_bytes(
    largest_num_bytes: int,
    mla_latent_dim: int,
    device_type: str,
) -> int:
    if largest_num_bytes < 0:
        raise ValueError("largest_num_bytes must be >= 0")

    min_required = largest_num_bytes + 1
    if device_type == "mps":
        return round_up_to_multiple(min_required, mla_latent_dim)
    return min_required


def main() -> None:
    args = parse_args()
    serialized_args = serialize_args(args)
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be > 0")
    if args.epochs <= 0:
        raise ValueError("--epochs must be > 0")
    if args.embed_dim <= 0:
        raise ValueError("--embed-dim must be > 0")
    if args.num_heads <= 0:
        raise ValueError("--num-heads must be > 0")
    if args.num_encoder_layers <= 0:
        raise ValueError("--num-encoder-layers must be > 0")
    if args.num_decoder_layers <= 0:
        raise ValueError("--num-decoder-layers must be > 0")
    if args.ffn_dim <= 0:
        raise ValueError("--ffn-dim must be > 0")
    if args.mla_latent_dim <= 0:
        raise ValueError("--mla-latent-dim must be > 0")
    if args.embed_dim % args.num_heads != 0:
        raise ValueError("--embed-dim must be divisible by --num-heads")

    set_seed(args.seed)
    device = resolve_device(args.device)

    if args.grad_clip > 0 and device.type == "mps":
        print("warning: gradient clipping disabled on MPS due torch runtime crash in clip_grad_norm_")

    args.out_dir.mkdir(parents=True, exist_ok=True)

    manifest_paths = [args.train_manifest, args.val_manifest]
    if args.test_manifest is not None:
        manifest_paths.append(args.test_manifest)

    largest_num_bytes, largest_path = find_largest_num_bytes(manifest_paths)
    max_bytes = resolve_auto_max_bytes(
        largest_num_bytes=largest_num_bytes,
        mla_latent_dim=args.mla_latent_dim,
        device_type=device.type,
    )
    serialized_args["max_bytes"] = max_bytes
    print(
        f"info: auto-resolved max_bytes={max_bytes} "
        f"(largest file size={largest_num_bytes} from {largest_path})"
    )

    train_dataset = WebmByteDataset(args.train_manifest, max_bytes=max_bytes)
    val_dataset = WebmByteDataset(args.val_manifest, max_bytes=max_bytes)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    test_loader: DataLoader | None = None
    if args.test_manifest is not None:
        test_dataset = WebmByteDataset(args.test_manifest, max_bytes=max_bytes)
        test_loader = DataLoader(
            test_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
        )

    model_config = ByteFormerConfig(
        max_bytes=max_bytes,
        embed_dim=args.embed_dim,
        num_heads=args.num_heads,
        num_encoder_layers=args.num_encoder_layers,
        num_decoder_layers=args.num_decoder_layers,
        ffn_dim=args.ffn_dim,
        mla_latent_dim=args.mla_latent_dim,
    )
    model = ByteSequencePredictor(model_config).to(device)

    optimizer = AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.95),
    )

    total_steps = args.epochs * max(1, len(train_loader))
    warmup_steps = args.warmup_epochs * max(1, len(train_loader))
    scheduler = build_scheduler(optimizer, total_steps=total_steps, warmup_steps=warmup_steps)

    best_sequence_acc = -1.0
    history: list[dict] = []

    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(
            model=model,
            loader=train_loader,
            device=device,
            optimizer=optimizer,
            scheduler=scheduler,
            grad_clip=args.grad_clip,
            stage_name="train",
            epoch=epoch,
            show_progress=args.progress,
        )

        with torch.no_grad():
            val_metrics = run_epoch(
                model=model,
                loader=val_loader,
                device=device,
                optimizer=None,
                scheduler=None,
                grad_clip=args.grad_clip,
                stage_name="val",
                epoch=epoch,
                show_progress=args.progress,
            )

            test_metrics: dict | None = None
            if test_loader is not None:
                test_metrics = run_epoch(
                    model=model,
                    loader=test_loader,
                    device=device,
                    optimizer=None,
                    scheduler=None,
                    grad_clip=args.grad_clip,
                    stage_name="test",
                    epoch=epoch,
                    show_progress=args.progress,
                )

        entry = {
            "epoch": epoch,
            "train": train_metrics,
            "val": val_metrics,
            "lr": float(optimizer.param_groups[0]["lr"]),
        }
        if test_metrics is not None:
            entry["test"] = test_metrics
        history.append(entry)

        message = (
            f"epoch={epoch:03d} "
            f"train_seq_err={sequence_error(train_metrics):.4f} "
            f"val_seq_err={sequence_error(val_metrics):.4f} "
            f"train_nll={train_metrics['nll']:.4f} "
            f"val_nll={val_metrics['nll']:.4f}"
        )
        if test_metrics is not None:
            message = (
                f"{message} "
                f"test_seq_err={sequence_error(test_metrics):.4f} "
                f"test_nll={test_metrics['nll']:.4f}"
            )
        print(message)

        if val_metrics["sequence_acc"] > best_sequence_acc:
            best_sequence_acc = val_metrics["sequence_acc"]
            checkpoint = {
                "model_state": model.state_dict(),
                "model_config": model_config.to_dict(),
                "train_args": serialized_args,
                "epoch": epoch,
                "val_metrics": val_metrics,
            }
            if test_metrics is not None:
                checkpoint["test_metrics"] = test_metrics
            torch.save(checkpoint, args.out_dir / "best.pt")

    save_json(args.out_dir / "history.json", {"epochs": history})
    save_json(
        args.out_dir / "train_config.json",
        {
            "args": serialized_args,
            "model_config": model_config.to_dict(),
            "best_sequence_acc": best_sequence_acc,
        },
    )


if __name__ == "__main__":
    main()

