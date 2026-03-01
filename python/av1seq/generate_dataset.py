from __future__ import annotations

import argparse
import csv
import shlex
import subprocess
from pathlib import Path

from av1seq.dataset import parse_label_from_filename


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate labeled WebM AV1 dataset using the Rust generator"
    )
    parser.add_argument("--split", default="train", help="Name for bookkeeping/logging")
    parser.add_argument("--samples", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--digits-per-sample", type=int, default=3)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--generator-command",
        default="cargo run --release --",
        help="Command prefix used to invoke the Rust generator",
    )
    parser.add_argument(
        "--clean",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Remove existing .webm and manifest.csv in output-dir before generation",
    )
    parser.add_argument(
        "--quiet-generator",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Suppress per-sample generator logs; print only split-level progress",
    )
    return parser.parse_args()


def run_generator(args: argparse.Namespace) -> None:
    command = shlex.split(args.generator_command)
    command.extend(
        [
            "--samples",
            str(args.samples),
            "--digits-per-sample",
            str(args.digits_per_sample),
            "--seed",
            str(args.seed),
            "--output-dir",
            str(args.output_dir),
        ]
    )

    print(f"[{args.split}] running generator: {' '.join(command)}")

    run_kwargs: dict = {}
    if args.quiet_generator:
        run_kwargs = {
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.PIPE,
            "text": True,
        }

    result = subprocess.run(command, check=False, **run_kwargs)
    if result.returncode != 0:
        if args.quiet_generator and result.stderr:
            print(result.stderr.rstrip())
        raise subprocess.CalledProcessError(result.returncode, command)


def clean_output(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for path in output_dir.glob("*.webm"):
        path.unlink()
    manifest_path = output_dir / "manifest.csv"
    if manifest_path.exists():
        manifest_path.unlink()


def write_manifest(output_dir: Path) -> Path:
    video_paths = sorted(output_dir.glob("*.webm"))
    if not video_paths:
        raise RuntimeError(f"no .webm files found in {output_dir}")

    manifest_path = output_dir / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["path", "label", "d1", "d2", "d3", "num_bytes"],
        )
        writer.writeheader()

        for path in video_paths:
            label = parse_label_from_filename(path.name)
            writer.writerow(
                {
                    "path": str(path.resolve()),
                    "label": label,
                    "d1": int(label[0]),
                    "d2": int(label[1]),
                    "d3": int(label[2]),
                    "num_bytes": path.stat().st_size,
                }
            )

    return manifest_path


def main() -> None:
    args = parse_args()
    if args.samples <= 0:
        raise ValueError("--samples must be > 0")
    if args.digits_per_sample != 3:
        raise ValueError("this pipeline expects exactly 3 digits per sample")

    if args.clean:
        clean_output(args.output_dir)
    else:
        args.output_dir.mkdir(parents=True, exist_ok=True)

    run_generator(args)

    manifest_path = write_manifest(args.output_dir)
    rows = sum(1 for _ in args.output_dir.glob("*.webm"))

    print(f"[{args.split}] wrote {rows} samples and {manifest_path}")


if __name__ == "__main__":
    main()
