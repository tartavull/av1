import argparse
import csv
from pathlib import Path

from av1seq.train import find_largest_num_bytes, resolve_auto_max_bytes, serialize_args


def test_serialize_args_converts_paths_to_strings() -> None:
    args = argparse.Namespace(
        train_manifest=Path("data/raw/train/manifest.csv"),
        val_manifest=Path("data/raw/val/manifest.csv"),
        out_dir=Path("runs/x"),
        max_bytes=64,
        batch_size=8,
    )

    serialized = serialize_args(args)

    assert isinstance(serialized["train_manifest"], str)
    assert isinstance(serialized["val_manifest"], str)
    assert isinstance(serialized["out_dir"], str)
    assert serialized["max_bytes"] == 64
    assert serialized["batch_size"] == 8


def test_find_largest_num_bytes_reads_all_manifests(tmp_path: Path) -> None:
    manifest_a = tmp_path / "a.csv"
    manifest_b = tmp_path / "b.csv"

    with manifest_a.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["path", "label", "d1", "d2", "d3", "num_bytes"],
        )
        writer.writeheader()
        writer.writerow(
            {
                "path": str(tmp_path / "a_123.webm"),
                "label": "123",
                "d1": 1,
                "d2": 2,
                "d3": 3,
                "num_bytes": 1400,
            }
        )

    largest_candidate = tmp_path / "b_987.webm"
    with manifest_b.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["path", "label", "d1", "d2", "d3", "num_bytes"],
        )
        writer.writeheader()
        writer.writerow(
            {
                "path": str(largest_candidate),
                "label": "987",
                "d1": 9,
                "d2": 8,
                "d3": 7,
                "num_bytes": 1521,
            }
        )

    largest_num_bytes, largest_path = find_largest_num_bytes([manifest_a, manifest_b])

    assert largest_num_bytes == 1521
    assert largest_path == largest_candidate.resolve()


def test_resolve_auto_max_bytes_cpu_uses_largest_plus_one() -> None:
    assert (
        resolve_auto_max_bytes(largest_num_bytes=1521, mla_latent_dim=32, device_type="cpu")
        == 1522
    )


def test_resolve_auto_max_bytes_mps_rounds_up_to_latent_multiple() -> None:
    assert (
        resolve_auto_max_bytes(largest_num_bytes=1540, mla_latent_dim=32, device_type="mps")
        == 1568
    )
