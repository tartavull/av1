import csv
from pathlib import Path

import torch

from av1seq.dataset import (
    PAD_TOKEN_ID,
    WebmByteDataset,
    parse_label_from_filename,
    tokenize_bytes,
)


def test_parse_label_from_filename() -> None:
    label = parse_label_from_filename("sample_0042_897_1fps_1s_0001kbps.webm")
    assert label == "897"


def test_tokenize_bytes_pad_and_truncate() -> None:
    input_ids, attention_mask = tokenize_bytes(bytes([1, 2, 3]), max_bytes=5)
    assert input_ids.tolist() == [1, 2, 3, PAD_TOKEN_ID, PAD_TOKEN_ID]
    assert attention_mask.tolist() == [True, True, True, False, False]

    long_ids, long_mask = tokenize_bytes(bytes(range(10)), max_bytes=4)
    assert long_ids.tolist() == [0, 1, 2, 3]
    assert long_mask.tolist() == [True, True, True, True]


def test_dataset_reads_manifest(tmp_path: Path) -> None:
    video_path = tmp_path / "sample_0001_123_1fps_1s_0001kbps.webm"
    video_path.write_bytes(bytes([9, 8, 7, 6]))

    manifest_path = tmp_path / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["path", "label", "d1", "d2", "d3", "num_bytes"],
        )
        writer.writeheader()
        writer.writerow(
            {
                "path": str(video_path),
                "label": "123",
                "d1": 1,
                "d2": 2,
                "d3": 3,
                "num_bytes": 4,
            }
        )

    dataset = WebmByteDataset(manifest_path, max_bytes=6)
    sample = dataset[0]

    assert sample["input_ids"].shape == (6,)
    assert sample["attention_mask"].tolist() == [True, True, True, True, False, False]
    assert torch.equal(sample["targets"], torch.tensor([1, 2, 3]))
    assert sample["label"] == "123"
