from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import Dataset

PAD_TOKEN_ID = 256
VOCAB_SIZE = 257
DIGIT_COUNT = 3
WEBM_NAME_RE = re.compile(
    r"^sample_(?P<index>\d+)_(?P<label>\d{3})_1fps_1s_0001kbps\.webm$"
)


@dataclass(frozen=True)
class ManifestRow:
    path: Path
    label: str
    digits: tuple[int, int, int]
    num_bytes: int


def parse_label_from_filename(filename: str) -> str:
    match = WEBM_NAME_RE.match(filename)
    if not match:
        raise ValueError(f"unexpected video filename format: {filename}")
    return match.group("label")


def tokenize_bytes(
    raw_bytes: bytes,
    max_bytes: int,
    pad_token_id: int = PAD_TOKEN_ID,
) -> tuple[torch.Tensor, torch.Tensor]:
    if max_bytes <= 0:
        raise ValueError("max_bytes must be > 0")

    input_ids = torch.full((max_bytes,), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((max_bytes,), dtype=torch.bool)

    effective_len = min(len(raw_bytes), max_bytes)
    if effective_len > 0:
        input_ids[:effective_len] = torch.tensor(
            list(raw_bytes[:effective_len]), dtype=torch.long
        )
        attention_mask[:effective_len] = True

    return input_ids, attention_mask


def load_manifest(manifest_path: Path) -> list[ManifestRow]:
    manifest_path = manifest_path.resolve()
    rows: list[ManifestRow] = []

    with manifest_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {"path", "label", "d1", "d2", "d3", "num_bytes"}
        missing = required.difference(reader.fieldnames or set())
        if missing:
            missing_fmt = ", ".join(sorted(missing))
            raise ValueError(
                f"manifest {manifest_path} missing required columns: {missing_fmt}"
            )

        for row in reader:
            raw_path = row["path"]
            path = Path(raw_path)
            if not path.is_absolute():
                path = (manifest_path.parent / path).resolve()

            label = row["label"]
            digits = (int(row["d1"]), int(row["d2"]), int(row["d3"]))
            if label != "".join(str(d) for d in digits):
                raise ValueError(
                    f"manifest row has label/digit mismatch: label={label}, digits={digits}"
                )
            if any(d < 0 or d > 9 for d in digits):
                raise ValueError(f"manifest row has out-of-range digit: {digits}")

            rows.append(
                ManifestRow(
                    path=path,
                    label=label,
                    digits=digits,
                    num_bytes=int(row["num_bytes"]),
                )
            )

    if not rows:
        raise ValueError(f"manifest {manifest_path} has no rows")

    return rows


class WebmByteDataset(Dataset):
    def __init__(self, manifest_path: str | Path, max_bytes: int = 2048):
        self.max_bytes = max_bytes
        self.rows = load_manifest(Path(manifest_path))

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        row = self.rows[index]
        raw_bytes = row.path.read_bytes()
        input_ids, attention_mask = tokenize_bytes(raw_bytes, self.max_bytes)
        targets = torch.tensor(row.digits, dtype=torch.long)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "targets": targets,
            "path": str(row.path),
            "label": row.label,
            "num_bytes": row.num_bytes,
        }
