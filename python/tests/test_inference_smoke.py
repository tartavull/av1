from pathlib import Path

import torch

from av1seq.model import ByteFormerConfig, ByteSequencePredictor
from av1seq.predict import predict_file


def test_predict_smoke(tmp_path: Path) -> None:
    config = ByteFormerConfig(
        max_bytes=16,
        embed_dim=16,
        num_heads=4,
        num_encoder_layers=1,
        num_decoder_layers=1,
        ffn_dim=32,
    )
    model = ByteSequencePredictor(config)

    checkpoint_path = tmp_path / "model.pt"
    torch.save(
        {
            "model_state": model.state_dict(),
            "model_config": config.to_dict(),
            "train_args": {},
            "epoch": 0,
        },
        checkpoint_path,
    )

    input_path = tmp_path / "sample_0001_897_1fps_1s_0001kbps.webm"
    input_path.write_bytes(bytes([1, 2, 3, 4, 5]))

    prediction = predict_file(checkpoint_path, input_path, device_name="cpu")

    assert len(prediction["predicted_digits"]) == 3
    assert len(prediction["confidence"]) == 3
    assert len(prediction["predicted_sequence"]) == 3
