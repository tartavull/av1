import torch

from av1seq.model import ByteFormerConfig, ByteSequencePredictor


def test_model_forward_shape() -> None:
    config = ByteFormerConfig(
        max_bytes=32,
        embed_dim=32,
        num_heads=4,
        num_encoder_layers=2,
        num_decoder_layers=1,
        ffn_dim=64,
    )
    model = ByteSequencePredictor(config)

    input_ids = torch.randint(0, 255, (4, 32), dtype=torch.long)
    attention_mask = torch.ones((4, 32), dtype=torch.bool)

    logits = model(input_ids=input_ids, attention_mask=attention_mask)

    assert logits.shape == (4, 3, 10)
