from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
from torch import nn


@dataclass
class ByteFormerConfig:
    max_bytes: int = 2048
    vocab_size: int = 257
    pad_token_id: int = 256
    embed_dim: int = 192
    num_heads: int = 8
    num_encoder_layers: int = 8
    num_decoder_layers: int = 2
    ffn_dim: int = 768
    mla_latent_dim: int = 64
    dropout: float = 0.1
    num_positions: int = 3
    num_classes: int = 10

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "ByteFormerConfig":
        return cls(**data)


class DeepSeekMLALatentAttention(nn.Module):
    """MLA-style latent-token attention with O(seq_len * latent_tokens) complexity."""

    def __init__(self, embed_dim: int, num_heads: int, latent_tokens: int, dropout: float):
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads")
        if latent_tokens <= 0:
            raise ValueError("latent_tokens must be > 0")

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.latent_pool = nn.AdaptiveAvgPool1d(latent_tokens)
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape
        return x.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, _, seq_len, _ = x.shape
        return x.transpose(1, 2).contiguous().view(batch_size, seq_len, self.embed_dim)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        x_masked = x * attention_mask.unsqueeze(-1).to(dtype=x.dtype)

        # Compress sequence into latent tokens for K/V.
        latent = self.latent_pool(x_masked.transpose(1, 2)).transpose(1, 2)

        q = self._split_heads(self.q_proj(x))
        k = self._split_heads(self.k_proj(latent))
        v = self._split_heads(self.v_proj(latent))

        # [B, H, S, L]
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn_probs = torch.softmax(attn_scores, dim=-1)
        attn_probs = self.dropout(attn_probs)

        # [B, H, S, Dh]
        attended = torch.matmul(attn_probs, v)
        attended = self._merge_heads(attended)
        out = self.out_proj(attended)
        return self.dropout(out)


class DeepSeekMLABlock(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        ffn_dim: int,
        latent_tokens: int,
        dropout: float,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = DeepSeekMLALatentAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            latent_tokens=latent_tokens,
            dropout=dropout,
        )
        self.norm2 = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), attention_mask)
        x = x + self.ffn(self.norm2(x))
        return x * attention_mask.unsqueeze(-1).to(dtype=x.dtype)


class PositionHeadBlock(nn.Module):
    def __init__(self, embed_dim: int, ffn_dim: int, dropout: float):
        super().__init__()
        self.norm = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.mlp(self.norm(x))


class ByteSequencePredictor(nn.Module):
    def __init__(self, config: ByteFormerConfig):
        super().__init__()
        self.config = config

        self.token_embedding = nn.Embedding(
            num_embeddings=config.vocab_size,
            embedding_dim=config.embed_dim,
            padding_idx=config.pad_token_id,
        )
        self.position_embedding = nn.Embedding(config.max_bytes, config.embed_dim)

        self.encoder_layers = nn.ModuleList(
            [
                DeepSeekMLABlock(
                    embed_dim=config.embed_dim,
                    num_heads=config.num_heads,
                    ffn_dim=config.ffn_dim,
                    latent_tokens=config.mla_latent_dim,
                    dropout=config.dropout,
                )
                for _ in range(config.num_encoder_layers)
            ]
        )
        self.encoder_norm = nn.LayerNorm(config.embed_dim)

        # Per-position prediction head without quadratic cross-attention.
        self.position_queries = nn.Parameter(
            torch.randn(config.num_positions, config.embed_dim) * 0.02
        )
        self.head_blocks = nn.ModuleList(
            [
                PositionHeadBlock(
                    embed_dim=config.embed_dim,
                    ffn_dim=config.ffn_dim,
                    dropout=config.dropout,
                )
                for _ in range(config.num_decoder_layers)
            ]
        )
        self.classifier = nn.Linear(config.embed_dim, config.num_classes)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, time]")

        batch_size, seq_len = input_ids.shape
        if seq_len > self.config.max_bytes:
            raise ValueError(
                f"sequence length {seq_len} exceeds max_bytes {self.config.max_bytes}"
            )

        if attention_mask is None:
            attention_mask = input_ids.ne(self.config.pad_token_id)

        if attention_mask.shape != input_ids.shape:
            raise ValueError("attention_mask must have same shape as input_ids")

        position_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        x = self.token_embedding(input_ids) + self.position_embedding(position_ids)

        mask_bool = attention_mask.bool()
        for layer in self.encoder_layers:
            x = layer(x, mask_bool)
        memory = self.encoder_norm(x)

        memory_masked = memory * mask_bool.unsqueeze(-1).to(dtype=memory.dtype)
        denom = mask_bool.sum(dim=1, keepdim=True).clamp_min(1).to(dtype=memory.dtype)
        pooled = memory_masked.sum(dim=1) / denom

        queries = pooled.unsqueeze(1) + self.position_queries.unsqueeze(0)
        for block in self.head_blocks:
            queries = block(queries)

        logits = self.classifier(queries)
        return logits
