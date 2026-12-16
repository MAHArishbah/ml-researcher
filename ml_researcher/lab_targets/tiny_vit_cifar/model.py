"""Small Vision Transformer (TinyViT) baseline for 32x32 CIFAR-10 classification (~1.5M params).

Clean single-file pure-PyTorch ViT encoder (PatchEmbed + learnable CLS token + positional embedding +
Pre-LN Transformer encoder + classification head). Designed for fast, fair multi-seed CPU A/B
architecture experiments: nightly variants modify ONLY this file while train.py, dataset, seeds,
optimizer, and evaluation remain immutable.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F


@dataclass
class ViTConfig:
    """Architecture hyper-parameters for the Tiny ViT CIFAR-10 baseline (~1.5M params)."""

    image_size: int = 32
    patch_size: int = 4
    in_channels: int = 3
    num_classes: int = 10
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 192
    mlp_ratio: float = 3.0
    dropout: float = 0.05
    bias: bool = True


class PatchEmbed(nn.Module):
    """Split an image (B, C, H, W) into non-overlapping patches and project to n_embd."""

    def __init__(self, config: ViTConfig):
        super().__init__()
        assert config.image_size % config.patch_size == 0
        self.grid_size = config.image_size // config.patch_size
        self.num_patches = self.grid_size * self.grid_size
        self.proj = nn.Conv2d(
            config.in_channels,
            config.n_embd,
            kernel_size=config.patch_size,
            stride=config.patch_size,
            bias=config.bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)


class MultiHeadSelfAttention(nn.Module):
    """Bidirectional multi-head self-attention using PyTorch scaled_dot_product_attention."""

    def __init__(self, config: ViTConfig, layer_idx: int = 0):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.layer_idx = layer_idx
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head
        self.dropout = config.dropout
        self.qkv = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        self.proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.proj_drop = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, N, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, N, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, N, self.n_head, self.head_dim).transpose(1, 2)

        y = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False,
        )
        y = y.transpose(1, 2).contiguous().view(B, N, C)
        return self.proj_drop(self.proj(y))


class MLP(nn.Module):
    """Standard ViT GELU feed-forward block."""

    def __init__(self, config: ViTConfig, layer_idx: int = 0):
        super().__init__()
        self.layer_idx = layer_idx
        hidden = int(config.n_embd * config.mlp_ratio)
        self.fc1 = nn.Linear(config.n_embd, hidden, bias=config.bias)
        self.fc2 = nn.Linear(hidden, config.n_embd, bias=config.bias)
        self.drop = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.fc2(self.drop(F.gelu(self.fc1(x)))))


class TransformerBlock(nn.Module):
    """Pre-LN Transformer encoder block."""

    def __init__(self, config: ViTConfig, layer_idx: int = 0):
        super().__init__()
        self.layer_idx = layer_idx
        self.norm1 = nn.LayerNorm(config.n_embd)
        self.attn = MultiHeadSelfAttention(config, layer_idx=layer_idx)
        self.norm2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config, layer_idx=layer_idx)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class TinyViT(nn.Module):
    """Compact Vision Transformer for image classification."""

    def __init__(self, config: ViTConfig):
        super().__init__()
        self.config = config
        self.patch_embed = PatchEmbed(config)
        num_tokens = self.patch_embed.num_patches + 1
        self.cls_token = nn.Parameter(torch.zeros(1, 1, config.n_embd))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_tokens, config.n_embd))
        self.pos_drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(config, layer_idx=i) for i in range(config.n_layer)])
        self.norm = nn.LayerNorm(config.n_embd)
        self.head = nn.Linear(config.n_embd, config.num_classes)

        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.apply(self._init_weights)
        for name, p in self.named_parameters():
            if name.endswith("proj.weight") or name.endswith("fc2.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(
        self,
        x: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B = x.shape[0]
        tokens = self.patch_embed(x)
        cls = self.cls_token.expand(B, -1, -1)
        x = self.pos_drop(torch.cat((cls, tokens), dim=1) + self.pos_embed)
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        logits = self.head(x[:, 0])
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits, targets)
        return logits, loss
