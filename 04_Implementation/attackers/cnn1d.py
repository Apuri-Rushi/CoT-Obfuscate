"""Mask-aware 1D-CNN device-identification attacker (Milestone 2).

Architecture (approved audit, 2026-11-19):
    input (B, 4, L)  ->  input re-masked (padding forced to 0)
    Conv1d(4->32, k5)  ReLU  re-mask
    Conv1d(32->64, k5) ReLU  re-mask
    Conv1d(64->64, k3) ReLU  re-mask
    masked mean pool ++ masked max pool  -> 128
    Dropout(0.3) -> Linear(128->64) -> ReLU -> Linear(64->n_classes)
No BatchNorm (its statistics would include padded positions).

Padding handling: the input is multiplied by the mask, so values stored at padded positions can
never influence the output; activations at padded positions are zeroed after every block; the
mean pool divides by the number of real positions; the max pool ignores padded positions. An
all-empty window pools to zeros (such windows are excluded by the protocol anyway).
"""
from __future__ import annotations

import torch
from torch import nn


def masked_mean_max(h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """h (B, C, L), mask (B, L) bool -> (B, 2C): mean and max over real positions only."""
    m = mask.unsqueeze(1).to(h.dtype)
    count = m.sum(dim=2)                                         # (B, 1)
    mean = (h * m).sum(dim=2) / count.clamp(min=1.0)
    neg = torch.finfo(h.dtype).min
    mx = h.masked_fill(~mask.unsqueeze(1), neg).amax(dim=2)
    mx = torch.where(count > 0, mx, torch.zeros_like(mx))
    return torch.cat([mean, mx], dim=1)


class MaskedCNN1D(nn.Module):
    def __init__(self, n_classes: int, in_channels: int = 4, channels=(32, 64, 64),
                 kernels=(5, 5, 3), hidden: int = 64, dropout: float = 0.3):
        super().__init__()
        if len(channels) != len(kernels):
            raise ValueError("channels and kernels must have equal length")
        convs, c_in = [], in_channels
        for c_out, k in zip(channels, kernels):
            if k % 2 != 1:
                raise ValueError("kernel sizes must be odd ('same' padding)")
            convs.append(nn.Conv1d(c_in, c_out, k, padding=k // 2))
            c_in = c_out
        self.convs = nn.ModuleList(convs)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * c_in, hidden), nn.ReLU(),
                                  nn.Linear(hidden, n_classes))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        m = mask.unsqueeze(1).to(x.dtype)
        h = x * m
        for conv in self.convs:
            h = torch.relu(conv(h)) * m
        return self.head(masked_mean_max(h, mask))


def build_model(n_classes: int, cfg: dict) -> MaskedCNN1D:
    return MaskedCNN1D(n_classes, in_channels=cfg.get("in_channels", 4),
                       channels=tuple(cfg["channels"]), kernels=tuple(cfg["kernels"]),
                       hidden=cfg["hidden"], dropout=cfg["dropout"])


def n_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
