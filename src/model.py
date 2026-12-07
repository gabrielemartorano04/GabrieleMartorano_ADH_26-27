"""Lightweight Residual CNN (MiniTensorHolo) + INT8 symmetric weight quantization."""

from __future__ import annotations

import copy
from typing import Dict, Tuple

import torch
import torch.nn as nn

from .classical import double_phase_encode
from .optics import OpticalConfig, propagate_asm


class ResidualBlock(nn.Module):
    """Two-layer 3x3 residual block preserving spatial resolution (zero pooling)."""

    def __init__(self, channels: int = 24) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=True)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=True)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.conv1(x))
        out = self.conv2(out)
        return self.relu(x + out)


class MiniTensorHolo(nn.Module):
    """
    Compact Tensor-Holography-inspired Residual CNN (Shi et al., Nature 2021).

    Input:  [B, 2, H, W] -> target amplitude + normalized depth map in [0, 1]
    Output: [B, 2, H, W] -> complex midpoint field (Re, Im) at plane z_mid
    """

    def __init__(self, num_blocks: int = 5, channels: int = 24) -> None:
        super().__init__()
        self.num_blocks = num_blocks
        self.channels = channels

        self.head = nn.Sequential(
            nn.Conv2d(2, channels, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.ModuleList([ResidualBlock(channels) for _ in range(num_blocks)])
        self.tail = nn.Conv2d(channels, 2, kernel_size=3, padding=1, bias=True)

        # Near-zero tail init so initial network sits close to midpoint target amplitude
        nn.init.normal_(self.tail.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.tail.bias)

    def forward(self, amp: torch.Tensor, depth_norm: torch.Tensor) -> torch.Tensor:
        """Predict complex midpoint wavefield U_mid of shape [B, 1, H, W] (torch.complex64)."""
        x = torch.cat([amp, depth_norm], dim=1)
        feat = self.head(x)
        for blk in self.blocks:
            feat = blk(feat)
        delta = self.tail(feat)
        re = amp + delta[:, 0:1]
        im = delta[:, 1:2]
        return torch.complex(re, im)

    def predict_phase(
        self,
        amp: torch.Tensor,
        depth_norm: torch.Tensor,
        cfg: OpticalConfig,
    ) -> torch.Tensor:
        """Single-pass O(M) synthesis: CNN -> 1 ASM back-prop (-z_mid) -> AA-DPM."""
        u_mid = self.forward(amp, depth_norm)
        u_slm = propagate_asm(u_mid, -cfg.z_mid, cfg)
        return double_phase_encode(u_slm, anti_alias=True)


def model_size_kb(model: nn.Module, bits: int = 32) -> float:
    """Compute exact parameter footprint in KB (1024 B) at FP32 (32-bit) or INT8 (8-bit + per-channel scales)."""
    if bits == 32:
        total_bytes = sum(p.numel() * 4 for p in model.parameters())
        return total_bytes / 1024.0
    if bits == 8:
        total_bytes = 0
        for name, p in model.named_parameters():
            if "weight" in name and p.ndim >= 2:
                # 1 byte per weight + 1 float32 scale per output channel
                total_bytes += p.numel() * 1 + p.shape[0] * 4
            else:
                # Keep small biases in FP32
                total_bytes += p.numel() * 4
        return total_bytes / 1024.0
    raise ValueError(f"Unsupported bitwidth: {bits}")


def quantize_model_int8(
    model: nn.Module,
) -> Tuple[Dict[str, Tuple[torch.Tensor, torch.Tensor | None]], float]:
    """Per-output-channel symmetric INT8 weight quantization simulating edge HPU/SRAM storage."""
    payload: Dict[str, Tuple[torch.Tensor, torch.Tensor | None]] = {}
    total_bytes = 0

    with torch.no_grad():
        for name, p in model.state_dict().items():
            if "weight" in name and p.ndim >= 2:
                flat = p.view(p.shape[0], -1)
                max_abs = flat.abs().amax(dim=1).clamp(min=1e-8)
                scale = max_abs / 127.0
                q = torch.round(flat / scale.unsqueeze(1)).clamp(-127, 127).to(torch.int8).view_as(p)
                payload[name] = (q.cpu(), scale.cpu())
                total_bytes += q.numel() * 1 + scale.numel() * 4
            else:
                t = p.detach().cpu().clone()
                payload[name] = (t, None)
                total_bytes += t.numel() * 4

    return payload, total_bytes / 1024.0


def make_int8_eval_model(model: MiniTensorHolo) -> Tuple[MiniTensorHolo, float]:
    """Return a copy of `model` populated with exact dequantized INT8 weights + quantized size in KB."""
    q_payload, size_kb = quantize_model_int8(model)
    eval_model = copy.deepcopy(model)
    deq_state = {}
    for name, (tensor, scale) in q_payload.items():
        if scale is not None:
            view_shape = [tensor.shape[0]] + [1] * (tensor.ndim - 1)
            deq_state[name] = tensor.float() * scale.view(*view_shape)
        else:
            deq_state[name] = tensor.float()
    eval_model.load_state_dict(deq_state)
    eval_model.eval()
    return eval_model, size_kb
