"""Classical CGH baselines (Gerchberg-Saxton, Layer-Based ASM) & AA-DPM encoding."""

from __future__ import annotations

import math
import torch
import torch.nn.functional as F

from .optics import OpticalConfig, propagate_asm
from .scenes import build_layer_targets, compute_midpoint_ground_truth


_AA_KERNEL = torch.tensor(
    [[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]], dtype=torch.float32
).view(1, 1, 3, 3) / 16.0


def double_phase_encode(complex_field: torch.Tensor, anti_alias: bool = True) -> torch.Tensor:
    """
    Differentiable Anti-Aliased Double-Phase Method (AA-DPM).

    Converts a smooth complex SLM field U(x, y) = A * exp(i * phi) into a single
    phase-only pattern phi_H in [0, 2*pi) with zero iterative loops (Lecture 12 Superpixel twin).
    """
    real = complex_field.real
    imag = complex_field.imag

    if anti_alias:
        k = _AA_KERNEL.to(device=real.device, dtype=real.dtype)
        real = F.conv2d(real, k, padding=1)
        imag = F.conv2d(imag, k, padding=1)

    amp = torch.sqrt(real * real + imag * imag + 1e-8)
    max_amp = amp.amax(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
    amp_norm = torch.clamp(amp / max_amp, 0.0, 0.995)

    eps = 1e-6
    safe_real = torch.where(real.abs() < eps, torch.where(real >= 0, eps, -eps), real)
    phi = torch.atan2(imag, safe_real)
    delta = torch.acos(amp_norm)

    theta_a = phi - delta
    theta_b = phi + delta

    _, _, h, w = real.shape
    yy = torch.arange(h, device=real.device).view(1, 1, h, 1)
    xx = torch.arange(w, device=real.device).view(1, 1, 1, w)
    checker = ((xx + yy) % 2) == 0

    phase = torch.where(checker, theta_a, theta_b)
    return torch.remainder(phase, 2.0 * math.pi)


def layer_based_aadpm(
    amp: torch.Tensor,
    depth_norm: torch.Tensor,
    cfg: OpticalConfig,
    num_layers: int = 3,
) -> torch.Tensor:
    """Analytical multi-plane Angular Spectrum CGH followed by single-shot AA-DPM encoding."""
    u_mid, _, _, _ = compute_midpoint_ground_truth(amp, depth_norm, cfg, num_layers=num_layers)
    u_slm = propagate_asm(u_mid, -cfg.z_mid, cfg)
    return double_phase_encode(u_slm, anti_alias=True)


def gerchberg_saxton(
    amp: torch.Tensor,
    depth_norm: torch.Tensor,
    cfg: OpticalConfig,
    num_iters: int = 30,
    num_layers: int = 3,
    seed: int = 42,
) -> torch.Tensor:
    """
    Multi-plane iterative Gerchberg-Saxton (GS) algorithm (Lecture 13).

    Loops `num_iters` times sequentially between SLM plane and object depth planes,
    enforcing target amplitudes at each plane while keeping SLM amplitude uniform.
    """
    z_list, amp_list, mask_list = build_layer_targets(amp, depth_norm, cfg, num_layers=num_layers)

    # Energy normalization across active object planes
    total_energy = sum(float((a * a).sum().item()) for a in amp_list)
    active_layers = [(z_l, a_l, m_l) for z_l, a_l, m_l in zip(z_list, amp_list, mask_list) if torch.any(a_l > 0)]
    if not active_layers or total_energy < 1e-10:
        return torch.zeros_like(amp)

    gen = torch.Generator(device="cpu").manual_seed(seed)
    phi_slm = (torch.rand(amp.shape, generator=gen, dtype=torch.float32) * 2.0 * math.pi).to(amp.device)

    for _ in range(max(1, int(num_iters))):
        u_slm = torch.polar(torch.ones_like(phi_slm), phi_slm)
        u_slm_next = torch.zeros_like(u_slm)

        for z_l, a_l, m_l in active_layers:
            u_obj = propagate_asm(u_slm, z_l, cfg)
            # Rescale reconstructed energy to match layer amplitude scale inside object support
            obj_scale = torch.sqrt(
                (a_l.pow(2).sum() + 1e-12) / (u_obj.abs().pow(2).mul(m_l).sum() + 1e-12)
            )
            constrained_amp = torch.where(m_l > 0.5, a_l / obj_scale, u_obj.abs())
            u_obj_new = torch.polar(constrained_amp, torch.angle(u_obj))
            u_slm_next = u_slm_next + propagate_asm(u_obj_new, -z_l, cfg)

        phi_slm = torch.angle(u_slm_next)

    return torch.remainder(phi_slm, 2.0 * math.pi)
