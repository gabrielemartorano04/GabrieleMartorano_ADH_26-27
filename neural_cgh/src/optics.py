"""Wave-optics Angular Spectrum propagation and SLM reconstruction helpers."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Tuple

import torch


@dataclass(frozen=True)
class OpticalConfig:
    """Physical parameters matching a 532 nm green laser & 6.4 um LC-SLM setup."""

    wavelength: float = 532e-9      # 532 nm laser illumination
    pixel_pitch: float = 6.4e-6     # 6.4 um SLM pixel pitch (Lecture 12 / Shi et al. 2021)
    z_near: float = 2.0e-3          # Nearest scene focal plane (2.0 mm)
    z_mid: float = 3.0e-3           # Midpoint complex hologram plane (3.0 mm)
    z_far: float = 4.0e-3           # Farthest scene focal plane (4.0 mm)
    pupil_ratio: float = 0.55       # 4f circular spatial filter radius vs. Nyquist frequency

    def depth_to_z(self, depth_norm: float | torch.Tensor) -> float | torch.Tensor:
        """Map normalized depth in [0, 1] linearly to physical distance [z_near, z_far]."""
        return self.z_near + depth_norm * (self.z_far - self.z_near)


_ASM_CACHE: Dict[Tuple[int, int, int, float, str], torch.Tensor] = {}
_PUPIL_CACHE: Dict[Tuple[int, int, float, str], torch.Tensor] = {}


def asm_transfer_function(
    height: int,
    width: int,
    z: float,
    cfg: OpticalConfig,
    device: torch.device,
) -> torch.Tensor:
    """Band-limited Angular Spectrum Method transfer function (Matsushima & Shimobaba 2009)."""
    z_key = int(round(z * 1e9))
    key = (height, width, z_key, round(cfg.pixel_pitch * 1e9, 3), str(device))
    cached = _ASM_CACHE.get(key)
    if cached is not None:
        return cached

    fx = torch.fft.fftfreq(width, d=cfg.pixel_pitch, device=device, dtype=torch.float32)
    fy = torch.fft.fftfreq(height, d=cfg.pixel_pitch, device=device, dtype=torch.float32)
    fy_grid, fx_grid = torch.meshgrid(fy, fx, indexing="ij")

    k = 2.0 * math.pi / cfg.wavelength
    inv_lambda_sq = 1.0 / (cfg.wavelength ** 2)
    f_sq = fx_grid * fx_grid + fy_grid * fy_grid
    propagating = f_sq < inv_lambda_sq

    # Band-limit to prevent circular aliasing for distance |z|
    lx = width * cfg.pixel_pitch
    ly = height * cfg.pixel_pitch
    abs_z = abs(z)
    if abs_z > 0.0:
        fx_lim = 1.0 / (cfg.wavelength * math.sqrt((2.0 * abs_z / lx) ** 2 + 1.0))
        fy_lim = 1.0 / (cfg.wavelength * math.sqrt((2.0 * abs_z / ly) ** 2 + 1.0))
        band_mask = (fx_grid.abs() <= fx_lim) & (fy_grid.abs() <= fy_lim) & propagating
    else:
        band_mask = propagating

    kz = 2.0 * math.pi * torch.sqrt(torch.clamp(inv_lambda_sq - f_sq, min=0.0))
    phase = kz * z
    H = torch.polar(band_mask.to(torch.float32), phase.to(torch.float32))
    # Keep cache bounded
    if len(_ASM_CACHE) > 256:
        _ASM_CACHE.clear()
    _ASM_CACHE[key] = H
    return H


def four_f_pupil_mask(
    height: int,
    width: int,
    pupil_ratio: float,
    device: torch.device,
) -> torch.Tensor:
    """Smooth raised-cosine 4f spatial filter removing double-phase checkerboard carrier."""
    key = (height, width, round(pupil_ratio, 4), str(device))
    cached = _PUPIL_CACHE.get(key)
    if cached is not None:
        return cached

    fx = torch.fft.fftfreq(width, d=1.0, device=device, dtype=torch.float32) * 2.0  # [-1, 1]
    fy = torch.fft.fftfreq(height, d=1.0, device=device, dtype=torch.float32) * 2.0
    fy_grid, fx_grid = torch.meshgrid(fy, fx, indexing="ij")
    rho = torch.sqrt(fx_grid * fx_grid + fy_grid * fy_grid)

    edge = 0.06
    r0 = max(0.05, pupil_ratio - edge * 0.5)
    r1 = min(1.4, pupil_ratio + edge * 0.5)
    t = torch.clamp((rho - r0) / (r1 - r0), 0.0, 1.0)
    mask = 0.5 * (1.0 + torch.cos(math.pi * t))

    if len(_PUPIL_CACHE) > 64:
        _PUPIL_CACHE.clear()
    _PUPIL_CACHE[key] = mask
    return mask


def propagate_asm(
    field: torch.Tensor,
    z: float,
    cfg: OpticalConfig,
    pupil_ratio: float | None = None,
) -> torch.Tensor:
    """Propagate a complex 2D wavefield by distance z via band-limited ASM."""
    if abs(z) < 1e-12 and pupil_ratio is None:
        return field

    orig_device = field.device
    work = field
    if orig_device.type == "mps":
        # Complex FFT ops on some MPS builds lack full support; run FFT cleanly on CPU.
        work = field.cpu()

    _, _, h, w = work.shape
    H = asm_transfer_function(h, w, z, cfg, work.device)
    if pupil_ratio is not None:
        H = H * four_f_pupil_mask(h, w, pupil_ratio, work.device)

    spec = torch.fft.fft2(work)
    out = torch.fft.ifft2(spec * H)
    if out.device != orig_device:
        out = out.to(orig_device)
    return out


def reconstruct_phase_hologram(
    phase_slm: torch.Tensor,
    z: float,
    cfg: OpticalConfig,
    use_4f_pupil: bool = True,
) -> torch.Tensor:
    """Simulate optical intensity amplitude |U(z)| from a phase-only SLM pattern exp(i * phi)."""
    slm_field = torch.polar(torch.ones_like(phase_slm), phase_slm)
    pupil = cfg.pupil_ratio if use_4f_pupil else None
    recon_field = propagate_asm(slm_field, z, cfg, pupil_ratio=pupil)
    return recon_field.abs()


def compute_psnr(
    pred_amp: torch.Tensor,
    target_amp: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> float:
    """Scale-invariant PSNR (dB) between reconstructed and target amplitudes."""
    with torch.no_grad():
        p = pred_amp.float()
        t = target_amp.float()
        if mask is not None:
            m = mask.float()
            denom = torch.clamp(m.sum(), min=1.0)
            # Align brightness scale inside evaluated region
            scale = (p * t * m).sum() / torch.clamp((p * p * m).sum(), min=1e-12)
            mse = ((p * scale - t) ** 2 * m).sum() / denom
        else:
            scale = (p * t).sum() / torch.clamp((p * p).sum(), min=1e-12)
            mse = torch.mean((p * scale - t) ** 2)
        mse_val = float(torch.clamp(mse, min=1e-10).item())
        return float(10.0 * math.log10(1.0 / mse_val))
