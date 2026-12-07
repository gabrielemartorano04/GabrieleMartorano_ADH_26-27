"""Procedural 3D RGB-D (grayscale amplitude + depth) test scenes and wave-optics GT."""

from __future__ import annotations

import os
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from .optics import OpticalConfig, propagate_asm


def _load_bold_font(px: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Supplemental/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, px)
            except Exception:
                pass
    return ImageFont.load_default()


def _render_char_mask(char: str, size: int, cx_frac: float, cy_frac: float, font_frac: float) -> np.ndarray:
    img = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(img)
    font = _load_bold_font(max(14, int(round(size * font_frac))))
    bbox = draw.textbbox((0, 0), char, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x = int(round(size * cx_frac - tw * 0.5 - bbox[0]))
    y = int(round(size * cy_frac - th * 0.5 - bbox[1]))
    draw.text((x, y), char, fill=255, font=font)
    return np.asarray(img, dtype=np.float32) / 255.0


def make_scene_adh(size: int = 256) -> Tuple[torch.Tensor, torch.Tensor]:
    """3D 'ADH' letters placed on three distinct depth planes: A (2.0 mm), D (3.0 mm), H (4.0 mm)."""
    amp = np.zeros((size, size), dtype=np.float32)
    depth = np.full((size, size), 0.5, dtype=np.float32)

    specs = [
        ("A", 0.27, 0.50, 0.30, 0.00, 0.98),  # Near  -> 2.0 mm
        ("D", 0.50, 0.50, 0.30, 0.50, 0.95),  # Mid   -> 3.0 mm
        ("H", 0.73, 0.50, 0.30, 1.00, 0.98),  # Far   -> 4.0 mm
    ]
    for ch, cx, cy, ffrac, dval, bright in specs:
        mask = _render_char_mask(ch, size, cx, cy, ffrac)
        fg = mask > 0.1
        amp[fg] = np.maximum(amp[fg], mask[fg] * bright)
        depth[fg] = dval

    # Crisp thin border frame at mid depth for visual reference
    yy, xx = np.mgrid[0:size, 0:size]
    pad = int(round(size * 0.14))
    thick = max(2, size // 128)
    outer = (xx >= pad) & (xx <= size - pad) & (yy >= pad) & (yy <= size - pad)
    inner = (xx >= pad + thick) & (xx <= size - pad - thick) & (yy >= pad + thick) & (yy <= size - pad - thick)
    frame = outer & (~inner)
    amp[frame] = 0.55
    depth[frame] = 0.50

    return (
        torch.from_numpy(amp)[None, None],
        torch.from_numpy(depth)[None, None],
    )


def make_scene_spheres(size: int = 256) -> Tuple[torch.Tensor, torch.Tensor]:
    """Two shaded 3D spheres at opposite focal extremes (Near 2.0 mm vs. Far 4.0 mm)."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / size
    amp = np.zeros((size, size), dtype=np.float32)
    depth = np.full((size, size), 0.5, dtype=np.float32)

    # Left sphere: shaded near plane (depth = 0.0 -> 2.0 mm)
    r1 = np.sqrt((xx - 0.34) ** 2 + (yy - 0.48) ** 2)
    m1 = r1 <= 0.14
    z1 = np.sqrt(np.clip(1.0 - (r1 / 0.14) ** 2, 0.0, 1.0))
    shade1 = 0.35 + 0.65 * np.clip(0.65 * z1 - 0.25 * (xx - 0.34) / 0.14 - 0.25 * (yy - 0.48) / 0.14, 0.0, 1.0)
    amp[m1] = shade1[m1]
    depth[m1] = 0.0

    # Right sphere + crisp ring: far plane (depth = 1.0 -> 4.0 mm)
    r2 = np.sqrt((xx - 0.67) ** 2 + (yy - 0.52) ** 2)
    m2 = r2 <= 0.12
    z2 = np.sqrt(np.clip(1.0 - (r2 / 0.12) ** 2, 0.0, 1.0))
    shade2 = 0.35 + 0.65 * np.clip(0.65 * z2 - 0.25 * (xx - 0.67) / 0.12 - 0.25 * (yy - 0.52) / 0.12, 0.0, 1.0)
    ring2 = (r2 >= 0.145) & (r2 <= 0.17)
    amp[m2] = shade2[m2]
    amp[ring2] = 0.90
    depth[m2 | ring2] = 1.0

    return (
        torch.from_numpy(amp)[None, None],
        torch.from_numpy(depth)[None, None],
    )


def make_scene_targets(size: int = 256) -> Tuple[torch.Tensor, torch.Tensor]:
    """Optical resolution targets at near (crosshair/rings) and far (vertical bars) planes."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / size
    amp = np.zeros((size, size), dtype=np.float32)
    depth = np.full((size, size), 0.5, dtype=np.float32)

    # Near target (left, 2.0 mm): concentric rings + crosshair
    rc = np.sqrt((xx - 0.33) ** 2 + (yy - 0.50) ** 2)
    rings = ((rc >= 0.04) & (rc <= 0.065)) | ((rc >= 0.095) & (rc <= 0.12)) | ((rc >= 0.145) & (rc <= 0.165))
    cross_v = (np.abs(xx - 0.33) <= 0.008) & (np.abs(yy - 0.50) <= 0.18)
    cross_h = (np.abs(yy - 0.50) <= 0.008) & (np.abs(xx - 0.33) <= 0.18)
    near_mask = rings | cross_v | cross_h
    amp[near_mask] = 0.95
    depth[near_mask] = 0.0

    # Far target (right, 4.0 mm): resolution bar group + fine ticks
    far_mask = np.zeros_like(amp, dtype=bool)
    for k in range(4):
        x0 = 0.55 + k * 0.055
        bar = (xx >= x0) & (xx <= x0 + 0.025) & (yy >= 0.33) & (yy <= 0.50)
        far_mask |= bar
    for k in range(5):
        y0 = 0.54 + k * 0.032
        bar_h = (yy >= y0) & (yy <= y0 + 0.014) & (xx >= 0.55) & (xx <= 0.77)
        far_mask |= bar_h

    amp[far_mask] = 0.92
    depth[far_mask] = 1.0

    return (
        torch.from_numpy(amp)[None, None],
        torch.from_numpy(depth)[None, None],
    )


SCENE_REGISTRY: Dict[str, Tuple[str, callable]] = {
    "adh": ("3D 'ADH' Letters (Near / Mid / Far)", make_scene_adh),
    "spheres": ("Dual-Depth Shaded Spheres", make_scene_spheres),
    "targets": ("Optical Resolution Targets", make_scene_targets),
}


def get_scene(name: str, size: int = 256) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build one of the named showcase 3D scenes at resolution (size x size)."""
    if name not in SCENE_REGISTRY:
        raise KeyError(f"Unknown scene '{name}'. Available: {list(SCENE_REGISTRY.keys())}")
    return SCENE_REGISTRY[name][1](size=size)


def make_random_training_batch(
    batch_size: int,
    size: int = 128,
    device: torch.device | str = "cpu",
    rng: np.random.Generator | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate diverse occlusion-aware synthetic RGB-D scenes for self-supervised wave training."""
    if rng is None:
        rng = np.random.default_rng()

    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / size
    amps = np.zeros((batch_size, 1, size, size), dtype=np.float32)
    depths = np.full((batch_size, 1, size, size), 0.5, dtype=np.float32)

    depth_levels = [0.0, 0.5, 1.0]
    margin = 0.16

    for b in range(batch_size):
        # Mix deterministic letter/target structure occasionally + random geometric primitives
        a = np.zeros((size, size), dtype=np.float32)
        d = np.full((size, size), 0.5, dtype=np.float32)
        z_buf = np.full((size, size), 2.0, dtype=np.float32)  # painter's depth (smaller = nearer)

        n_objs = int(rng.integers(4, 9))
        for _ in range(n_objs):
            cx = float(rng.uniform(margin + 0.06, 1.0 - margin - 0.06))
            cy = float(rng.uniform(margin + 0.06, 1.0 - margin - 0.06))
            d_val = float(rng.choice(depth_levels))
            bright = float(rng.uniform(0.55, 1.0))
            kind = int(rng.integers(0, 4))

            if kind == 0:  # Shaded disk
                rad = float(rng.uniform(0.055, 0.13))
                r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
                m = r <= rad
                val = bright * (0.45 + 0.55 * np.sqrt(np.clip(1.0 - (r / rad) ** 2, 0.0, 1.0)))
            elif kind == 1:  # Ring
                rad = float(rng.uniform(0.06, 0.13))
                w = float(rng.uniform(0.015, 0.03))
                r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
                m = (r >= max(0.01, rad - w)) & (r <= rad)
                val = np.full_like(xx, bright)
            elif kind == 2:  # Rectangle / Bar
                hw = float(rng.uniform(0.02, 0.10))
                hh = float(rng.uniform(0.02, 0.10))
                m = (np.abs(xx - cx) <= hw) & (np.abs(yy - cy) <= hh)
                val = np.full_like(xx, bright)
            else:  # Random letter
                ch = chr(int(rng.integers(ord("A"), ord("Z") + 1)))
                lm = _render_char_mask(ch, size, cx, cy, float(rng.uniform(0.18, 0.28)))
                m = lm > 0.15
                val = lm * bright

            update = m & (d_val <= z_buf)
            a[update] = val[update]
            d[update] = d_val
            z_buf[update] = d_val

        amps[b, 0] = a
        depths[b, 0] = d

    return (
        torch.from_numpy(amps).to(device),
        torch.from_numpy(depths).to(device),
    )


def build_layer_targets(
    amp: torch.Tensor,
    depth_norm: torch.Tensor,
    cfg: OpticalConfig,
    num_layers: int = 3,
) -> Tuple[List[float], List[torch.Tensor], List[torch.Tensor]]:
    """Split an amplitude+depth tensor into discrete depth layers for wave propagation & focal-stack loss."""
    depths = np.linspace(0.0, 1.0, num_layers)
    half_step = 0.5 / max(1, num_layers - 1) if num_layers > 1 else 1.0

    z_list: List[float] = []
    amp_list: List[torch.Tensor] = []
    mask_list: List[torch.Tensor] = []

    fg = amp > 0.02
    for idx, d0 in enumerate(depths):
        z_l = float(cfg.depth_to_z(float(d0)))
        if num_layers == 1:
            in_bin = fg
        elif idx == 0:
            in_bin = fg & (depth_norm <= d0 + half_step)
        elif idx == num_layers - 1:
            in_bin = fg & (depth_norm > d0 - half_step)
        else:
            in_bin = fg & (depth_norm > d0 - half_step) & (depth_norm <= d0 + half_step)

        m = in_bin.to(amp.dtype)
        z_list.append(z_l)
        amp_list.append(amp * m)
        mask_list.append(m)

    return z_list, amp_list, mask_list


def compute_midpoint_ground_truth(
    amp: torch.Tensor,
    depth_norm: torch.Tensor,
    cfg: OpticalConfig,
    num_layers: int = 3,
) -> Tuple[torch.Tensor, List[float], List[torch.Tensor], List[torch.Tensor]]:
    """Compute physical multi-plane wave-optics field at the midpoint plane z_mid."""
    z_list, amp_list, mask_list = build_layer_targets(amp, depth_norm, cfg, num_layers=num_layers)
    u_mid = torch.zeros_like(amp, dtype=torch.complex64)
    for z_l, a_l in zip(z_list, amp_list):
        if torch.any(a_l > 0):
            field_l = torch.complex(a_l, torch.zeros_like(a_l))
            u_mid = u_mid + propagate_asm(field_l, cfg.z_mid - z_l, cfg)

    # Normalize amplitude cleanly into [0, 1] per batch element for stable learning
    peak = u_mid.abs().amax(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
    u_mid = u_mid / peak
    return u_mid, z_list, amp_list, mask_list
