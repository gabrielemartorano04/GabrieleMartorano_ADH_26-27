"""Self-supervised wave-optics training script for MiniTensorHolo."""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.classical import double_phase_encode
from src.model import MiniTensorHolo, make_int8_eval_model, model_size_kb
from src.optics import OpticalConfig, compute_psnr, propagate_asm, reconstruct_phase_hologram
from src.scenes import (
    compute_midpoint_ground_truth,
    get_scene,
    make_random_training_batch,
)


def evaluate_focal_stack_psnr(
    model: MiniTensorHolo,
    scene_name: str,
    cfg: OpticalConfig,
    size: int = 256,
) -> float:
    """Measure average focal-stack PSNR (dB) across z_near, z_mid, z_far against wave-optics GT."""
    model.eval()
    with torch.no_grad():
        amp, depth = get_scene(scene_name, size=size)
        u_mid_gt, z_list, _, _ = compute_midpoint_ground_truth(amp, depth, cfg, num_layers=3)
        phase_slm = model.predict_phase(amp, depth, cfg)

        psnrs = []
        for z_l in z_list:
            gt_amp = propagate_asm(u_mid_gt, z_l - cfg.z_mid, cfg, pupil_ratio=cfg.pupil_ratio).abs()
            pred_amp = reconstruct_phase_hologram(phase_slm, z_l, cfg, use_4f_pupil=True)
            psnrs.append(compute_psnr(pred_amp, gt_amp))
        return float(sum(psnrs) / len(psnrs))


def train(
    steps: int = 350,
    batch_size: int = 8,
    size: int = 128,
    lr: float = 2e-3,
    out_path: Path = ROOT / "checkpoints" / "mini_tensorholo.pt",
    seed: int = 2026,
) -> None:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    cfg = OpticalConfig()
    device = torch.device("cpu")

    model = MiniTensorHolo(num_blocks=5, channels=24).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=1e-4)

    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        model.train()
        amp, depth = make_random_training_batch(batch_size, size=size, device=device, rng=rng)
        with torch.no_grad():
            u_mid_gt, z_list, _, _ = compute_midpoint_ground_truth(amp, depth, cfg, num_layers=3)

        u_mid_pred = model(amp, depth)

        # 1. Complex midpoint wavefield loss (direct physics imitation)
        loss_mid = F.l1_loss(u_mid_pred.real, u_mid_gt.real) + F.l1_loss(u_mid_pred.imag, u_mid_gt.imag)

        # 2. End-to-end focal-stack intensity loss through AA-DPM + 4f optical reconstruction
        u_slm_pred = propagate_asm(u_mid_pred, -cfg.z_mid, cfg)
        phase_slm = double_phase_encode(u_slm_pred, anti_alias=True)

        loss_fs = torch.tensor(0.0, device=device)
        for z_l in z_list:
            with torch.no_grad():
                gt_amp = propagate_asm(u_mid_gt, z_l - cfg.z_mid, cfg, pupil_ratio=cfg.pupil_ratio).abs()
            pred_amp = reconstruct_phase_hologram(phase_slm, z_l, cfg, use_4f_pupil=True)
            # Energy-matched amplitude L1 loss
            scale = (gt_amp * pred_amp).sum(dim=(-2, -1), keepdim=True) / (
                pred_amp.pow(2).sum(dim=(-2, -1), keepdim=True) + 1e-8
            )
            loss_fs = loss_fs + F.l1_loss(pred_amp * scale, gt_amp)
        loss_fs = loss_fs / len(z_list)

        loss = loss_mid + 0.6 * loss_fs
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if step == 1 or step % 50 == 0 or step == steps:
            psnr_adh = evaluate_focal_stack_psnr(model, "adh", cfg, size=256)
            psnr_sph = evaluate_focal_stack_psnr(model, "spheres", cfg, size=256)
            elapsed = time.perf_counter() - t0
            print(
                f"Step {step:3d}/{steps} | loss={loss.item():.4f} "
                f"(mid={loss_mid.item():.4f}, fs={loss_fs.item():.4f}) | "
                f"256px PSNR: ADH={psnr_adh:.2f} dB, Spheres={psnr_sph:.2f} dB | {elapsed:.1f}s"
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "num_blocks": model.num_blocks,
            "channels": model.channels,
            "steps": steps,
            "seed": seed,
        },
        out_path,
    )

    int8_model, int8_kb = make_int8_eval_model(model)
    fp32_kb = model_size_kb(model, bits=32)
    psnr_adh_32 = evaluate_focal_stack_psnr(model, "adh", cfg, size=256)
    psnr_adh_8 = evaluate_focal_stack_psnr(int8_model, "adh", cfg, size=256)
    psnr_sph_32 = evaluate_focal_stack_psnr(model, "spheres", cfg, size=256)
    psnr_sph_8 = evaluate_focal_stack_psnr(int8_model, "spheres", cfg, size=256)

    print(f"\nSaved checkpoint -> {out_path} ({os.path.getsize(out_path) / 1024:.1f} KB on disk)")
    print(f"Weights footprint: FP32 = {fp32_kb:.1f} KB | INT8 = {int8_kb:.1f} KB ({fp32_kb / int8_kb:.2f}x smaller)")
    print(f"Final 256px ADH PSNR:     FP32 = {psnr_adh_32:.2f} dB | INT8 = {psnr_adh_8:.2f} dB")
    print(f"Final 256px Spheres PSNR: FP32 = {psnr_sph_32:.2f} dB | INT8 = {psnr_sph_8:.2f} dB")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MiniTensorHolo residual CGH CNN.")
    parser.add_argument("--steps", type=int, default=350)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--out", type=Path, default=ROOT / "checkpoints" / "mini_tensorholo.pt")
    args = parser.parse_args()
    train(steps=args.steps, batch_size=args.batch_size, size=args.size, lr=args.lr, out_path=args.out)


if __name__ == "__main__":
    main()
