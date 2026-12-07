"""Reproducible benchmark & figure generator for Real-Time Neural CGH (PoliMi ADH)."""

from __future__ import annotations

import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")

import sys
import time
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.classical import gerchberg_saxton, layer_based_aadpm
from src.model import MiniTensorHolo, make_int8_eval_model, model_size_kb
from src.optics import OpticalConfig, compute_psnr, propagate_asm, reconstruct_phase_hologram
from src.scenes import SCENE_REGISTRY, compute_midpoint_ground_truth, get_scene


NAVY = "#102C53"
BLUE = "#1B4F91"
CYAN = "#0BA4FF"
GREEN = "#198754"
RED = "#D64545"
AMBER = "#D97706"
DARK = "#1A2332"
MUTED = "#5A6B80"


def time_fn(fn, warmup: int = 1, repeats: int = 3) -> float:
    """Return median elapsed time in milliseconds."""
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times))


def eval_focal_psnr(phase_slm: torch.Tensor, amp: torch.Tensor, depth: torch.Tensor, cfg: OpticalConfig) -> float:
    with torch.no_grad():
        u_mid_gt, z_list, _, _ = compute_midpoint_ground_truth(amp, depth, cfg, num_layers=3)
        vals = []
        for z_l in z_list:
            gt_amp = propagate_asm(u_mid_gt, z_l - cfg.z_mid, cfg, pupil_ratio=cfg.pupil_ratio).abs()
            pred = reconstruct_phase_hologram(phase_slm, z_l, cfg, use_4f_pupil=True)
            vals.append(compute_psnr(pred, gt_amp))
        return float(sum(vals) / len(vals))


def load_models(ckpt_path: Path):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    fp32 = MiniTensorHolo(num_blocks=ckpt["num_blocks"], channels=ckpt["channels"])
    fp32.load_state_dict(ckpt["state_dict"])
    fp32.eval()
    int8, int8_kb = make_int8_eval_model(fp32)
    fp32_kb = model_size_kb(fp32, bits=32)
    return fp32, int8, fp32_kb, int8_kb


def run_benchmarks() -> None:
    cfg = OpticalConfig()
    ckpt_path = ROOT / "checkpoints" / "mini_tensorholo.pt"
    fp32_model, int8_model, fp32_kb, int8_kb = load_models(ckpt_path)

    res_dir = ROOT / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    # 1. Runtime scaling benchmark on Apple Silicon CPU
    sizes = [128, 256, 512, 1024]
    timings: Dict[str, List[float]] = {
        "GS (50 iters)": [],
        "GS (20 iters)": [],
        "Layer AA-DPM": [],
        "Mini-TensorHolo": [],
    }

    with torch.no_grad():
        for sz in sizes:
            amp, depth = get_scene("adh", size=sz)
            reps = 1 if sz >= 1024 else 3
            warm = 0 if sz >= 1024 else 1

            # Pre-warm ASM cache cleanly outside timed section
            _ = propagate_asm(torch.complex(amp, torch.zeros_like(amp)), cfg.z_mid, cfg)
            _ = propagate_asm(torch.complex(amp, torch.zeros_like(amp)), -cfg.z_mid, cfg)

            timings["GS (50 iters)"].append(
                time_fn(lambda: gerchberg_saxton(amp, depth, cfg, num_iters=50), warmup=warm, repeats=reps)
            )
            timings["GS (20 iters)"].append(
                time_fn(lambda: gerchberg_saxton(amp, depth, cfg, num_iters=20), warmup=warm, repeats=reps)
            )
            timings["Layer AA-DPM"].append(
                time_fn(lambda: layer_based_aadpm(amp, depth, cfg), warmup=1, repeats=max(3, reps))
            )
            timings["Mini-TensorHolo"].append(
                time_fn(lambda: fp32_model.predict_phase(amp, depth, cfg), warmup=1, repeats=max(3, reps))
            )

    print("=== RUNTIME BENCHMARK (Apple M2 CPU, median ms/frame) ===")
    print("| Resolution | Pixels (M) | GS 50 iters (ms) | GS 20 iters (ms) | Layer AA-DPM (ms) | Mini-TensorHolo FP32 (ms) | Speedup vs GS-50 |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for idx, sz in enumerate(sizes):
        gs50 = timings["GS (50 iters)"][idx]
        gs20 = timings["GS (20 iters)"][idx]
        lay = timings["Layer AA-DPM"][idx]
        cnn = timings["Mini-TensorHolo"][idx]
        print(
            f"| {sz}×{sz} | {sz*sz:,} | {gs50:.1f} | {gs20:.1f} | {lay:.1f} | {cnn:.1f} | {gs50 / max(cnn, 1e-6):.1f}× |"
        )

    # 2. Quality benchmark across showcase scenes at 256x256
    print("\n=== QUALITY & QUANTIZATION BENCHMARK (256x256, Focal-Stack PSNR in dB) ===")
    print("| Scene | GS 50 iters | Layer AA-DPM | Mini-TensorHolo FP32 | Mini-TensorHolo INT8 | INT8 Delta |")
    print("|---|---:|---:|---:|---:|---:|")
    scene_psnrs: Dict[str, Dict[str, float]] = {}
    with torch.no_grad():
        for s_key in SCENE_REGISTRY:
            amp, depth = get_scene(s_key, size=256)
            p_gs = eval_focal_psnr(gerchberg_saxton(amp, depth, cfg, num_iters=50), amp, depth, cfg)
            p_lay = eval_focal_psnr(layer_based_aadpm(amp, depth, cfg), amp, depth, cfg)
            p_fp32 = eval_focal_psnr(fp32_model.predict_phase(amp, depth, cfg), amp, depth, cfg)
            p_int8 = eval_focal_psnr(int8_model.predict_phase(amp, depth, cfg), amp, depth, cfg)
            scene_psnrs[s_key] = {"gs50": p_gs, "layer": p_lay, "fp32": p_fp32, "int8": p_int8}
            print(
                f"| {s_key} | {p_gs:.2f} dB | {p_lay:.2f} dB | {p_fp32:.2f} dB | {p_int8:.2f} dB | {p_int8 - p_fp32:+.2f} dB |"
            )
    print(f"\nModel footprint: FP32 = {fp32_kb:.1f} KB | INT8 = {int8_kb:.1f} KB ({fp32_kb / int8_kb:.2f}x reduction)")

    # 3. Generate Figures
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]

    with torch.no_grad():
        amp, depth = get_scene("adh", size=256)
        phi_gs = gerchberg_saxton(amp, depth, cfg, num_iters=50)
        phi_lay = layer_based_aadpm(amp, depth, cfg)
        phi_cnn = fp32_model.predict_phase(amp, depth, cfg)

        rec_gs_near = reconstruct_phase_hologram(phi_gs, cfg.z_near, cfg, use_4f_pupil=True)[0, 0].numpy()
        rec_lay_near = reconstruct_phase_hologram(phi_lay, cfg.z_near, cfg, use_4f_pupil=True)[0, 0].numpy()
        rec_cnn_near = reconstruct_phase_hologram(phi_cnn, cfg.z_near, cfg, use_4f_pupil=True)[0, 0].numpy()

        rec_cnn_mid = reconstruct_phase_hologram(phi_cnn, cfg.z_mid, cfg, use_4f_pupil=True)[0, 0].numpy()
        rec_cnn_far = reconstruct_phase_hologram(phi_cnn, cfg.z_far, cfg, use_4f_pupil=True)[0, 0].numpy()

    def norm_disp(arr: np.ndarray) -> np.ndarray:
        p99 = float(np.percentile(arr, 99.6))
        return np.clip(arr / max(p99, 1e-6), 0.0, 1.0)

    # Figure 1: Method comparison grid
    fig, axes = plt.subplots(2, 4, figsize=(13.2, 7.5), dpi=300)
    fig.patch.set_facecolor("white")
    t_gs256 = timings["GS (50 iters)"][1]
    t_lay256 = timings["Layer AA-DPM"][1]
    t_cnn256 = timings["Mini-TensorHolo"][1]
    sp = scene_psnrs["adh"]

    titles_top = [
        "Input Target Amplitude\n('A' near · 'D' mid · 'H' far)",
        f"GS (50 iters) Phase SLM\n{t_gs256:.1f} ms  |  50 loops",
        f"Layer AA-DPM Phase SLM\n{t_lay256:.1f} ms  |  3× ASM + Enc.",
        f"Mini-TensorHolo Phase SLM\n{t_cnn256:.1f} ms  |  1-Pass CNN ({fp32_kb:.0f} KB)",
    ]
    top_imgs = [
        (amp[0, 0].numpy(), "gray"),
        (phi_gs[0, 0].numpy() / (2 * np.pi), "twilight"),
        (phi_lay[0, 0].numpy() / (2 * np.pi), "twilight"),
        (phi_cnn[0, 0].numpy() / (2 * np.pi), "twilight"),
    ]
    titles_bot = [
        "Input Depth Map z\n(2.0 mm Near → 4.0 mm Far)",
        f"Optical Recon @ 2.0 mm\nPSNR: {sp['gs50']:.2f} dB",
        f"Optical Recon @ 2.0 mm\nPSNR: {sp['layer']:.2f} dB",
        f"Optical Recon @ 2.0 mm\nPSNR: {sp['fp32']:.2f} dB ({t_gs256 / max(t_cnn256, 1e-6):.1f}× faster)",
    ]
    depth_masked = np.ma.masked_where(amp[0, 0].numpy() <= 0.05, depth[0, 0].numpy())
    cmap_d = matplotlib.colormaps["viridis"].copy()
    cmap_d.set_bad(color="#050D19")

    bot_imgs = [
        (depth_masked, cmap_d),
        (norm_disp(rec_gs_near), "inferno"),
        (norm_disp(rec_lay_near), "inferno"),
        (norm_disp(rec_cnn_near), "inferno"),
    ]

    for col in range(4):
        ax_t = axes[0, col]
        ax_t.imshow(top_imgs[col][0], cmap=top_imgs[col][1], vmin=0, vmax=1)
        ax_t.set_title(titles_top[col], fontsize=9.8, fontweight="bold", color=NAVY, pad=6)
        ax_t.set_xticks([])
        ax_t.set_yticks([])

        ax_b = axes[1, col]
        b_vmin = -0.35 if col == 0 else 0.0
        ax_b.imshow(bot_imgs[col][0], cmap=bot_imgs[col][1], vmin=b_vmin, vmax=1.0)
        ax_b.set_title(titles_bot[col], fontsize=9.8, fontweight="bold", color=GREEN if col == 3 else BLUE, pad=6)
        ax_b.set_xticks([])
        ax_b.set_yticks([])

    fig.suptitle(
        "Classical Iterative CGH vs. Mini-TensorHolo Single-Pass Inference (256×256 Phase-Only SLM, 532 nm)",
        fontsize=12.5, fontweight="bold", color=NAVY, y=0.97,
    )
    fig.subplots_adjust(left=0.02, right=0.98, top=0.86, bottom=0.03, hspace=0.28, wspace=0.06)
    fig.savefig(res_dir / "comparison_grid.png", dpi=300)
    plt.close(fig)

    # Figure 2: Depth Refocusing from a single Mini-TensorHolo hologram
    fig, axes = plt.subplots(1, 4, figsize=(13.2, 3.8), dpi=300)
    fig.patch.set_facecolor("white")
    depth_masked = np.ma.masked_where(amp[0, 0].numpy() <= 0.05, depth[0, 0].numpy())
    cmap_d = matplotlib.colormaps["viridis"].copy()
    cmap_d.set_bad(color="#050D19")
    panels = [
        (depth_masked, cmap_d, "3D Scene Depth Planes\nA=2.0 mm · D=3.0 mm · H=4.0 mm"),
        (norm_disp(rec_cnn_near), "inferno", "Refocus @ z = 2.0 mm (Near)\n'A' in Focus · D, H Defocused"),
        (norm_disp(rec_cnn_mid), "inferno", "Refocus @ z = 3.0 mm (Mid)\n'D' in Focus · A, H Defocused"),
        (norm_disp(rec_cnn_far), "inferno", "Refocus @ z = 4.0 mm (Far)\n'H' in Focus · A, D Defocused"),
    ]
    for idx_p, (ax, (im, cmap, title)) in enumerate(zip(axes, panels)):
        ax.imshow(im, cmap=cmap, vmin=(-0.35 if idx_p == 0 else 0.0), vmax=1.0)
        ax.set_title(title, fontsize=9.8, fontweight="bold", color=NAVY, pad=6)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(
        "True 3D Wavefront Reconstruction: Optical Refocusing from One Single Mini-TensorHolo Phase Map",
        fontsize=12.0, fontweight="bold", color=NAVY, y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.91])
    fig.savefig(res_dir / "depth_refocusing.png", dpi=300)
    plt.close(fig)

    # Figure 3: Latency scaling + Memory footprint (FP32 vs INT8 vs 1 MB HPU SRAM)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=300)
    fig.patch.set_facecolor("white")

    px_counts = [s * s for s in sizes]
    styles = [
        ("GS (50 iters)", RED, "o", "-"),
        ("GS (20 iters)", AMBER, "s", "--"),
        ("Layer AA-DPM", BLUE, "^", "-."),
        ("Mini-TensorHolo", GREEN, "*", "-"),
    ]
    for key, col, mk, ls in styles:
        ax1.plot(px_counts, timings[key], color=col, marker=mk, linestyle=ls, linewidth=2.2, markersize=7, label=key)
    ax1.axhline(16.67, color=CYAN, linestyle=":", linewidth=1.8, label="60 fps Real-Time Budget (16.7 ms)")
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xticks(px_counts)
    ax1.set_xticklabels([f"{s}×{s}" for s in sizes], fontsize=8.8)
    ax1.set_xlabel("SLM Resolution (Pixels)", fontsize=10, fontweight="bold", color=NAVY)
    ax1.set_ylabel("Measured Runtime (ms/frame, log)", fontsize=10, fontweight="bold", color=NAVY)
    ax1.set_title("Measured Synthesis Latency (Apple M2 CPU)", fontsize=11, fontweight="bold", color=NAVY, pad=8)
    ax1.grid(True, which="major", color="#E2EAF2", linewidth=0.8)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(fontsize=8.2, frameon=True, facecolor="white", edgecolor="#CBD8E6")

    labels = ["Shi et al. (Nature '21)\n30-Layer FP32", "Mini-TensorHolo\n(Ours, FP32)", "Mini-TensorHolo\n(Ours, INT8)"]
    vals = [617.0, fp32_kb, int8_kb]
    cols = [MUTED, BLUE, GREEN]
    bars = ax2.bar(labels, vals, color=cols, width=0.52, edgecolor="white", linewidth=1.2)
    ax2.axhline(1024.0, color=RED, linestyle="--", linewidth=1.5, label="HPU On-Chip SRAM Ceiling (1,024 KB)")
    ax2.set_ylim(0, 1180)
    ax2.set_ylabel("Weight Footprint (KB)", fontsize=10, fontweight="bold", color=NAVY)
    ax2.set_title("Model Weights vs. HPU On-Chip SRAM Budget", fontsize=11, fontweight="bold", color=NAVY, pad=8)
    ax2.grid(True, axis="y", color="#E2EAF2", linewidth=0.8)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    for b, v in zip(bars, vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 22, f"{v:.1f} KB", ha="center", va="bottom",
                 fontsize=9.5, fontweight="bold", color=NAVY)
    ax2.legend(fontsize=8.5, loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD8E6")

    plt.tight_layout()
    fig.savefig(res_dir / "benchmark_latency_size.png", dpi=300)
    plt.close(fig)
    print(f"\nSaved figures in {res_dir}/: comparison_grid.png, depth_refocusing.png, benchmark_latency_size.png")


if __name__ == "__main__":
    run_benchmarks()
