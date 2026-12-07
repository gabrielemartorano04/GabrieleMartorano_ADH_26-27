"""Minimal, reproducible real-time neural CGH toolkit (PoliMi ADH 2026/27)."""

from .optics import OpticalConfig, propagate_asm, reconstruct_phase_hologram, compute_psnr
from .scenes import (
    SCENE_REGISTRY,
    get_scene,
    make_scene_adh,
    make_scene_spheres,
    make_scene_targets,
    make_random_training_batch,
    compute_midpoint_ground_truth,
)
from .classical import double_phase_encode, layer_based_aadpm, gerchberg_saxton
from .model import (
    MiniTensorHolo,
    ResidualBlock,
    quantize_model_int8,
    make_int8_eval_model,
    model_size_kb,
)

__all__ = [
    "OpticalConfig",
    "propagate_asm",
    "reconstruct_phase_hologram",
    "compute_psnr",
    "SCENE_REGISTRY",
    "get_scene",
    "make_scene_adh",
    "make_scene_spheres",
    "make_scene_targets",
    "make_random_training_batch",
    "compute_midpoint_ground_truth",
    "double_phase_encode",
    "layer_based_aadpm",
    "gerchberg_saxton",
    "MiniTensorHolo",
    "ResidualBlock",
    "quantize_model_int8",
    "make_int8_eval_model",
    "model_size_kb",
]
