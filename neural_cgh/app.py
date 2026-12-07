"""Offline Interactive Classroom Demo for Real-Time Neural CGH (zero external dependencies)."""

from __future__ import annotations

import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")

import argparse
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import sys
import threading
import time
from typing import Any, Dict
import webbrowser

import matplotlib
matplotlib.use("Agg")
import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.classical import gerchberg_saxton, layer_based_aadpm
from src.model import MiniTensorHolo, make_int8_eval_model, model_size_kb
from src.optics import OpticalConfig, compute_psnr, propagate_asm, reconstruct_phase_hologram
from src.scenes import SCENE_REGISTRY, compute_midpoint_ground_truth, get_scene


def tensor_to_b64_png(arr: np.ndarray, cmap_name: str = "inferno", scale_percentile: float | None = 99.5) -> str:
    """Color-map a 2D numpy float array into a base64-encoded PNG data URI."""
    data = arr.astype(np.float32)
    if scale_percentile is not None:
        vmax = float(np.percentile(data, scale_percentile))
        data = np.clip(data / max(vmax, 1e-6), 0.0, 1.0)
    else:
        data = np.clip(data, 0.0, 1.0)

    if cmap_name == "gray":
        rgb = np.stack([data, data, data], axis=-1)
    else:
        rgb = matplotlib.colormaps[cmap_name](data)[..., :3]

    img = Image.fromarray((rgb * 255.0).astype(np.uint8), mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


class HologramEngine:
    """Thread-safe CGH synthesis & optical refocusing engine for the live UI."""

    def __init__(self, ckpt_path: Path) -> None:
        self.cfg = OpticalConfig()
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        self.fp32 = MiniTensorHolo(num_blocks=ckpt["num_blocks"], channels=ckpt["channels"])
        self.fp32.load_state_dict(ckpt["state_dict"])
        self.fp32.eval()
        self.int8, self.int8_kb = make_int8_eval_model(self.fp32)
        self.fp32_kb = model_size_kb(self.fp32, bits=32)

        self._lock = threading.Lock()
        self._cache: Dict[str, Any] = {}

    def synthesize(
        self,
        scene: str = "adh",
        method: str = "cnn_fp32",
        resolution: int = 256,
        gs_iters: int = 40,
        focus_mm: float = 2.0,
        use_4f: bool = True,
    ) -> Dict[str, Any]:
        resolution = int(resolution)
        if resolution not in (128, 256, 512):
            resolution = 256
        focus_mm = float(np.clip(focus_mm, 1.0, 5.5))
        gs_iters = int(np.clip(gs_iters, 5, 100))

        with self._lock, torch.no_grad():
            amp, depth = get_scene(scene, size=resolution)
            # Warm ASM transfer function outside timed block so comparisons are clean
            _ = propagate_asm(torch.complex(amp, torch.zeros_like(amp)), self.cfg.z_mid, self.cfg)
            _ = propagate_asm(torch.complex(amp, torch.zeros_like(amp)), -self.cfg.z_mid, self.cfg)

            t0 = time.perf_counter()
            if method == "cnn_fp32":
                phase_slm = self.fp32.predict_phase(amp, depth, self.cfg)
                mem_kb = self.fp32_kb
            elif method == "cnn_int8":
                phase_slm = self.int8.predict_phase(amp, depth, self.cfg)
                mem_kb = self.int8_kb
            elif method == "layer_aadpm":
                phase_slm = layer_based_aadpm(amp, depth, self.cfg, num_layers=3)
                mem_kb = 0.0
            elif method == "gs":
                phase_slm = gerchberg_saxton(amp, depth, self.cfg, num_iters=gs_iters, num_layers=3)
                mem_kb = 0.0
            else:
                raise ValueError(f"Unknown method: {method}")
            synth_ms = (time.perf_counter() - t0) * 1000.0

            # Optical reconstruction at requested focus distance
            t1 = time.perf_counter()
            recon = reconstruct_phase_hologram(phase_slm, focus_mm * 1e-3, self.cfg, use_4f_pupil=bool(use_4f))
            recon_ms = (time.perf_counter() - t1) * 1000.0

            # Focal-stack PSNR across Near / Mid / Far planes
            u_mid_gt, z_list, _, _ = compute_midpoint_ground_truth(amp, depth, self.cfg, num_layers=3)
            psnrs = []
            for z_l in z_list:
                gt_amp = propagate_asm(u_mid_gt, z_l - self.cfg.z_mid, self.cfg, pupil_ratio=self.cfg.pupil_ratio).abs()
                pred_l = reconstruct_phase_hologram(phase_slm, z_l, self.cfg, use_4f_pupil=True)
                psnrs.append(compute_psnr(pred_l, gt_amp))
            psnr_db = float(sum(psnrs) / len(psnrs))

            self._cache = {
                "scene": scene,
                "method": method,
                "resolution": resolution,
                "phase_slm": phase_slm,
            }

            return {
                "ok": True,
                "scene": scene,
                "scene_label": SCENE_REGISTRY[scene][0],
                "method": method,
                "resolution": resolution,
                "focus_mm": round(focus_mm, 2),
                "synth_ms": round(synth_ms, 2),
                "recon_ms": round(recon_ms, 2),
                "psnr_db": round(psnr_db, 2),
                "model_kb": round(mem_kb, 1),
                "input_amp": tensor_to_b64_png(amp[0, 0].numpy(), cmap_name="gray", scale_percentile=None),
                "input_depth": tensor_to_b64_png(depth[0, 0].numpy(), cmap_name="viridis", scale_percentile=None),
                "phase_slm": tensor_to_b64_png(phase_slm[0, 0].numpy() / (2.0 * np.pi), cmap_name="twilight", scale_percentile=None),
                "recon": tensor_to_b64_png(recon[0, 0].numpy(), cmap_name="inferno", scale_percentile=99.6),
            }

    def refocus(self, focus_mm: float = 2.0, use_4f: bool = True) -> Dict[str, Any]:
        """Refocus the cached phase-only SLM pattern to any depth plane without re-synthesizing."""
        focus_mm = float(np.clip(focus_mm, 1.0, 5.5))
        with self._lock, torch.no_grad():
            if "phase_slm" not in self._cache:
                return self.synthesize(focus_mm=focus_mm, use_4f=use_4f)

            phase_slm = self._cache["phase_slm"]
            t0 = time.perf_counter()
            recon = reconstruct_phase_hologram(phase_slm, focus_mm * 1e-3, self.cfg, use_4f_pupil=bool(use_4f))
            recon_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "ok": True,
                "focus_mm": round(focus_mm, 2),
                "recon_ms": round(recon_ms, 2),
                "recon": tensor_to_b64_png(recon[0, 0].numpy(), cmap_name="inferno", scale_percentile=99.6),
            }


def make_handler(engine: HologramEngine, html_bytes: bytes):
    class DemoHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, payload: Dict[str, Any], status: int = 200) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
            else:
                self._send_json({"ok": False, "error": "Not found"}, status=404)

        def do_POST(self) -> None:
            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                data = json.loads(raw.decode("utf-8"))
                if self.path == "/api/synthesize":
                    res = engine.synthesize(
                        scene=data.get("scene", "adh"),
                        method=data.get("method", "cnn_fp32"),
                        resolution=int(data.get("resolution", 256)),
                        gs_iters=int(data.get("gs_iters", 40)),
                        focus_mm=float(data.get("focus_mm", 2.0)),
                        use_4f=bool(data.get("use_4f", True)),
                    )
                    self._send_json(res)
                elif self.path == "/api/refocus":
                    res = engine.refocus(
                        focus_mm=float(data.get("focus_mm", 2.0)),
                        use_4f=bool(data.get("use_4f", True)),
                    )
                    self._send_json(res)
                else:
                    self._send_json({"ok": False, "error": "Unknown endpoint"}, status=404)
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, status=500)

    return DemoHandler


def run_self_test(ckpt_path: Path) -> None:
    """Verify all scenes, synthesis methods, and live optical refocusing in-process."""
    eng = HologramEngine(ckpt_path)
    for scene in SCENE_REGISTRY:
        for method in ("cnn_fp32", "cnn_int8", "layer_aadpm", "gs"):
            out = eng.synthesize(scene=scene, method=method, resolution=256, gs_iters=20, focus_mm=2.0)
            assert out["ok"] and out["recon"].startswith("data:image/png;base64,")
            assert out["synth_ms"] > 0 and out["psnr_db"] > 10.0
            print(f"TEST PASS synthesize scene={scene:7s} method={method:11s} -> {out['synth_ms']:6.2f} ms | PSNR={out['psnr_db']:.2f} dB")

    for z_mm in (2.0, 3.0, 4.0):
        ref = eng.refocus(focus_mm=z_mm)
        assert ref["ok"] and ref["recon"].startswith("data:image/png;base64,")
        print(f"TEST PASS refocus z={z_mm:.1f} mm -> {ref['recon_ms']:.2f} ms")
    print("ALL DEMO SELF-TESTS PASSED")


def main() -> None:
    parser = argparse.ArgumentParser(description="Live classroom demo server for Neural CGH.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--ckpt", type=Path, default=ROOT / "checkpoints" / "mini_tensorholo.pt")
    parser.add_argument("--self-test", action="store_true", help="Run API verification without starting HTTP server.")
    parser.add_argument("--no-browser", action="store_true", help="Do not automatically open the web browser on launch.")
    args = parser.parse_args()

    if args.self_test:
        run_self_test(args.ckpt)
        return

    print("Loading MiniTensorHolo (FP32 + INT8)...", flush=True)
    html_bytes = (ROOT / "web" / "index.html").read_bytes()
    engine = HologramEngine(args.ckpt)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine, html_bytes))
    url = f"http://{args.host}:{args.port}"
    print("=" * 60, flush=True)
    print("  PoliMi Neural CGH Simulator is running!", flush=True)
    print(f"  URL:  {url}", flush=True)
    print("  Stop: Press Ctrl+C in this terminal", flush=True)
    print("=" * 60, flush=True)
    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")
        server.server_close()


if __name__ == "__main__":
    main()
