# Real-Time Neural Computer-Generated Holography (CGH)

**Politecnico di Milano — Analog & Digital Holography (A.Y. 2026/27)**  
*Author: Gabriele Martorano* · [Presentation Slides (`Final presentation.pptx`)](./slides/Final%20presentation.pptx)

A clean, reproducible PyTorch mini-project accompanying the final seminar *"Real-Time CGH: Deep Learning and Hardware Acceleration"*. It implements physical wave-optics diffraction, classical CGH algorithms, a compact Tensor-Holography-inspired residual CNN (`MiniTensorHolo`) with **per-channel INT8 weight quantization**, and an **offline interactive simulator** built for live classroom demonstration.

---

## Project Architecture

```text
GabrieleMartorano_ADH_26-27/
├── app.py                   # Offline HTTP classroom demo server + --self-test
├── benchmark.py             # Reproducible CPU runtime, PSNR & SRAM footprint benchmarks
├── requirements.txt         # PyTorch, NumPy, Matplotlib, Pillow
├── slides/
│   └── Final presentation.pptx
├── checkpoints/
│   └── mini_tensorholo.pt   # Pretrained 206.9 KB FP32 checkpoint (~53.5 KB in INT8)
├── results/
│   ├── comparison_grid.png
│   ├── depth_refocusing.png
│   └── benchmark_latency_size.png
├── web/
│   └── index.html           # Zero-CDN local web UI with live focal-plane slider
└── src/
    ├── optics.py            # Band-limited Angular Spectrum Method (ASM) & 4f pupil model
    ├── scenes.py            # Procedural 3D RGB-D scenes & multi-plane ground truth
    ├── classical.py         # Multi-plane Gerchberg-Saxton (GS), Layer ASM & AA-DPM
    ├── model.py             # MiniTensorHolo CNN (O(M)) + INT8 symmetric quantization
    └── train.py             # Self-supervised wave-optics & focal-stack training loop
```

---

## Core Concepts Implemented

1. **Wave-Optics Engine (`src/optics.py`):** Band-limited Angular Spectrum propagation ($\lambda = 532\text{ nm}$, pixel pitch $p = 6.4\ \mu\text{m}$, depth range $z \in [2.0, 4.0]\text{ mm}$) with a smooth 4f circular Fourier spatial filter simulating optical double-phase reconstruction.
2. **Classical Bottleneck (`src/classical.py`):**
   - **Multi-plane Gerchberg-Saxton (GS):** Sequential $O(I \cdot L \cdot M \log M)$ iterative loop producing high-frequency speckle noise when initialized with random phase.
   - **Layer-Based ASM + AA-DPM:** Non-iterative multi-plane propagation followed by checkerboard **Anti-Aliased Double-Phase Encoding** (analogous to spatial pixel binning / superpixels).
3. **Single-Pass Neural Synthesis + INT8 SRAM Fit (`src/model.py`, `src/train.py`):**
   - **MiniTensorHolo:** 5 residual $3\times3$ conv blocks (`24` channels, zero pooling, **206.9 KB** in FP32) trained end-to-end with a complex midpoint loss + differentiable focal-stack intensity loss.
   - **Hardware-Aware Quantization:** Per-output-channel symmetric `INT8` weights shrink the model to **53.5 KB** (**3.86× smaller**) with **< 0.1 dB** PSNR change—fitting effortlessly inside a 1 MB on-chip HPU SRAM scratchpad.

---

## Measured Results (Apple M2 CPU)

### Visual Comparison & Optical Depth Refocusing (`256 × 256` Phase-Only SLM)

![Classical vs Mini-TensorHolo Comparison](./results/comparison_grid.png)

![True 3D Wavefront Depth Refocusing](./results/depth_refocusing.png)

### Latency Scaling & Weight Footprint

![Latency Scaling & SRAM Footprint](./results/benchmark_latency_size.png)

**Synthesis Runtime (Apple M2 8-core CPU, median ms/frame):**

| Resolution | Pixels | GS 50 iters (ms) | GS 20 iters (ms) | Layer AA-DPM (ms) | Mini-TensorHolo FP32 (ms) | Speedup vs GS-50 |
|---|---:|---:|---:|---:|---:|---:|
| 128×128 | 16,384 | 107.7 | 43.0 | 0.9 | 8.9 | 12.1× |
| 256×256 | 65,536 | 321.9 | 131.8 | 3.1 | 102.1 | 3.2× |
| 512×512 | 262,144 | 995.7 | 385.6 | 9.3 | 514.5 | 1.9× |
| 1024×1024 | 1,048,576 | 4894.5 | 1953.7 | 56.2 | 1556.0 | 3.1× |

**Focal-Stack Quality & INT8 Quantization (`256 × 256`, 3-plane optical PSNR):**

| Scene | GS 50 iters | Layer AA-DPM | Mini-TensorHolo FP32 (206.9 KB) | Mini-TensorHolo INT8 (53.5 KB) | INT8 Delta |
|---|---:|---:|---:|---:|---:|
| `adh` (3D Letters) | 15.02 dB | 23.25 dB | **30.84 dB** | **30.86 dB** | +0.02 dB |
| `spheres` (Dual Spheres) | 15.46 dB | 21.98 dB | **33.94 dB** | **33.84 dB** | -0.10 dB |
| `targets` (Opt. Targets) | 15.46 dB | 22.42 dB | **31.48 dB** | **31.48 dB** | -0.00 dB |

> Notice why hardware acceleration matters: even on a 1 MP ($1024\times1024$) frame on desktop CPU, a naive loop already exceeds **4.8 seconds/frame**. Moving the `53.5 KB` INT8 network onto a dedicated GPU/NPU or sub-1 W HPU ASIC with on-chip SRAM brings latency below the 16.6 ms (60 Hz) real-time budget.

---

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Launch offline interactive classroom demo (http://127.0.0.1:8000)
python app.py

# 2. Run benchmarks and regenerate plots in results/
python benchmark.py

# 3. (Optional) Re-train MiniTensorHolo from scratch (~2.5 min on CPU)
python src/train.py --steps 350 --batch-size 8 --size 128
```

---

## Classroom Live Demo Guide (30-Second Walkthrough)

During the presentation, switch to the browser tab at `http://127.0.0.1:8000` (works completely offline):

1. Select **3D "ADH" Letters** + **Gerchberg-Saxton (40 iters)** → show the noisy random phase pattern and speckle reconstruction.
2. Switch to **Mini-TensorHolo CNN (FP32)** → show the instant jump in PSNR (`~31 dB`) and zero-speckle clarity.
3. Switch to **Mini-TensorHolo CNN (INT8 Quant.)** → show weights shrinking from `206.9 KB` to **`53.5 KB`** with virtually identical PSNR.
4. Drag the **Live Optical Refocus Plane** slider (`2.0 mm` → `3.0 mm` → `4.0 mm`) → without re-running CGH, `A`, `D`, and `H` come into focus one depth plane at a time (`~1–2 ms` per ASM propagation step).

---

## References

- L. Shi, B. Li, C. Kim, P. Kellnhofer, and W. Matusik, *"Towards real-time photorealistic 3D holography with deep neural networks"*, **Nature** 591, 234–239 (2021).
- L. Shi, B. Li, and W. Matusik, *"End-to-end learning of 3D phase-only holograms for holographic display"*, **Light: Science & Applications** 11, 247 (2022).
- Y. Peng, S. Choi, N. Padmanaban, and G. Wetzstein, *"Neural holography with camera-in-the-loop training"*, **ACM Trans. Graph. (SIGGRAPH Asia)** 39(6) (2020).
- K. Matsushima and T. Shimobaba, *"Band-limited angular spectrum method for numerical simulation of free-space propagation in far and near fields"*, **Optics Express** 17(22) (2009).
