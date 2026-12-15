# 🌈 Real-Time Neural Holography (CGH) (A.Y. 2026-2027)


[![Portfolio](https://img.shields.io/badge/Portfolio-gabrielemartorano04.github.io-d95d16?style=flat-square)](https://gabrielemartorano04.github.io/)
[![Edge AI](https://img.shields.io/badge/Edge_AI-PyTorch_INT8_%28~53_KB%29-111318?style=flat-square)](#)
[![Domain](https://img.shields.io/badge/Domain-Neural_Holography_%28CGH%29-262a34?style=flat-square)](#)
[![Program](https://img.shields.io/badge/Program-Smart_Wearables-3f4654?style=flat-square)](#)

> **Course:** Analog and Digital Holography (A.Y. 2026–2027) · **Program:** Smart Wearable Technologies (Politecnico di Milano × EssilorLuxottica) · **Author:** [Gabriele Martorano](https://github.com/gabrielemartorano04) · **Deliverable:** [Final presentation.pptx](./Final%20presentation.pptx)

This repository contains the final seminar presentation and a reproducible PyTorch companion project for the **Analog and Digital Holography** course, exploring how Deep Learning and Hardware-Aware Quantization overcome the computational bottleneck of real-time **Computer-Generated Holography (CGH)**.

It bridges physical wave-optics diffraction (Angular Spectrum propagation, phase-only LC-SLM constraints, and 4f spatial filtering) with a lightweight single-pass Residual CNN (`MiniTensorHolo`) quantized to **INT8** and paired with an **offline interactive web simulator** for live optical refocusing.

* **University:** Politecnico di Milano — Department of Electronics, Information and Bioengineering (DEIB)
* **Course:** Analog and Digital Holography
* **Professor:** Paolo Pozzi
* **Author:** [Gabriele Martorano](https://github.com/gabrielemartorano04)

---

## 🎯 Project Overview

Classical CGH algorithms struggle to scale toward gigapixel Augmented Reality (AR) displays at 60 fps because iterative phase retrieval requires sequential FFT loops. This project pairs the theoretical analysis in [`Final presentation.pptx`](./Final%20presentation.pptx) with clean, runnable code inside `neural_cgh/` divided into three core areas:

1. **Physical Wave-Optics Simulator:** Band-limited Angular Spectrum propagation ($\lambda = 532\text{ nm}$, pixel pitch $p = 6.4\ \mu\text{m}$, depth range $z \in [2.0, 4.0]\text{ mm}$) and a 4f circular Fourier filter simulating real phase-only LC-SLM reconstruction.
2. **Classical vs. Neural CGH:** Direct comparison between multi-plane iterative **Gerchberg-Saxton (GS)**, analytical **Layer-Based ASM + AA-DPM**, and single-pass **Mini-TensorHolo** inference trained end-to-end with a differentiable focal-stack loss.
3. **Hardware-Aware Quantization & Live Demo:** Per-channel symmetric **INT8** weight quantization compressing weights to **53.5 KB** (fitting inside a 1 MB on-chip HPU SRAM scratchpad), plus a zero-dependency local web interface to inspect phase maps and refocus in real time.

---

## 🛠️ Tech Stack & Optical Setup

| Category | Technology / Parameter |
| :--- | :--- |
| **Optical Wavelength ($\lambda$)** | $532\text{ nm}$ (coherent green illumination) |
| **SLM Pixel Pitch ($p$)** | $6.4\ \mu\text{m}$ Phase-Only LC-SLM (3D depth range: $2.0\text{–}4.0\text{ mm}$) |
| **Propagation Model** | Band-Limited Angular Spectrum Method (ASM) + 4f Spatial Filter |
| **Deep Learning Stack** | Python 3.10+, PyTorch, NumPy, Matplotlib, Pillow |
| **Neural Architecture** | `MiniTensorHolo` (5 residual $3\times3$ blocks, 24 channels, zero pooling) |
| **Hardware Compression** | Per-channel symmetric `INT8` weights (`206.9 KB` → `53.5 KB`) |
| **Interactive Simulator** | Built-in Python `ThreadingHTTPServer` + pure HTML/CSS/JS (100% offline) |

---

## 📂 Repository Structure

The presentation deck sits cleanly at the repository root, while the complete PyTorch codebase, pretrained weights, benchmarks, and web app live inside `neural_cgh/`.

```text
GabrieleMartorano_ADH_26-27/
├── Final presentation.pptx          ← Final seminar slides (PoliMi)
├── README.md
└── neural_cgh/
    ├── app.py                       ← Local web server + browser launcher (+ --self-test)
    ├── benchmark.py                 ← Reproducible CPU runtime, PSNR & SRAM benchmarks
    ├── requirements.txt             ← Project Python dependencies
    ├── checkpoints/
    │   └── mini_tensorholo.pt       ← Pretrained checkpoint (206.9 KB FP32 / 53.5 KB INT8)
    ├── results/
    │   ├── comparison_grid.png      ← GS vs. Layer AA-DPM vs. Mini-TensorHolo visual grid
    │   ├── depth_refocusing.png     ← 3D optical refocusing from one phase hologram
    │   └── benchmark_latency_size.png
    ├── web/
    │   └── index.html               ← Offline frontend with live focal-plane slider
    └── src/
        ├── optics.py                ← Band-limited ASM propagation & 4f optical recon
        ├── scenes.py                ← Procedural 3D RGB-D scenes & multi-plane GT
        ├── classical.py             ← Gerchberg-Saxton, Layer ASM & AA-DPM encoding
        ├── model.py                 ← MiniTensorHolo CNN & INT8 quantization helpers
        └── train.py                 ← Self-supervised wave + focal-stack training script
```

---

## 🧠 How It Works (Algorithms & Pipeline)

The local simulator reproduces the complete pipeline from a 3D depth-layered scene to a simulated optical camera view:

* 🔄 **Gerchberg-Saxton (Iterative):** Sequential $O(I \cdot L \cdot M \log M)$ FFT/IFFT loop between SLM and object planes. Starting from random phase produces heavy high-frequency speckle (`~15 dB` PSNR).
* ⚡ **Layer-Based ASM + AA-DPM:** Non-iterative multi-plane propagation encoded via checkerboard **Anti-Aliased Double-Phase Method** (analogous to spatial superpixels / pixel binning), trading edge ringing (`~22–23 dB`) for speed.
* 🧠 **Mini-TensorHolo CNN (`FP32` / `INT8`):** Predicts a smooth complex midpoint field ($z = 3.0\text{ mm}$) in a single $O(M)$ convolutional pass, runs one ASM back-propagation to the SLM, and encodes via AA-DPM—achieving `30.8–33.9 dB` with zero speckle.
* 🔬 **4f Spatial Filter:** Removes the high-frequency double-phase checkerboard carrier in Fourier space. Toggling it off in the web UI immediately exposes the raw carrier grating.

```text
3D RGB-D Scene (A, z)
  │
  ├─► Mini-TensorHolo Res-CNN (5 blocks, 24ch, INT8 = 53.5 KB)
  │        │
  │        ▼
  │   Smooth Complex Field U_mid (z = 3.0 mm)
  │        │
  │        ▼  1× Inv. ASM (-3.0 mm) + AA-DPM Checkerboard
  │
  └─► Phase-Only SLM Pattern φ_H ∈ [0, 2π)
           │
           ▼  Live Refocus Slider (ASM @ z_focus + 4f Pupil, ~1–2 ms)
      Simulated Camera View (Near 2.0 mm / Mid 3.0 mm / Far 4.0 mm)
```

---

## 🏆 Key Results & Benchmarks

### Visual Quality & True 3D Wavefront Refocusing (`256 × 256` Phase-Only SLM)

![Classical vs Mini-TensorHolo Comparison](./neural_cgh/results/comparison_grid.png)

![True 3D Wavefront Depth Refocusing](./neural_cgh/results/depth_refocusing.png)

### Latency Scaling & Weight Footprint (Apple M2 8-Core CPU)

![Latency Scaling & SRAM Footprint](./neural_cgh/results/benchmark_latency_size.png)

| Resolution | Pixels | GS 50 iters (ms) | GS 20 iters (ms) | Layer AA-DPM (ms) | Mini-TensorHolo FP32 (ms) | Speedup vs GS-50 |
|---|---:|---:|---:|---:|---:|---:|
| 128×128 | 16,384 | 107.7 | 43.0 | 0.9 | 8.9 | 12.1× |
| 256×256 | 65,536 | 321.9 | 131.8 | 3.1 | 102.1 | 3.2× |
| 512×512 | 262,144 | 995.7 | 385.6 | 9.3 | 514.5 | 1.9× |
| 1024×1024 | 1,048,576 | 4894.5 | 1953.7 | 56.2 | 1556.0 | 3.1× |

**Focal-Stack Quality & INT8 Quantization (`256 × 256`, 3-plane optical PSNR):**

| Scene | GS 50 iters | Layer AA-DPM | Mini-TensorHolo FP32 (`206.9 KB`) | Mini-TensorHolo INT8 (`53.5 KB`) | INT8 Delta |
|---|---:|---:|---:|---:|---:|
| `adh` (3D Letters) | 15.02 dB | 23.25 dB | **30.84 dB** | **30.86 dB** | +0.02 dB |
| `spheres` (Dual Spheres) | 15.46 dB | 21.98 dB | **33.94 dB** | **33.84 dB** | -0.10 dB |
| `targets` (Opt. Targets) | 15.46 dB | 22.42 dB | **31.48 dB** | **31.48 dB** | -0.00 dB |

> **Hardware Insight:** At `1024×1024`, even on a modern laptop CPU, 50 iterations of GS take **4.89 s/frame**. Moving the quantized **53.5 KB** `INT8` network onto on-chip HPU SRAM eliminates off-chip DRAM bottlenecks and brings synthesis within the real-time 60 fps (`16.6 ms`) budget.

---

## 🚀 Getting Started (Setup)

Follow these steps once to set up the Python environment on your machine.

### 1. Check Python version

Python **3.10 – 3.12** is recommended (`torch` wheels install cleanly on Apple Silicon, Linux, and Windows).

```bash
python3 --version
```

### 2. Clone the repository and open the code folder

```bash
git clone https://github.com/gabrielemartorano04/GabrieleMartorano_ADH_26-27.git
cd GabrieleMartorano_ADH_26-27
```

### 3. Create a virtual environment (Recommended)

```bash
# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate

# Windows (PowerShell)
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r neural_cgh/requirements.txt
```

---

## 💻 Usage (Opening the Interactive Web App)

### Launch the Local Website

From inside the repository root (with `.venv` activated):

```bash
python neural_cgh/app.py
```

Or using the virtual environment interpreter directly (even without activating `.venv` first):

```bash
.venv/bin/python neural_cgh/app.py
```

**What happens when you run it:**
1. The script loads the pretrained `MiniTensorHolo` checkpoint (`FP32` + `INT8`) into memory *(~1.3 s normally; the very first launch after installing PyTorch on macOS may take 5–15 seconds while Gatekeeper verifies native libraries)*.
2. Your terminal displays:
   ```text
   ============================================================
     PoliMi Neural CGH Simulator is running!
     URL:  http://127.0.0.1:8000
     Stop: Press Ctrl+C in this terminal
   ============================================================
   ```
3. Your default browser **opens automatically** at `http://127.0.0.1:8000` (if it does not, open that URL manually).
4. **The terminal stays running** because it acts as your local web server—keep it open while using the site, and press `Ctrl+C` when finished.

*Useful flags:*
- `python neural_cgh/app.py --port 8080` → run on a different port if `8000` is busy.
- `python neural_cgh/app.py --no-browser` → start the server without opening a new browser tab.

---

### Interactive Classroom Walkthrough (30 Seconds)

1. Choose **3D "ADH" Letters** + **Gerchberg-Saxton (`40` iters)** → observe random phase noise and heavy speckle (`~15 dB`).
2. Switch **CGH Algorithm** to **Mini-TensorHolo CNN (FP32)** → observe speckle-free reconstruction (`~30.8 dB`) in one single pass.
3. Switch to **Mini-TensorHolo CNN (INT8 Quant.)** → weights shrink from **`206.9 KB`** to **`53.5 KB`** with virtually identical image quality.
4. Drag the **Live Optical Refocus Plane** slider between **`2.0 mm`**, **`3.0 mm`**, and **`4.0 mm`** → from **one single hologram**, `A`, `D`, and `H` snap into focus individually (`~1–2 ms` per ASM propagation).
5. Uncheck **4f Spatial Filter** briefly → immediately reveals the underlying checkerboard carrier produced by Double-Phase Encoding.

---

### Running Benchmarks & Training (Optional)

```bash
# Re-run all speed/PSNR benchmarks and regenerate plots in neural_cgh/results/
python neural_cgh/benchmark.py

# Verify all demo API endpoints without starting a persistent server
python neural_cgh/app.py --self-test

# Re-train MiniTensorHolo from scratch (~2.5 min on Apple M2 CPU)
python neural_cgh/src/train.py --steps 350 --batch-size 8 --size 128
```

---

## 🛠️ Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'torch'` | Make sure `.venv` is activated (`source .venv/bin/activate`) and run `pip install -r neural_cgh/requirements.txt`. |
| First run hangs for ~10 seconds on macOS | Normal one-time macOS Gatekeeper scan on PyTorch shared libraries; subsequent launches take ~1.3 s. |
| Terminal does not return to the prompt | Expected behavior: `app.py` is a live web server. Keep it open while using the site, and press `Ctrl+C` to stop. |
| Browser does not open automatically | Copy `http://127.0.0.1:8000` into Chrome/Safari, or make sure `--no-browser` is not set. |
| `[Errno 48] Address already in use` | Port `8000` is busy; launch with `python neural_cgh/app.py --port 8080`. |

---

## 📚 References

- L. Shi, B. Li, C. Kim, P. Kellnhofer, and W. Matusik, *"Towards real-time photorealistic 3D holography with deep neural networks"*, **Nature** 591, 234–239 (2021).
- L. Shi, B. Li, and W. Matusik, *"End-to-end learning of 3D phase-only holograms for holographic display"*, **Light: Science & Applications** 11, 247 (2022).
- Y. Peng, S. Choi, N. Padmanaban, and G. Wetzstein, *"Neural holography with camera-in-the-loop training"*, **ACM Trans. Graph. (SIGGRAPH Asia)** 39(6) (2020).
- K. Matsushima and T. Shimobaba, *"Band-limited angular spectrum method for numerical simulation of free-space propagation in far and near fields"*, **Optics Express** 17(22) (2009).


---

<p align="center">
  Featured in <a href="https://gabrielemartorano04.github.io/"><strong>Gabriele Martorano's Engineering Portfolio</strong></a> ·
  <a href="https://www.linkedin.com/in/gabrielemartorano/">LinkedIn</a> ·
  <a href="https://github.com/gabrielemartorano04">GitHub</a>
</p>
