# Blind Pulsed Emitter Detection

> Estimate carrier frequency, direction of arrival, and pulse repetition interval from raw multi-channel IQ data — no prior knowledge of the emitter count, parameters, or timing.

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-2.4-013243?logo=numpy&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

---

## Overview

A blind radar pulse analysis pipeline that processes complex baseband captures from a **4-element uniform linear array** (ULA, d = λ/2, fs = 1 MHz) and automatically detects, separates, and characterises pulsed emitters.

### Pipeline

```
 IQ Capture (4×N)
       │
       ▼
 ┌─────────────┐     Non-coherent power: p[n] = mean_m |x_m[n]|²
 │   Detect     │     Adaptive threshold via iterative sigma-clipping
 │   Pulses     │     Merge + filter detected regions
 └──────┬──────┘
        │
        ▼
 ┌─────────────┐     Channel-averaged periodogram → coarse bin
 │  Carrier fc  │     Jacobsen 3-bin interpolation → sub-bin precision
 └──────┬──────┘
        │
        ▼
 ┌─────────────┐     Frequency-selective spatial covariance
 │   DoA (θ)    │     Bartlett beamformer scan over ±90°
 └──────┬──────┘
        │
        ▼
 ┌─────────────┐     Greedy clustering on (fc, θ)
 │ De-interleave│     Group pulses → emitter streams
 └──────┬──────┘
        │
        ▼
 ┌─────────────┐     Round-and-divide estimator
 │   PRI (τ)    │     Robust to missed pulses
 └──────┬──────┘
        │
        ▼
   Emitter Table
```

---

## Results

### Dataset A — 3 emitters detected

| # | Carrier (Hz) | PRI (ms) | DoA (°) | Pulses |
|:-:|:---:|:---:|:---:|:---:|
| 1 | 119,996 | 12.000 | +25 | 22 |
| 2 | 300,036 | 8.000 | −40 | 21 |
| 3 | 449,964 | 20.000 | +15 | 7 |

### Dataset B — 3 emitters detected

| # | Carrier (Hz) | PRI (ms) | DoA (°) | Pulses |
|:-:|:---:|:---:|:---:|:---:|
| 1 | 79,967 | 5.000 | −60 | 38 |
| 2 | 209,971 | 11.000 | +10 | 14 |
| 3 | 380,004 | 18.000 | +45 | 15 |

---

### Pulse Detection

Iterative sigma-clipping converges to the true noise floor regardless of pulse density, then thresholds at 6σ above it.

<p align="center">
  <img src="docs/detection_dataset_A.png" alt="Pulse detection dataset A" width="90%">
</p>

### Power Spectral Density

PSD of channel 0 confirms carrier locations and flat (stationary) noise floor.

<p align="center">
  <img src="docs/psd_dataset_A.png" alt="PSD dataset A" width="90%">
</p>

### Emitter Clustering

Pulses cluster tightly in (fc, DoA) space — each dot is a detected pulse, coloured by assigned emitter.

<p align="center">
  <img src="docs/clusters_dataset_A.png" alt="Cluster scatter dataset A" width="90%">
</p>

---

## Quick Start

```bash
# Setup
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt

# Generate synthetic captures with known ground truth (no external data needed)
python make_datasets.py
python verify_CD.py             # scores estimates against ground truth

# Or run on your own capture
python RADAR.py                 # edit FILE variable at top to point to your .npy
```

> The original evaluation captures (Dataset A/B) aren't redistributed here since they weren't mine to publish. `make_datasets.py` generates equivalent synthetic captures (Dataset C/D) with known ground truth so the pipeline is fully reproducible standalone.

### Input Format

| Property | Value |
|---|---|
| Shape | `(4, N)` complex128 numpy array |
| Array | 4-element ULA, d = λ/2 |
| Sample rate | 1 MHz |
| File format | `.npy` (numpy save) |

---

## Key Design Choices

| Stage | Method | Why |
|---|---|---|
| Detection | Sigma-clipping (iterative outlier rejection) | Adapts to any pulse density; equivalent to OS-CFAR with infinite reference window for stationary noise |
| Carrier | Jacobsen 3-bin interpolation | Sub-bin frequency precision without additional FFT cost |
| DoA | Frequency-selective Bartlett beamformer | Robust at moderate SNR; no eigendecomposition needed |
| Clustering | Greedy nearest-neighbour on (fc, θ) | Sufficient for well-separated emitters; auditable |
| PRI | Round-and-divide with percentile anchoring | Handles missed pulses by snapping gaps to integer multiples of the fundamental |

---

## Synthetic Testing

Generate datasets with known ground truth to validate the pipeline:

```bash
python make_datasets.py      # creates dataset C (clean, SNR 15 dB) and D (harsh, SNR 10 dB)
python verify_CD.py          # scores estimates against ground truth
```

Dataset C confirms sub-Hz fc accuracy, exact PRI and DoA recovery. Dataset D stress-tests low SNR, PRI collisions, jitter, and multipath.

---

## Files

```
├── RADAR.py                  # Main pipeline
├── make_datasets.py          # Synthetic dataset generator (creates data/)
├── verify_CD.py              # Ground truth scorer
├── requirements.txt
└── docs/                     # README images
```

---

## Known Limitations

- **Single carrier per pulse region** — simultaneous emitters in the same time window: only the strongest is detected
- **Angular resolution** — 4 elements limits Bartlett to ~14° minimum separation
- **PRI aliasing** — if all adjacent pulses are missed, the estimate reports 2× the true PRI
- **No multipath rejection** — a strong specular echo at a different angle would appear as a false emitter
