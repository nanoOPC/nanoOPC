<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/nanoopc-logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/nanoopc-logo-light.svg">
    <img alt="nanoOPC — Computational Lithography Platform" src="docs/assets/nanoopc-logo-dark.svg" width="520">
  </picture>

  <p><strong>A modern, first-principles Computational Lithography (OPC &amp; ILT) platform for teaching, algorithm research, and AI-agent automation.</strong></p>

  <p>
    <a href="https://github.com/nanoOPC/nanoOPC/actions/workflows/ci.yml"><img src="https://github.com/nanoOPC/nanoOPC/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
    <a href="https://github.com/nanoOPC/nanoOPC/actions/workflows/release.yml"><img src="https://github.com/nanoOPC/nanoOPC/actions/workflows/release.yml/badge.svg" alt="Release"></a>
    <a href="https://github.com/nanoOPC/nanoOPC/releases"><img src="https://img.shields.io/github/v/release/nanoOPC/nanoOPC?color=0284c7" alt="GitHub Release"></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-22c55e.svg" alt="License: MIT"></a>
    <img src="https://img.shields.io/badge/Rust-2024-f97316.svg" alt="Rust 2024">
    <img src="https://img.shields.io/badge/Python-3.11%2B-3b82f6.svg" alt="Python 3.11+">
    <img src="https://img.shields.io/badge/GUI-macOS%20%7C%20Linux%20%7C%20Windows-8b5cf6.svg" alt="Cross-Platform Native GUI">
    <img src="https://img.shields.io/badge/AI%20Agent-CLI%20%7C%20MCP%20%7C%20Skill-10b981.svg" alt="AI Agent Native">
  </p>

  <p><strong>English</strong> | <a href="README.zh-CN.md">简体中文</a></p>
</div>

---

## Why nanoOPC?

Computational lithography sits at the heart of modern semiconductor manufacturing, yet students, researchers, and EDA tool builders face a sharp gap: commercial OPC/ILT suites are closed-source and IP-restricted, while academic research scripts rarely read/write real **OASIS** layouts, lack interactive **segmentation point** and **model evaluation point (MEP)** inspection, or run slowly in pure Python.

**nanoOPC** bridges this gap from first principles with zero legacy baggage:

- **Native OASIS & GDSII Precision**: Built directly on [`layouttk`](https://github.com/nanoOPC/layouttk) (Rust) for exact integer-DBU layout I/O, hierarchy resolution, ROI clipping, boolean/offset MRC checks, and multi-layer comparison OASIS export.
- **Exact Band-Limited Sub-Grid Rust Optical Engine**: Multi-threaded 2D FFT (`rustfft` + `rayon`) Hopkins/SOCS simulation with **exact dual-space TCC eigen-decomposition** (`< 1e-9` vs Abbe), **zero-aliasing band-limited sub-grid SOCS FFTs** (`< 1e-11` vs full-grid FFT), **same-defocus corner folding**, **exact analytical adjoints (VJP)** (`< 1e-7` vs finite differences), and **Rust-native `ops`** (645×–830× faster 2D EDT/SDF; **2.1 ms** 3-corner 24-kernel simulation on `800×810`).
- **Paired Optical Model + Layout Templates (`nanoopc.templates`)**: 8 physically $k_1$-calibrated `(optical/resist/corner model + matched layout + grid/EPE/MRC)` recipes spanning 32 nm 193i M1 & Quasar Via, 45 nm canonical clips, 65 nm ArF dry dipole, and SKY130 130 nm KrF 248 nm standard cells.
- **8 Reproduced Peer-Reviewed Papers (`papers/`) + 6 Built-in Rust Solvers**: Clean-room reproductions of **DiffOPC (ICCAD'24)**, **CurvyILT (ISPD'25)**, **A2-ILT (DAC'22)**, **Multi-Level ILT / OpenILT (DAC'23)**, **GPU-LevelSet (TCAD'23)**, **CTM-SRAF (TCAD'23)**, **2nd-Order ILT (DATE'26)**, and **Neural-ILT / GAN-OPC (TCAD'20/'22)** with CrossRef-verified DOIs, inline equation comments, and [`papers/REFERENCES.bib`](papers/REFERENCES.bib).
- **Pure-Rust Cross-Platform Native GUI**: Single standalone `eframe`/`egui` binary (~7 MB, zero Qt/LGPL dependency) for **macOS, Linux, and Windows** to interactively inspect original OASIS, segmentation points, MEPs, EPE vectors, aerial images, PVBand corners, and paper citation cards.
- **Python Research & Teaching SDK**: PyO3 + Maturin extension (`nanoopc._core`) with zero-copy NumPy arrays, `nanoopc.ops` differentiable morphology/level-set/SRAF/optimizer primitives, `run_opc`/`run_ilt` callbacks, and a batched PyTorch `autograd.Function` bridge. See [API Reference](docs/en/api_reference.md).
- **AI-Agent-Native & GEO-Ready**: JSON-first CLI (`describe --json`, stateful `repl --json`, `batch` JSONL), native **MCP** JSON-RPC 2.0 server (`nanoopc-mcp`), drop-in **Agent Skill** ([skills/nanoopc/SKILL.md](skills/nanoopc/SKILL.md)), and machine-readable [`llms.txt`](llms.txt) / [`CITATION.cff`](CITATION.cff).

### How nanoOPC Compares

| Capability | **nanoOPC (MIT)** | OpenILT / Academic Scripts | Commercial OPC Suites |
| :--- | :---: | :---: | :---: |
| Native OASIS / GDSII integer-DBU I/O & hierarchy | ✅ Rust `layouttk` | ⚠️ Raster / limited GDS | ✅ Closed-source |
| Exact Hopkins/SOCS + Analytical Adjoint (VJP) | ✅ Rust CPU (ms-scale) | ✅ PyTorch GPU | ✅ Proprietary |
| Edge-based MBOPC + Pixel/Level-Set ILT + SRAF | ✅ Unified SDK | ⚠️ ILT-focused | ✅ Separate modules |
| Paired calibrated `(model + layout)` templates | ✅ 8 built-in recipes | ⚠️ Separate downloads | 🔒 Foundry PDKs |
| Interactive Segmentation Points, MEPs & EPE GUI | ✅ Pure-Rust desktop + Web | ❌ None | ✅ Proprietary GUI |
| AI-Agent CLI (`--json`), MCP Server & `llms.txt` | ✅ Built-in | ❌ None | ❌ None |

---

## Table of Contents

- [Architecture](#architecture)
- [Built-in Paper-Backed Solvers](#built-in-paper-backed-solvers)
- [Reproduced Academic Papers (`papers/`)](#reproduced-academic-papers-papers)
- [Paired Optical Model + Layout Templates](#paired-optical-model--layout-templates)
- [Installation](#installation)
- [Quick Start](#quick-start)
  - [1. Pure-Rust Cross-Platform Native GUI](#1-pure-rust-cross-platform-native-gui)
  - [2. Python SDK & Custom Algorithm Development](#2-python-sdk--custom-algorithm-development)
  - [3. AI-Agent CLI, REPL, Batch & MCP Server](#3-ai-agent-cli-repl-batch--mcp-server)
  - [4. Full-layout tiled OPC](#4-full-layout-tiled-opc)
- [Measured Benchmarks](#measured-benchmarks)
- [Comparison OASIS Layer Map](#comparison-oasis-layer-map)
- [Documentation Index](#documentation-index)
- [Frequently Asked Questions (FAQ)](#frequently-asked-questions-faq)
- [Verification & CI](#verification--ci)
- [Algorithm and Software References](#algorithm-and-software-references)

---

## Architecture

```text
┌────────────────────────────────────────────────────────────────────────────┐
│  Pure-Rust Native GUI (crates/nanoopc-gui: eframe/egui + rfd, Mac/Win/Lin) │
│  • GPU Physical-nm CAD Viewport (OASIS / SegPts / MEPs / EPE / PVBand)     │
│  • Live 2D Source Preview · Convergence & SOCS Charts · Citation Cards     │
└───────────────────────────────────┬────────────────────────────────────────┘
                                    │ Direct zero-overhead Rust API
┌───────────────────────────────────▼────────────────────────────────────────┐
│                    Rust Core Engine (crates/nanoopc-core)                  │
│  ┌──────────────┐ ┌─────────────────────────┐ ┌─────────────────────────┐  │
│  │ layouttk 0.5 │ │ Hopkins/SOCS + Adjoint  │ │ 6 Peer-Reviewed Solvers │  │
│  │ OASIS/GDSII  │ │ Abbe / Gaussian / VTR   │ │ rule_opc · mbopc_epe    │  │
│  │ Integer DBU  │ │ rustfft + rayon FFT2D   │ │ mbopc_intensity         │  │
│  │ Boolean/MRC  │ │ Multi-Corner PVBand     │ │ ilt_pixel · ilt_mosaic  │  │
│  └──────────────┘ └─────────────────────────┘ │ ilt_levelset + BibTeX   │  │
│                                               └─────────────────────────┘  │
└───────────────────────────────────┬────────────────────────────────────────┘
                                    │ PyO3 + NumPy (crates/nanoopc-py, Maturin)
┌───────────────────────────────────▼────────────────────────────────────────┐
│      Python SDK, Agent CLI & MCP Server (python/nanoopc + skills/)         │
│  • layouttk / NumPy / PyTorch Bridge & Custom OPC/ILT Callbacks  │
│  • CLI-Anything JSON/REPL/Batch CLI (`nanoopc`)                            │
│  • MCP JSON-RPC 2.0 Stdio Server (`nanoopc-mcp`) + `skills/nanoopc/SKILL.md`│
└────────────────────────────────────────────────────────────────────────────┘
```

---

## Built-in Paper-Backed Solvers

Every solver carries structured academic metadata (`SolverMetadata` + `PaperCitation`) accessible from Rust, Python, CLI, MCP, and the GUI Citation Card. Full bibliography in [docs/REFERENCES.md](docs/REFERENCES.md) and [docs/references.bib](docs/references.bib).

| Solver ID | Family | Mathematical Principle | Primary Peer-Reviewed Citations |
| --- | --- | --- | --- |
| `rule_opc` | Rule-Based OPC | Edge bias + line-end hammerhead extension + outer/inner corner serifs | N. B. Cobb & A. Zakhor, *Proc. SPIE 2440*, 1995 — [DOI: 10.1117/12.209263](https://doi.org/10.1117/12.209263) |
| `mbopc_epe` | Edge-Based MBOPC | Corner-aware fragmentation, signed EPE ray-bisection at MEPs, damped normal shift, MRC width/space legalization | N. B. Cobb et al., *Proc. SPIE 2726*, 1996 — [DOI: 10.1117/12.240907](https://doi.org/10.1117/12.240907); *SPIE 3051*, 1997 — [DOI: 10.1117/12.275977](https://doi.org/10.1117/12.275977); UC Berkeley Ph.D., 1998 |
| `mbopc_intensity` | Intensity-Slope MBOPC | Direct intensity/slope update $\Delta s_i = -\alpha (I(p_i) - I_{\text{th}})/\max(\|\partial I/\partial n\|, g_{\min})$ at MEPs | P. Yu & D. Z. Pan, *Proc. IEEE/ACM ICCAD*, 2007 — [DOI: 10.1109/ICCAD.2007.4397371](https://doi.org/10.1109/ICCAD.2007.4397371) |
| `ilt_pixel` | Continuous Pixel ILT | Sigmoid mask relaxation $M=\sigma(\theta_M P)$, differentiable resist, $L_2$ + isotropic TV + binarization via exact Rust SOCS adjoint | A. Poonawala & P. Milanfar, *IEEE Trans. Image Processing*, 2007 — [DOI: 10.1109/TIP.2006.891332](https://doi.org/10.1109/TIP.2006.891332) |
| `ilt_mosaic` | Process-Window ILT | Joint nominal + multi-corner PVBand minimization ($\|Z_{\text{out}} - Z_{\text{in}}\|^2$) benchmarked on ICCAD-2013 metrics | J.-R. Gao et al., *Proc. 51st ACM/IEEE DAC*, 2014 — [DOI: 10.1145/2593069.2593163](https://doi.org/10.1145/2593069.2593163); S. Banerjee et al., *ICCAD*, 2013 — [DOI: 10.1109/ICCAD.2013.6691131](https://doi.org/10.1109/ICCAD.2013.6691131) |
| `ilt_levelset` | Level-Set Curvilinear ILT | Signed Distance Function $\phi(x,y)$ velocity flow + mean-curvature regularization + Godunov PDE reinitialization | Y. Shen, N. Wong & E. Y. Lam, *Optics Express*, 2009 — [DOI: 10.1364/OE.17.023690](https://doi.org/10.1364/OE.17.023690); Y. Shen et al., *Optics Express*, 2011 — [DOI: 10.1364/OE.19.005511](https://doi.org/10.1364/OE.19.005511) |

**Optical & Resist Models**: Hopkins/SOCS ([Hopkins 1953](https://doi.org/10.1098/rspa.1953.0071); [Pati & Kailath 1994](https://doi.org/10.1364/JOSAA.11.002438)), 2D Discrete-Source Abbe reference, Gaussian PSF; Constant-Threshold Resist (CTR), Differentiable Sigmoid Resist, and Variable-Threshold Resist ([Cobb et al. 1997](https://doi.org/10.1117/12.275977)).

---

## Reproduced Academic Papers (`papers/`)

The dedicated [`papers/`](papers/README.md) directory provides clean-room, runnable reproductions of **8 peer-reviewed OPC/ILT papers** built purely on the public Python SDK (`nanoopc.ops`, `OpticalModel`, `run_opc`, `run_ilt`), complete with CrossRef-verified BibTeX ([`papers/REFERENCES.bib`](papers/REFERENCES.bib)) and per-equation inline citation comments:

- **DiffOPC** (Chen, Yang, Ren, Yu, Pan, *ICCAD 2024*, DOI `10.1145/3676536.3676764`) — [`papers/reproduce_diffopc.py`](papers/reproduce_diffopc.py)
- **CurvyILT** (Yang & Ren, *ISPD 2025*, DOI `10.1145/3698364.3705343`) — [`papers/reproduce_curvyilt.py`](papers/reproduce_curvyilt.py)
- **A2-ILT** (Wang, Jiang, Wong, Young, *DAC 2022*, DOI `10.1145/3489517.3530579`) — [`papers/reproduce_a2ilt.py`](papers/reproduce_a2ilt.py)
- **Multi-Level ILT & OpenILT** (Sun et al., *DAC 2023*, DOI `10.1109/DAC56929.2023.10247704`; Zheng et al., *ASICON 2023*, DOI `10.1109/ASICON58565.2023.10396314`) — [`papers/reproduce_multilevel_ilt.py`](papers/reproduce_multilevel_ilt.py)
- **GPU-Enabled Level-Set ILT** (Yu et al., *DATE 2021* / *IEEE TCAD 2023*, DOI `10.1109/TCAD.2022.3175939`) — [`papers/reproduce_gpu_levelset.py`](papers/reproduce_gpu_levelset.py)
- **CTM-SRAF** (Yu et al., *IEEE TCAD 2023*, DOI `10.1109/TCAD.2023.3239559`) — [`papers/reproduce_ctm_sraf.py`](papers/reproduce_ctm_sraf.py)
- **Scalable 2nd-Order ILT** (Zheng, Yu, Yu, Wong, *DATE 2026*, DOI `10.23919/DATE69613.2026.11539366`) — [`papers/reproduce_second_order_ilt.py`](papers/reproduce_second_order_ilt.py)
- **Neural-ILT / GAN-OPC Co-Optimization** (Jiang et al., *IEEE TCAD 2022*, DOI `10.1109/TCAD.2021.3109556`; Yang et al., *IEEE TCAD 2020*, DOI `10.1109/TCAD.2019.2939329`) — [`papers/reproduce_neural_ilt_coopt.py`](papers/reproduce_neural_ilt_coopt.py)

```bash
python papers/benchmark_papers.py --templates iccad13_m1_193i via_array_193i_quasar
```

---

## Paired Optical Model + Layout Templates

Use `nanoopc.templates` to benchmark solvers on physically $k_1$-calibrated `(optical model + layout)` pairings instead of mismatched presets and shapes:

```python
import nanoopc as nopc

tpl = nopc.load_template("iccad13_m1_193i")  # 32 nm M1, 193i NA=1.35 Annular, k1=0.39, 4 nm pixel
res = tpl.run_solver("ilt_mosaic")
print(tpl.k1, res.metrics_after["l2_error_pixels"], res.metrics_after["pvband_nm2"])
```

```bash
nanoopc template list --json
nanoopc template run iccad13_m1_193i --solver ilt_levelset --output-dir out --json
```

All 8 built-in templates (`iccad13_m1_193i`, `via_array_193i_quasar`, `canonical_l_corner_193i`, `canonical_m1_193i`, `canonical_sram_193i`, `iso_dense_193dry_dipole`, `sky130_inv1_li1_krf248`, `sky130_inv1_poly_krf248`) are documented in the [API Reference](docs/en/api_reference.md#2-paired-model--layout-templates).

---

## Installation

### Option A: Download Click-to-Launch Releases

When a release is published, download the pre-built package for your platform from [GitHub Releases](https://github.com/nanoOPC/nanoOPC/releases). If no packages are available yet, follow the source build instructions below.

- **macOS (Apple Silicon & Intel)**: Download `nanoOPC-<ver>-macos-arm64.dmg` or `nanoOPC-<ver>-macos-x86_64.dmg` → open & drag **`nanoOPC.app`** to Applications (includes `.oas`/`.gds` file associations & bundled samples).
  - *Unsigned open-source app note*: On first launch, right-click → **Open** (or run `xattr -dr com.apple.quarantine /Applications/nanoOPC.app`).
- **Windows (x86_64)**: Download `nanoOPC-<ver>-windows-x86_64.zip` → unzip & double-click **`nanoOPC.exe`** (native GUI window, no black console popup).
- **Linux (x86_64)**: Download `nanoOPC-<ver>-linux-x86_64.tar.gz` → extract & double-click or run **`./nanoopc-gui`** (includes `run-nanoopc.sh` and `nanoopc.desktop`).
- **Python ABI3 Wheels (`cp311-abi3`)**: Install directly with `pip install nanoopc-*.whl` on Python 3.11+ across macOS, Linux, and Windows.

### Option B: Build from Source (Rust 1.95+ & Python 3.11+)

```bash
git clone https://github.com/nanoOPC/nanoOPC.git
cd nanoOPC

# 1. Build the standalone pure-Rust native GUI
cargo build --release -p nanoopc-gui

# 2. Build the Python SDK, Agent CLI, and MCP Server (no Qt required)
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python maturin numpy click "layouttk>=0.5.0" pytest ruff
VIRTUAL_ENV=$PWD/.venv .venv/bin/maturin develop --release
```

> **Linux GUI build note**: Ensure system OpenGL/GTK headers are installed (`sudo apt-get install libgtk-3-dev libxkbcommon-dev libgl1-mesa-dev pkg-config`).

---

## Quick Start

### 1. Pure-Rust Cross-Platform Native GUI

```bash
./target/release/nanoopc-gui examples/layouts/canonical/m1_benchmark.oas
# Or open an Apache-2.0 SKY130 standard cell in OASIS format:
./target/release/nanoopc-gui examples/layouts/sky130/sky130_fd_sc_hd__inv_1.oas
# Or launch via CLI:
.venv/bin/nanoopc gui examples/layouts/canonical/l_corner.oas
```

In the GUI you can:
- Open any `.oas` / `.gds` file (native OS file dialog) or load 6 canonical teaching patterns in one click.
- Toggle individual overlays: **Original OASIS**, **Context Layers**, **Optimized Mask**, **Segmentation Points** (cyan corners / orange corner-splits / yellow fragment-splits + outward normals), **Model Evaluation Points (MEPs)** (green pass `+` / red violation `o` + signed EPE vectors), **Aerial Image**, **Printed Contour**, **PVBand Corners**, and **Continuous ILT Field**.
- Click any row in the **Model Eval Points** or **Segmentation Pts** tables (or click a marker directly on canvas) to highlight and zoom cleanly to that exact coordinate.
- Inspect the live **Illumination source** under **Optical & Resist Model**. Fill shows source shape, dots mark simulation samples, and the outer circle shows the unit pupil. The GUI also shows **Convergence Curves**, **SOCS Eigenvalue Spectra**, and **Paper Citation Cards** with DOI links & one-click **Copy BibTeX**.
- Drag the **Before/After Wipe** slider and export **Comparison OASIS** or **Full Replacement OASIS** files.
- Select **Ruler** or press `R` and click two points to measure their distance and signed ΔX and ΔY in nm. **Snap to segment** is on by default and moves each endpoint to the nearest visible polygon segment within eight screen pixels. A square marks the snap position. Hold `Shift` for an X- or Y-constrained measurement that snaps at the intersection with an edge. Use **Clear ruler** or `Esc` to remove the measurement.

#### Browser layout review

```bash
nanoopc web examples/layouts/canonical/l_corner.oas
```

Open a local `.oas` or `.gds` file, select a cell, and toggle its layers. To inspect a correction, open the exported [OPC review layout](#opc-review-layout) and show both the original target and the optimized mask. **Ruler**, **Snap to segment**, `Shift`, and `Esc` work as in the native GUI. Both ruler endpoints stay in layout coordinates as you pan or zoom.

The viewer runs on the local machine. Run `nanoopc web` without a path to choose a file in the browser, or pass the path directly to open a layout over the browser upload limit of 64 MiB.

### 2. Python SDK & Custom Algorithm Development

```python
import nanoopc as nopc

# Load OASIS/GDSII (or pass an in-memory layouttk.Layout / Region via nopc.from_layouttk)
clip = nopc.load_layout("examples/layouts/canonical/l_corner.oas", layer="1/0")

# Run any of the 6 built-in Rust solvers
res = nopc.run_solver(clip, solver="ilt_mosaic", optical="arf_193_immersion")
print(f"L2: {res.metrics_before['l2_error_pixels']:.0f} -> {res.metrics_after['l2_error_pixels']:.0f} px")
print(f"PVBand: {res.metrics_before['pvband_nm2']:.0f} -> {res.metrics_after['pvband_nm2']:.0f} nm²")
print(f"SegPts: {len(res.segmentation_points)} | MEPs: {len(res.meps_after)} | Time: {res.total_runtime_ms:.1f} ms")

# Save multi-layer comparison OASIS & full replacement OASIS
res.save_comparison_layout("out/l_corner_compare.oas")
res.save_replacement_layout("out/l_corner_full.oas")
```

Write only the update rule for each iteration. The SDK prepares the model and target, measures each candidate, and exports the result.

```python
import numpy as np
import nanoopc as nopc

target = "examples/layouts/canonical/l_corner.oas"

def edge_step(state):
    return -0.65 * state.segment_epe_nm

def pixel_step(state):
    return np.clip(state.mask - 0.3 * state.gradient, 0, 1)

opc = nopc.run_opc(target, edge_step, iterations=10)
ilt = nopc.run_ilt(target, pixel_step, iterations=20)

opc.save_opc_review_layout("out/python_opc.oas")
ilt.save_opc_review_layout("out/python_ilt.oas")
```

See the [Python algorithm guide](docs/en/developer_guide.md) for intensity, bias, segment geometry, and custom objectives.

### 3. AI-Agent CLI, REPL, Batch & MCP Server

```bash
# Machine-readable self-discovery (CLI-Anything pattern)
.venv/bin/nanoopc describe --json

# Inspect OASIS inventory, segmentation points, and initial MEPs
.venv/bin/nanoopc layout inspect examples/layouts/canonical/m1_benchmark.oas --json
.venv/bin/nanoopc segment inspect examples/layouts/canonical/m1_benchmark.oas --layer 1/0 --json

# Headless OPC/ILT run with full OASIS + comparison OASIS + JSON/Markdown export
.venv/bin/nanoopc solve run examples/layouts/canonical/m1_benchmark.oas \
  --solver ilt_mosaic --preset arf_193_immersion \
  --output-dir out --base-name m1_mosaic --format oas --json

# Compare all 6 solvers side by side
.venv/bin/nanoopc solve compare examples/layouts/canonical/m1_benchmark.oas --layer 1/0

# Stateful interactive REPL with undo/history
.venv/bin/nanoopc repl --json

# Batch JSONL automation
.venv/bin/nanoopc batch jobs.jsonl
```

**Connect to Claude Code / Cursor / Codex / Antigravity via MCP**:

```json
{
  "mcpServers": {
    "nanoopc": {
      "command": "/path/to/nanoOPC/.venv/bin/nanoopc-mcp",
      "args": []
    }
  }
}
```

And drop [skills/nanoopc/SKILL.md](skills/nanoopc/SKILL.md) into your agent's skills folder for zero-prompt discovery.

---

### 4. Full-layout tiled OPC

`solve tiled` runs a built-in solver across the selected top cell and material layer of an OASIS or GDSII layout. Each worker uses neighboring geometry for optical context and writes the corrected geometry inside its own core. Boundary windows are re-solved across tile edges. The assembled mask is re-simulated to check that accepted repairs do not increase measured error at any seam or its guard band.

```bash
.venv/bin/python examples/scripts/tiled_epe_demo.py --output-dir out/epe_demo
nanoopc web out/epe_demo/contact_review.oas
```

The 120 nm contact demo verifies the exported mask at 336 fixed sites. Nominal mean absolute EPE drops from **32.92 to 0.74 nm**, and maximum absolute EPE drops from **36.06 to 3.08 nm** against a **12 nm** limit. Eight tiles produce two retained seam repairs. The largest EPE across all three preset process corners is **9.30 nm**. [Demo and verification](docs/TILING.md).

Use `--top-cell` and `--layer` to select the cell and layer in a chip layout. The mask replaces the selected layer in the output's top cell and retains the hierarchy of other layers. For a direct CLI run, the `.tiling.json` report includes seam bounds, before/after error pixel counts and which repairs were kept. Open the mask in the native GUI or with `nanoopc web stitched.oas`. The same operation is available as `nanoopc.run_tiled_solver` in Python. [Tiling guide](docs/TILING.md) · [Overlapping-window reference](docs/REFERENCES.md#liao2022distributedopc).

---

## Measured Benchmarks

Reproduce locally via `.venv/bin/python examples/scripts/benchmark_solvers.py` and `.venv/bin/python papers/benchmark_papers.py --templates iccad13_m1_193i via_array_193i_quasar` (Apple Silicon CPU, Rust release build).

### Core Engine Speedup (Exact Band-Limited Sub-Grid SOCS + Rust `ops`, `< 1e-11` Numerical Parity)

| Operation (`iccad13_m1_193i`, 24 SOCS kernels, 3 corners) | Before | After | Speedup |
| :--- | ---: | ---: | ---: |
| `ops.signed_distance_field` (`200×216`, exact 2D EDT) | 235.59 ms | **0.36 ms** | **645×** |
| `OpticalModel.litho_loss_and_grad` (`200×216`, 3 corners fused) | 16.01 ms | **1.41 ms** | **11.4×** |
| `OpticalModel.forward_with_vjp` (`200×216`, 1 corner) | 3.17 ms | **0.36 ms** | **8.7×** |
| `Rust ilt_mosaic` (`200×216`, 25 iters, 3 corners) | 611.00 ms | **72.46 ms** | **8.4×** |
| `OpticalModel.evaluate_mask` (`200×216`, 3 corners + MEPs) | 8.20 ms | **1.19 ms** | **6.9×** |
| `ops.curvilinear_morph_filter` (`200×216`, r=1 + VJP) | 2.13 ms | **0.47 ms** | **4.5×** |
| `OpticalModel.simulate_corners` (`800×810` @ 1 nm, 24 kernels, 3 corners) | ~260 ms\* | **2.14 ms** | **~120×** |
| `OpticalModel.litho_loss_and_grad` (`800×810` @ 1 nm, 3 corners fused) | ~580 ms\* | **7.01 ms** | **~83×** |

*\*Compared against unpruned full-grid 24-kernel 3-corner 2D complex FFTs on the same `800×810` grid; exact band-limited sub-grid evaluation agrees to `< 1e-11` (`bandlimited_subgrid_matches_full_grid_forward_and_adjoint`).*

### L-Corner (`l_corner.oas`, ArF 193 nm Immersion NA 1.35, 6 nm pixel, 32 MEPs)

| Solver | L2 Before (px) | L2 After (px) | PVBand After (nm²) | Mean \|EPE\| Before (nm) | Mean \|EPE\| After (nm) | Violations | Runtime (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rule_opc` | 205 | 119 | 5,580 | 9.18 | 5.86 | 18/32 | **20.0** |
| `mbopc_epe` | 205 | 120 | 6,732 | 9.18 | **1.35** | **0/32** | **20.7** |
| `mbopc_intensity` | 205 | 132 | 6,516 | 9.18 | **1.34** | **0/32** | **16.9** |
| `ilt_pixel` | 205 | 24 | 5,148 | 9.18 | 3.32 | 10/32 | **28.6** |
| `ilt_mosaic` | 205 | **23** | **4,248** | 9.18 | 3.74 | 8/32 | **29.1** |
| `ilt_levelset` | 205 | 40 | 4,356 | 9.18 | 3.11 | 10/32 | **39.4** |

### SKY130 Standard Cell Inverter (`sky130_fd_sc_hd__inv_1.oas`, Layer `67/20`, KrF 248 nm, 311 MEPs)

| Solver | L2 Before (px) | L2 After (px) | PVBand After (nm²) | Mean \|EPE\| Before (nm) | Mean \|EPE\| After (nm) | Runtime (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `mbopc_epe` | 715 | 477 | 123,392 | 23.05 | 8.63 | **36.5** |
| `mbopc_intensity` | 715 | 477 | 121,600 | 23.05 | **8.59** | **55.7** |
| `ilt_mosaic` | 715 | 408 | 79,872 | 23.05 | 17.70 | **92.8** |
| `ilt_levelset` | 715 | **217** | **67,328** | 23.05 | 12.87 | **93.9** |

See full 11-method paper benchmark tables on `iccad13_m1_193i` and `via_array_193i_quasar` in [`papers/README.md`](papers/README.md).

---

## Comparison OASIS Layer Map

### Printed contours and OPC metrology

```bash
nanoopc solve run examples/layouts/canonical/l_corner.oas \
  --solver mbopc_intensity --pixel-nm 8 --output-dir out --base-name l_corner
```

Open `l_corner_printed_contours.oas` in KLayout and overlay the target (`1/0`), the nominal print before OPC (`9/0`), and the nominal print after OPC (`10/0`). Both aerial images are contoured at the same nominal resist threshold in layout coordinates, using the source DBU. A simulation with no printed geometry yields an empty layer.

Use `l_corner_report.md` to compare mean and P95 |EPE|, MEP violations, L2 area error, and PVBand. L2 area error and PVBand are computed on the simulation grid. With variable-threshold resist, EPE uses a local threshold at each MEP.

The GUI has an **Export Printed Contours** action. The Python SDK exposes `result.save_printed_contour_layout("printed.oas")` and the MCP `run_opc_ilt` tool accepts `export_printed_contours_path`. All three support `.oas` and `.gds`.

### OPC review layout

Add `--embed-opc-review` to the command above to write the following layers into the same top cell of `l_corner_full.oas`.

| Default layer/datatype | Contents |
| --- | --- |
| Input target layer | Corrected OPC mask |
| Original source layers | Original SRAF/SRIF polygons, when available |
| `900/0` | Nominal printed contour before OPC |
| `900/1` | Nominal printed contour after OPC |
| `900/2` | Original target |
| `900/3` | Segmentation points |
| `900/4` | Model evaluation points (MEPs), when available |

If layer 900 is occupied, nanoOPC uses the next unused layer number. The JSON output lists the actual layer IDs in `opc_review_layers`, and OASIS stores names for the review layers. nanoOPC recognizes source OASIS layer names containing the SRAF or SRIF role. For unnamed source layers, repeat `--sraf-layer` or `--srif-layer` with the appropriate layer/datatype IDs.

In the GUI, enable **Include OPC review layers in full layout** and choose **Export Full OASIS**. In Python, call `path, layers = result.save_opc_review_layout("full.oas")` with optional `sraf_layers` and `srif_layers`. In MCP, set `embed_printed_contours: true` together with `export_replacement_path` and pass the assist layer lists if needed.

### Edge fragmentation and evaluation sites

Fragmentation defines which edge portions can move independently in edge-based OPC. Model evaluation point (MEP) placement determines where to measure EPE along those fragments. Both run before optimization and can be inspected independently. MBOPC measures each new mask at the fixed sites and uses those measurements to update edge shifts. Rule OPC and the built-in ILT solvers use the sites for metrology. The defaults are `corner_aware` fragmentation and `uniform_per_fragment` MEP placement.

| Option | Method |
| --- | --- |
| `--fragmentation diff_opc` | Split from the original edge midpoint toward its ends at the specified pitch. Edges up to twice the pitch split in two. nanoOPC uses arc length for oblique edges and evenly splits each half when the end remainder is too short. |
| `--mep-placement fragment_midpoint` | Place one MEP at each fragment's midpoint. |
| `--mep-placement baseline_max_epe` | Simulate the uncorrected target at nominal conditions. Pick the largest absolute EPE among five interior sites per fragment (10%, 30%, 50%, 70%, 90%). Prefer the midpoint in a tie and hold the chosen target coordinates fixed through OPC. |

The optional fragmentation follows the geometry rule in DiffOPC Algorithm 1. The MEP option adapts research on using aerial image ripples to choose sites into a one-time placement pass. [Chen et al., ICCAD 2024](https://www.cse.cuhk.edu.hk/~byu/papers/C240-ICCAD2024-DiffOPC.pdf#page=3) · [Bahnas et al., SPIE 2006](https://doi.org/10.1117/12.660180)

```bash
nanoopc solve run examples/layouts/canonical/l_corner.oas \
  --solver mbopc_intensity --pixel-nm 8 --fragmentation diff_opc --max-segment-nm 80 \
  --mep-placement baseline_max_epe --include-meps --output-dir out --embed-opc-review
```

`segment inspect` accepts the same fragmentation and placement flags and runs without starting OPC. The GUI provides **Segmentation and MEP placement**, previews fragments on load, and shows measurements after solving. In Python, call `OpticalModel.prepare_target()` once and pass its target and sites to `evaluate_mask()` to measure different masks. To configure a solver run, set `fragmentation`, `mep_placement`, and `max_segment_len_nm` in `solver_config["segmentation"]`. The MCP inspection, run, and comparison tools accept `fragmentation`, `mep_placement`, and `max_segment_nm`.

Compare placement strategies using EPE measured on a shared, dense set of verification sites and check L2 and PVBand alongside it.

### General comparison layout

Exported comparison `.oas`/`.gds` files can be reopened directly in `nanoOPC`, `layouttk`, or KLayout:

| Layer/Datatype | Content |
| --- | --- |
| `1/0` | Original OASIS target polygons |
| `2/0` | Optimized OPC or ILT mask polygons |
| `10/0` | Nominal printed contour |
| `11/0` | Process-window outer contour (overdose / best focus) |
| `12/0` | Process-window inner contour (underdose / defocus) |
| `20/0` | Segmentation point markers (diamonds) |
| `21/0` | Model evaluation point (MEP) markers (diamonds) |

---

## Documentation Index

| Topic | English | 简体中文 |
| --- | --- | --- |
| Complete Python SDK, CLI & MCP API Reference | [api_reference.md](docs/en/api_reference.md) | [api_reference.md](docs/zh-CN/api_reference.md) |
| Reproduced OPC & ILT Academic Papers (8 Papers + BibTeX) | [papers/README.md](papers/README.md) · [REFERENCES.bib](papers/REFERENCES.bib) | [papers/README.zh-CN.md](papers/README.zh-CN.md) |
| Overall Architecture Design & Roadmap | [design_and_roadmap.md](docs/en/design_and_roadmap.md) | [design_and_roadmap.md](docs/zh-CN/design_and_roadmap.md) |
| Lithography Physics, SOCS & Adjoint Proofs | [architecture.md](docs/en/architecture.md) | [architecture.md](docs/zh-CN/architecture.md) |
| Python SDK, Custom Solvers, GUI & AI-Agent Guide | [developer_guide.md](docs/en/developer_guide.md) | [developer_guide.md](docs/zh-CN/developer_guide.md) |
| Examples, Canonical OASIS & SKY130 Benchmarks | [examples/README.md](examples/README.md) | [examples/README.zh-CN.md](examples/README.zh-CN.md) |
| Tiled OPC and seam report | [docs/TILING.md](docs/TILING.md) | [docs/TILING.md](docs/TILING.md) |
| Algorithm sources, software and BibTeX | [docs/REFERENCES.md](docs/REFERENCES.md) · [references.bib](docs/references.bib) | — |
| LLM / AI Search Index & Citation Metadata | [llms.txt](llms.txt) · [docs/llms-full.txt](docs/llms-full.txt) · [CITATION.cff](CITATION.cff) · [CHANGELOG.md](CHANGELOG.md) | — |
| AI Agent Skill | [skills/nanoopc/SKILL.md](skills/nanoopc/SKILL.md) | — |
| License, Third-Party Notices & IP Audit | [LICENSE](LICENSE) · [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) · [IP_AND_LICENSE_AUDIT.md](docs/IP_AND_LICENSE_AUDIT.md) | — |

---

## Frequently Asked Questions (FAQ)

**What is nanoOPC?**
nanoOPC is an MIT-licensed computational lithography platform written in Rust and Python for Optical Proximity Correction (OPC), Inverse Lithography Technology (ILT), SRAF generation, and OASIS/GDSII layout metrology.

**Does nanoOPC require a GPU or PyTorch to reproduce ILT papers?**
No. All 6 built-in solvers and all 8 reproduced papers in [`papers/`](papers/README.md) run on standard CPUs in tens of milliseconds via nanoOPC's Rust band-limited sub-grid SOCS engine and Rust-native `nanoopc.ops`. PyTorch is optional and supported via `make_torch_litho_layer` for neural U-Net/GAN architectures.

**How accurate is the band-limited sub-grid SOCS acceleration?**
It is an exact algebraic Fourier identity (zero aliasing when $N_s \ge 4K + 1$): unit tests verify `< 1e-11` agreement against full-grid SOCS for both forward aerial images and analytical adjoints across nominal and defocused corners, and `< 1e-9` agreement against discrete-source Abbe simulation.

**How do I cite nanoOPC or the reproduced algorithms?**
See [`CITATION.cff`](CITATION.cff) for citing nanoOPC and run `nanoopc citations bibtex` (or use [`papers/REFERENCES.bib`](papers/REFERENCES.bib)) for CrossRef-verified BibTeX entries of all reproduced papers.

---

## Verification & CI

Pushing to `main` or opening a pull request against it runs the Rust, native GUI, Python SDK, CLI, and MCP checks on Linux, macOS, and Windows. You can also run [CI](https://github.com/nanoOPC/nanoOPC/actions/workflows/ci.yml) manually.

For a public release, update the version in `Cargo.toml` and `pyproject.toml`, refresh `Cargo.lock`, and push the matching tag `v<version>`. The workflow tests the tagged commit and packages the four native GUI archives, four Python ABI3 wheels, and source distribution. GitHub Release publishes the bundle with `SHA256SUMS.txt` after all tests and package checks pass.

Changes to the release workflow on `main` automatically produce a packaging preview. To preview another revision, open [Actions → Release](https://github.com/nanoOPC/nanoOPC/actions/workflows/release.yml) and select **Run workflow**. Download the assembled bundle from the run's **release-assets** artifact. Public releases are triggered by version tag pushes.

Run the complete local verification suite:

```bash
cargo fmt --all -- --check
cargo clippy -p nanoopc-core -p nanoopc-gui -p nanoopc-py --all-targets -- -D warnings
cargo test -p nanoopc-core -p nanoopc-gui --release
.venv/bin/ruff check python tests examples papers
.venv/bin/pytest -v
```

---

## Algorithm and Software References

`nanoOPC` is an educational and research computational lithography platform released under the [MIT License](LICENSE). See the module index for algorithm sources, implementation adaptations, upstream software and sample provenance. [Project references](docs/REFERENCES.md).

Export the built-in paper citations as BibTeX with the CLI.

```bash
nanoopc citations bibtex --output references.bib
```
