# nanoOPC Architecture & First-Principles Lithography Physics

English | [简体中文](../zh-CN/architecture.md)

## 1. First-Principles Design

`nanoOPC` separates geometry, physics, optimization, and user interfaces into strict, zero-baggage layers:

1. **Integer-DBU Layout Layer (`layout_io.rs`, `geometry.rs`)**: Powered directly by `layouttk` (Rust), keeping GDSII/OASIS coordinates exact on their integer database unit (DBU) grid for boolean operations, offsetting, ROI clipping, and fracturing.
2. **Optical & Resist Engine (`optics/`)**: A pure-Rust, multi-threaded 2D FFT engine (`rustfft` + `rayon`) supporting Hopkins/SOCS, 2D discrete-source Abbe, Gaussian PSF, and CTR/Sigmoid/VTR resist models.
3. **Metrology & Edge Model (`geometry.rs`, `metrology.rs`)**: Explicitly constructs and exports `EdgeSegment`, `SegmentationPoint` (corner vs fragment split vertices), and `ModelEvaluationPoint` (intensity, slope, NILS, signed EPE, pass/violation status).
4. **Clean-Room Solver Library (`solvers/`)**: Six peer-reviewed OPC & ILT solvers with embedded structured IEEE/DOI/BibTeX citations.
5. **Interfaces (`crates/nanoopc-gui`, `crates/nanoopc-py`, `python/nanoopc/`)**: Pure-Rust cross-platform native GUI (`eframe`/`egui` + `rfd`), PyO3 + zero-copy NumPy bridge, Python SDK + `layouttk`/PyTorch interop, CLI-Anything-style JSON/REPL/batch CLI, MCP JSON-RPC 2.0 stdio server, and Agent Skill.

---

## 2. Dual-Space Exact Hopkins TCC → SOCS Decomposition

Under Hopkins' partially coherent imaging equation (Hopkins, 1953), the wafer aerial image is:

$$I(\mathbf{r}) = \sum_{m=1}^{S} w_m \left| \mathcal{F}^{-1}\!\left\{ P(\mathbf{f} + \mathbf{s}_m; z)\,\hat{M}(\mathbf{f}) \right\}(\mathbf{r}) \right|^2$$

where $P(\mathbf{f}; z) = \mathbb{1}[\|\mathbf{f}\| \le \text{NA}/\lambda]\exp\!\big(i\tfrac{2\pi n_{\text{imm}}}{\lambda} z (1 - \sqrt{1 - (\lambda \|\mathbf{f}\|/n_{\text{imm}})^2})\big)$ is the immersion defocused pupil.

Let $A \in \mathbb{C}^{M_f \times S}$ collect the weighted shifted pupils $\sqrt{w_m}\,P(\mathbf{f}_j + \mathbf{s}_m; z)$ on the $M_f$ active spatial frequency bins within $(1 + \sigma_{\max})\text{NA}/\lambda$. The Transmission Cross-Coefficient matrix is $\text{TCC} = A A^\dagger$. Rather than diagonalizing the large $M_f \times M_f$ matrix directly, `nanoOPC` computes the eigenpairs $(\mu_k, \mathbf{v}_k)$ of the compact $S \times S$ Hermitian Gram matrix $G = A^\dagger A$ via its exact $2S \times 2S$ real symmetric embedding (`nalgebra::symmetric_eigen`) + Modified Gram-Schmidt deduplication, recovering:

$$\hat{\Phi}_k = \frac{1}{\sqrt{\mu_k}} A \mathbf{v}_k, \qquad I(\mathbf{r}) = \text{dose} \sum_{k=1}^{K} \mu_k \left|\mathcal{F}^{-1}\!\left\{\hat{\Phi}_k \odot \hat{M}\right\}(\mathbf{r})\right|^2$$

- **Exactness**: When $K = S$, SOCS matches the 2D Abbe sum to `< 1e-9` at both best focus and arbitrary defocus.
- **Speed**: Gram diagonalization takes ~2 ms independent of spatial grid resolution, and forward evaluation uses only $1$ forward FFT + $K$ parallel sparse-pupil IFFTs.

---

## 3. Exact Analytical Adjoint (VJP) for ILT & Differentiable OPC

Given any upstream scalar loss gradient $g_I = \partial \mathcal{L} / \partial I \in \mathbb{R}^{N_y \times N_x}$ and cached coherent fields $E_k = \mathcal{F}^{-1}\{\hat{\Phi}_k \odot \hat{M}\}$, the exact gradient with respect to the mask $M$ is:

$$\frac{\partial \mathcal{L}}{\partial M} = \text{Re}\!\left( \mathcal{F}^{-1}\!\left\{ 2\,\text{dose} \sum_{k=1}^{K} \mu_k \,\overline{\hat{\Phi}_k} \odot \mathcal{F}\!\left\{ g_I \odot E_k \right\} \right\} \right)$$

This analytical adjoint is verified against central finite differences to `< 1e-7` in `crates/nanoopc-core/src/optics/mod.rs` and powers `ilt_pixel`, `ilt_mosaic`, `ilt_levelset`, custom Python solvers, and the PyTorch `SOCSLithoLayer` bridge.

---

## 4. Segmentation Points, MEPs & Signed EPE Sign Convention

- **Segmentation Points**: Explicit vertices dividing target polygon boundaries into `OriginalCorner`, `CornerSplit`, and `FragmentSplit` vertices.
- **Model Evaluation Points (MEPs)**: Probe sites along each `EdgeSegment` with outward unit normal $\mathbf{n}$ (for CCW polygons, pointing from mask interior to exterior).
- **Signed EPE**:
  - `signed_epe_nm > 0`: Printed contour extends **outside** the target edge (too wide / bridging risk).
  - `signed_epe_nm < 0`: Printed contour pulls **inside** the target edge (too narrow / line-end pullback).
- **NILS**: $\text{NILS} = \text{CD}_{\text{ref}} \cdot |\partial I / \partial n| / I$.
- **PVBand**: Total area (px and $\text{nm}^2$) of $\bigcup_c Z_c \setminus \bigcap_c Z_c$ across all configured focus/dose process corners (Banerjee et al., ICCAD 2013).
