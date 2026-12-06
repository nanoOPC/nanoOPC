# Reproduced OPC & ILT Academic Papers

> [中文说明](README.zh-CN.md) · [BibTeX Database](REFERENCES.bib) · [Full Reference Ledger](../docs/REFERENCES.md) · [Python API Reference](../docs/en/api_reference.md)

Every script in `papers/` reproduces a peer-reviewed OPC or ILT paper using **only** the public `nanoopc` Python SDK (`OpticalModel`, `run_opc`, `run_ilt`, `nanoopc.ops`, `nanoopc.templates`). All bibliographic metadata (authors, venues, pages, DOIs) is CrossRef-verified, and every algorithmic equation in code carries an inline `[citekey] §Section, Eq. (X) / Alg. Y` comment traceable to [`REFERENCES.bib`](REFERENCES.bib).

## Index of Reproduced Papers

| Script | Paper & Authors | Venue & Year | Citation Key(s) & DOI | Core nanoOPC Public APIs Exercised |
| :--- | :--- | :--- | :--- | :--- |
| [`reproduce_diffopc.py`](reproduce_diffopc.py) | **DiffOPC**: Differentiable Edge-based OPC — G. Chen, H. Yang, H. M. Ren, B. Yu, D. Z. Pan | ICCAD 2024, pp. 1–9 | `[chen2024diffopc]` [`10.1145/3676536.3676764`](https://doi.org/10.1145/3676536.3676764) | `run_opc`, `fragmentation="diff_opc"`, `EdgeIteration.segment_gradient`, `ops.AdamOptimizer` |
| [`reproduce_curvyilt.py`](reproduce_curvyilt.py) | **CurvyILT**: GPU-Accelerated ILT Towards High Quality Curvy Mask Generation — H. Yang, H. Ren | ISPD 2025, pp. 42–50 | `[yang2025curvyilt]` [`10.1145/3698364.3705343`](https://doi.org/10.1145/3698364.3705343) | `ops.curvilinear_retarget`, `ops.curvilinear_morph_filter` (exact VJP), `ops.high_freq_loss_and_grad`, `mask_complexity` (MSA/MSD) |
| [`reproduce_a2ilt.py`](reproduce_a2ilt.py) | **A2-ILT**: GPU Accelerated ILT with Spatial Attention Mechanism — Q. Wang, B. Jiang, M. D. F. Wong, E. F. Y. Young | DAC 2022, pp. 967–972 | `[wang2022a2ilt]` [`10.1145/3489517.3530579`](https://doi.org/10.1145/3489517.3530579) | `ops.spatial_attention_map`, `OpticalModel.litho_loss_and_grad(..., power=4.0)`, `ops.binarization_loss_and_grad` |
| [`reproduce_multilevel_ilt.py`](reproduce_multilevel_ilt.py) | **Multi-Level ILT** & **OpenILT** — S. Sun, F. Yang, B. Yu, L. Shang, X. Zeng; S. Zheng, B. Yu, M. D. F. Wong | DAC 2023, pp. 1–6; ASICON 2023, pp. 1–4 | `[sun2023multilevel]` [`10.1109/DAC56929.2023.10247704`](https://doi.org/10.1109/DAC56929.2023.10247704), `[zheng2023openilt]` [`10.1109/ASICON58565.2023.10396314`](https://doi.org/10.1109/ASICON58565.2023.10396314) | `run_ilt(..., initial_mask=coarse)`, `OpticalModel.resample_field`, `ops.box_filter` / `box_filter_vjp`, `ops.curvature_loss_and_grad` |
| [`reproduce_gpu_levelset.py`](reproduce_gpu_levelset.py) | **GPU-Enabled Level-Set ILT** — Z. Yu, G. Chen, Y. Ma, B. Yu | DATE 2021, pp. 1835–1838; IEEE TCAD 42(2), pp. 594–605, 2023 | `[yu2023gpulevelset]` [`10.1109/TCAD.2022.3175939`](https://doi.org/10.1109/TCAD.2022.3175939), `[yu2021gpulevelset]` [`10.23919/DATE51398.2021.9474212`](https://doi.org/10.23919/DATE51398.2021.9474212) | `ops.signed_distance_field` (Rust EDT), `ops.gradient_magnitude`, `ops.SACGOptimizer`, `ops.reinitialize_sdf`, `ops.block_max_filter` |
| [`reproduce_ctm_sraf.py`](reproduce_ctm_sraf.py) | **CTM-SRAF**: Continuous Transmission Mask-Based Constraint-Aware SRAF Generation — Z. Yu, P. Liao, Y. Ma, B. Yu, M. D. F. Wong | IEEE TCAD 42(10), pp. 3402–3411, 2023 | `[yu2023ctmsraf]` [`10.1109/TCAD.2023.3239559`](https://doi.org/10.1109/TCAD.2023.3239559) | `ops.sraf_safe_region`, `ops.select_sraf_seeds` (0-1 IQP), `ops.evolve_sraf_boxes`, `ops.filter_printable_srafs`, `OpticalModel.boxes_to_polygons` |
| [`reproduce_second_order_ilt.py`](reproduce_second_order_ilt.py) | **Scalable 2nd-Order ILT** — S. Zheng, Z. Yu, B. Yu, M. Wong | DATE 2026, pp. 1–7 | `[zheng2026ilt2ndopt]` [`10.23919/DATE69613.2026.11539366`](https://doi.org/10.23919/DATE69613.2026.11539366) | `ops.HutchinsonSecondOrderOptimizer` (Rademacher HVP + sign/clip gradient modulation), `OpticalModel.litho_loss_and_grad` |
| [`reproduce_neural_ilt_coopt.py`](reproduce_neural_ilt_coopt.py) | **Neural-ILT / Neural-ILT 2.0** & **GAN-OPC** — B. Jiang et al.; H. Yang et al. | ICCAD 2020 / IEEE TCAD 41(8), 2022; DAC 2018 / IEEE TCAD 39(10), 2020 | `[jiang2022neuralilt2]` [`10.1109/TCAD.2021.3109556`](https://doi.org/10.1109/TCAD.2021.3109556), `[yang2020ganopc]` [`10.1109/TCAD.2019.2939329`](https://doi.org/10.1109/TCAD.2019.2939329) | `OpticalModel.litho_loss_and_grad(..., power=4.0)`, `run_ilt(..., initial_mask=pre)`, `make_torch_litho_layer` |

## Quick Start

Run any single paper reproduction directly from the repository root:

```bash
python papers/reproduce_diffopc.py --output-dir out/diffopc
python papers/reproduce_curvyilt.py --output-dir out/curvyilt
python papers/reproduce_a2ilt.py --output-dir out/a2ilt
python papers/reproduce_multilevel_ilt.py --output-dir out/multilevel
python papers/reproduce_gpu_levelset.py --output-dir out/gpu_levelset
python papers/reproduce_ctm_sraf.py --output-dir out/ctm_sraf
python papers/reproduce_second_order_ilt.py --output-dir out/second_order
python papers/reproduce_neural_ilt_coopt.py --output-dir out/neural_ilt
```

Run the unified 11-method benchmark on physically calibrated paired `(optical model + layout)` templates or canonical OASIS layouts:

```bash
# Paired model+layout templates (recommended)
python papers/benchmark_papers.py --templates iccad13_m1_193i via_array_193i_quasar

# Canonical OASIS benchmarks
python papers/benchmark_papers.py --layouts l_corner.oas m1_benchmark.oas --pixel-nm 6.0
```

## Measured Benchmark Results

Measured on Apple Silicon CPU (Rust release core with exact band-limited sub-grid SOCS FFTs, shared mask spectra, same-defocus corner folding, and Rust-native `ops`):

### `iccad13_m1_193i` — 32 nm M1 Clip (193i NA=1.35 Annular, k1=0.39, 200×216 @ 4 nm, 24 SOCS kernels, 3 corners)

| Method | L2 (px) | PVB (nm²) | Mean EPE (nm) | EPE Violations | MSA (nm²) | #Shots | Runtime |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `builtin: mbopc_intensity` | 1396 → 505 | 9168 | 1.50 | 5/82 | 10400 | 68 | **29 ms** |
| `builtin: ilt_mosaic` | 1396 → 823 | 5888 | 4.80 | 43/82 | 16 | 357 | **59 ms** |
| `builtin: ilt_levelset` | 1396 → 376 | 7216 | 2.69 | 14/82 | 10464 | 138 | **56 ms** |
| `paper: DiffOPC (ICCAD'24)` | 1371 → 599 | 6720 | 4.52 | 48/82 | 10896 | 54 | **146 ms** |
| `paper: CurvyILT (ISPD'25)` | 1371 → 555 | 6112 | 3.41 | 27/76 | 64 | 554 | **141 ms** |
| `paper: A2-ILT (DAC'22)` | 1371 → 533 | 6944 | 3.91 | 34/76 | 1216 | 162 | **112 ms** |
| `paper: Multi-Level ILT (DAC'23)` | 1371 → 383 | 5584 | 3.42 | 24/76 | 144 | 442 | **126 ms** |
| `paper: GPU-LevelSet (TCAD'23)` | 1371 → 329 | 7312 | 3.07 | 20/76 | 10272 | 166 | **101 ms** |
| `paper: CTM-SRAF (TCAD'23)` | 1371 → 294 | 7264 | 2.48 | 14/76 | 192 | 234 | **75 ms** |
| `paper: 2nd-Order ILT (DATE'26)` | 1371 → 331 | 6288 | 2.87 | 19/76 | 16 | 376 | **94 ms** |
| `paper: Neural-ILT CoOpt (TCAD'22)` | 1371 → 964 | 6992 | 6.53 | 57/76 | 16 | 92 | **81 ms** |

### `via_array_193i_quasar` — 32 nm Contact/Via Array (193i Quasar, k1=0.49, 5 nm, 3 corners)

| Method | L2 (px) | PVB (nm²) | Mean EPE (nm) | EPE Violations | MSA (nm²) | #Shots | Runtime |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `builtin: mbopc_intensity` | 884 → 242 | 5800 | 1.33 | 0/56 | 6350 | 16 | **6 ms** |
| `builtin: ilt_mosaic` | 884 → 227 | 4425 | 1.73 | 2/56 | 950 | 327 | **35 ms** |
| `builtin: ilt_levelset` | 884 → 242 | 6300 | 2.57 | 10/56 | 6300 | 41 | **33 ms** |
| `paper: DiffOPC (ICCAD'24)` | 884 → 233 | 6350 | 1.80 | 3/56 | 6000 | 20 | **112 ms** |
| `paper: CurvyILT (ISPD'25)` | 884 → 256 | 3850 | 4.13 | 20/56 | 475 | 362 | **92 ms** |
| `paper: A2-ILT (DAC'22)` | 884 → 238 | 5400 | 1.35 | 0/56 | 325 | 138 | **83 ms** |
| `paper: Multi-Level ILT (DAC'23)` | 884 → 226 | 5400 | 1.88 | 8/56 | 125 | 242 | **83 ms** |
| `paper: GPU-LevelSet (TCAD'23)` | 884 → 232 | 6500 | 0.93 | 0/56 | 6150 | 68 | **72 ms** |
| `paper: CTM-SRAF (TCAD'23)` | 884 → 223 | 5725 | 1.78 | 4/56 | 325 | 106 | **55 ms** |
| `paper: 2nd-Order ILT (DATE'26)` | 884 → 221 | 4825 | 1.48 | 0/56 | 25 | 255 | **67 ms** |
| `paper: Neural-ILT CoOpt (TCAD'22)` | 884 → 367 | 5675 | 4.60 | 31/56 | 25 | 145 | **59 ms** |

## Citation Policy

Every reproduced script attaches structured `PaperCitation` objects directly to `RunResult.solver_metadata.citations` and exports BibTeX via `nanoopc.export_bibtex()`. When adding a new reproduction:
1. Verify all bibliographic fields (authors, venue, volume/issue, pages, DOI) via CrossRef or the published PDF.
2. Add the BibTeX entry to both [`papers/REFERENCES.bib`](REFERENCES.bib) and [`docs/references.bib`](../docs/references.bib), and register the usage scope in [`docs/REFERENCES.md`](../docs/REFERENCES.md).
3. Annotate every algorithmic formula in code with `# [citekey] §Section, Eq. (X) / Alg. Y`.
