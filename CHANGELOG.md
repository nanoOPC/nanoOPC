# Changelog

All notable changes to **nanoOPC** are documented in this file.

## [0.5.0] - 2026-12-06

### Performance (Exact Zero-Approximation Acceleration)
- **Exact Band-Limited Sub-Grid SOCS Engine** (`crates/nanoopc-core/src/optics/mod.rs`): Exploits finite optical pupil bandwidth ($4K + 1 \le N_s \le N$) to run per-kernel forward and adjoint 2D FFTs on compact 5-smooth sub-grids with `< 1e-11` error vs full-grid FFT (`bandlimited_subgrid_matches_full_grid_forward_and_adjoint`).
- **Zero-Full-Transpose Band-Limited Real 2D FFT** (`crates/nanoopc-core/src/optics/fft2d.rs`): Packs two real rows per complex 1D FFT and exploits Hermitian conjugate symmetry so only active frequency columns undergo 1D transforms, eliminating nested Rayon contention and per-kernel heap allocations.
- **Same-Defocus Corner Deduplication & Fused Multi-Corner Adjoint** (`crates/nanoopc-core/src/optics/mod.rs`, `metrology.rs`, `solvers/ilt.rs`, `crates/nanoopc-py/src/lib.rs`): Shares one mask spectrum across process corners, derives identical-defocus corners via exact dose scaling (zero extra FFTs), folds their gradients in the backward pass, parallelizes resist/loss evaluation, and eliminates redundant NumPy array copies via `owned_vec_to_pyarray2`.
- **Rust-Native `nanoopc-core::ops`** (`crates/nanoopc-core/src/ops.rs`, `python/nanoopc/ops.py`): Moves exact linear-time 2D Felzenszwalb–Huttenlocher EDT/SDF (**645×–830×** faster), Godunov PDE reinitialization, mean-curvature flow, differentiable morphological dilation/erosion + exact VJP, $O(N)$ separable box filter + VJP, TV loss/grad, and mask complexity metrics (MSA, MSD, #Shots) into compiled Rust.
- **Measured CPU Speedups** (Apple Silicon, Rust release, 24 SOCS kernels, 3 corners): `signed_distance_field` (`200×216`) **235.59 ms → 0.36 ms (645×)**; `litho_loss_and_grad` (`200×216`) **16.01 ms → 1.41 ms (11.4×)**; `simulate_corners` (`800×810` @ 1 nm) **~260 ms → 2.14 ms (~120×)**; `litho_loss_and_grad` (`800×810` @ 1 nm) **~580 ms → 7.01 ms (~83×)**; `ilt_mosaic` (25 iters, `200×216`) **611.0 ms → 72.5 ms (8.4×)**.

### Research SDK & Paired Templates
- **Paired Optical Model + Layout Templates (`nanoopc.templates`)**: Added 8 physically $k_1$-calibrated `(optical/resist/corner model + matched layout + grid/EPE/MRC)` templates (`iccad13_m1_193i`, `via_array_193i_quasar`, `canonical_l_corner_193i`, `canonical_m1_193i`, `canonical_sram_193i`, `iso_dense_193dry_dipole`, `sky130_inv1_li1_krf248`, `sky130_inv1_poly_krf248`), exposed across Python SDK (`list_templates`, `load_template`, `register_template`), CLI (`nanoopc template list/inspect/export/run`), and MCP (`list_templates`, `inspect_template`, `run_template`, `nanoopc://templates`).
- **Differentiable Research Operators (`nanoopc.ops`)**: Added `sigmoid_mask`/`inverse_sigmoid_mask`, `box_filter`/`box_filter_vjp`, `disc_kernel`, `dilate`/`erode`/`opening`/`closing` (with exact VJP), `curvilinear_retarget`, `curvilinear_morph_filter`, `spatial_attention_map`, `tv_loss_and_grad`, `binarization_loss_and_grad`, `high_freq_loss_and_grad`, `curvature_loss_and_grad`, `signed_distance_field`, `reinitialize_sdf`, `mean_curvature_flow`, `gradient_magnitude`, `block_max_filter`, `AdamOptimizer`, `SACGOptimizer`, `HutchinsonSecondOrderOptimizer`, `sraf_safe_region`, `select_sraf_seeds`, `evolve_sraf_boxes`, `filter_printable_srafs`, and `mask_complexity`.
- **Extended `OpticalModel` & Callback APIs**: Added `ForwardCache` (`forward_with_vjp`), fused `litho_loss_and_grad` ($L_2$/$L_p$, PVBand, spatial attention), `simulate_corners`, `world_to_grid`/`grid_to_world`, `sample_field`, `resample_field`, `boxes_to_polygons`, batched PyTorch `make_torch_litho_layer`, `EdgeIteration.segment_gradient`, `run_ilt(..., initial_mask=...)`, public `check_mask_rules`, and `RunResult.mask_complexity()`.

### Dedicated Academic Paper Reproductions (`papers/`)
- Created top-level [`papers/`](papers/README.md) with [`papers/README.md`](papers/README.md), [`papers/README.zh-CN.md`](papers/README.zh-CN.md), CrossRef-verified [`papers/REFERENCES.bib`](papers/REFERENCES.bib), unified benchmark runner [`papers/benchmark_papers.py`](papers/benchmark_papers.py), and 8 fully cited reproductions with per-equation inline comments:
  - **DiffOPC** (ICCAD 2024, `DOI: 10.1145/3676536.3676764`)
  - **CurvyILT** (ISPD 2025, `DOI: 10.1145/3698364.3705343`)
  - **A2-ILT** (DAC 2022, `DOI: 10.1145/3489517.3530579`)
  - **Multi-Level ILT / OpenILT** (DAC 2023, `DOI: 10.1109/DAC56929.2023.10247704`; ASICON 2023, `DOI: 10.1109/ASICON58565.2023.10396314`)
  - **GPU-Enabled Level-Set ILT** (DATE 2021 / IEEE TCAD 2023, `DOI: 10.1109/TCAD.2022.3175939`)
  - **CTM-SRAF** (IEEE TCAD 2023, `DOI: 10.1109/TCAD.2023.3239559`)
  - **Scalable 2nd-Order ILT** (DATE 2026, `DOI: 10.23919/DATE69613.2026.11539366`)
  - **Neural-ILT / GAN-OPC Co-Optimization** (ICCAD 2020 / IEEE TCAD 2022 `DOI: 10.1109/TCAD.2021.3109556`; DAC 2018 / IEEE TCAD 2020 `DOI: 10.1109/TCAD.2019.2939329`)

### Documentation, SEO & GEO
- Added complete bilingual Python SDK / CLI / MCP API references ([`docs/en/api_reference.md`](docs/en/api_reference.md), [`docs/zh-CN/api_reference.md`](docs/zh-CN/api_reference.md)) and upgraded `README.md` / `README.zh-CN.md` with comparison matrices, measured speedup tables, and FAQs.
- Added GEO & academic discovery assets: [`llms.txt`](llms.txt), [`docs/llms-full.txt`](docs/llms-full.txt), [`CITATION.cff`](CITATION.cff), enriched PyPI metadata in `pyproject.toml`, and Open Graph / JSON-LD (`SoftwareSourceCode`) metadata in the local browser viewer.

## [0.4.0] - 2026-04-01

- Added callback-based Python `run_opc` and `run_ilt` APIs, full-layout tiled OPC (`solve tiled` / `run_tiled_solver`) with cross-seam verification, browser layout review (`nanoopc web`), DiffOPC midpoint fragmentation, and baseline max-EPE MEP placement.
