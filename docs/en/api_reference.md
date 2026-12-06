# nanoOPC Python SDK, CLI & MCP API Reference

> [简体中文 API 手册](../zh-CN/api_reference.md) · [Developer Guide](developer_guide.md) · [Reproduced Papers](../../papers/README.md) · [Reference Ledger](../REFERENCES.md)

This document is the complete public API reference for **nanoOPC** (`v0.5.0`), covering the Rust-backed Python SDK (`nanoopc`), differentiable research operators (`nanoopc.ops`), paired model+layout benchmark templates (`nanoopc.templates`), CLI (`nanoopc`), and MCP JSON-RPC 2.0 server (`nanoopc-mcp`).

---

## Table of Contents

1. [Optical Modeling & Differentiable Adjoints (`nanoopc.models`)](#1-optical-modeling--differentiable-adjoints)
2. [Paired Model + Layout Templates (`nanoopc.templates`)](#2-paired-model--layout-templates)
3. [Layout I/O & Geometry Interop (`nanoopc.layout`)](#3-layout-io--geometry-interop)
4. [Callback Solvers: `run_opc` & `run_ilt` (`nanoopc.callbacks`)](#4-callback-solvers-run_opc--run_ilt)
5. [Built-in Solvers, Plugins, MRC & Citations (`nanoopc.solvers`)](#5-built-in-solvers-plugins-mrc--citations)
6. [Research Operators, Optimizers & Complexity (`nanoopc.ops`)](#6-research-operators-optimizers--complexity)
7. [Full-Layout Tiled OPC (`nanoopc.tiling`)](#7-full-layout-tiled-opc)
8. [Result & Metadata Types (`nanoopc.types`)](#8-result--metadata-types)
9. [CLI & MCP Interface Summary](#9-cli--mcp-interface-summary)

---

## 1. Optical Modeling & Differentiable Adjoints

### `optical_preset(name: str = "arf_193_immersion") -> dict[str, Any]`
Returns a validated physical optical, resist, and process-corner dictionary.

Built-in presets (`OPTICAL_PRESETS`):
- `"arf_193_immersion"` — 193 nm ArF immersion, `NA = 1.35`, `n_imm = 1.44`, Annular `(0.55, 0.85)`, 24 SOCS kernels, 3 process corners (`nominal`, `outer_overdose`, `inner_defocus_underdose`).
- `"arf_193_dry"` — 193 nm ArF dry, `NA = 0.85`, Annular illumination.
- `"krf_248"` — 248 nm KrF DUV, `NA = 0.70`, Conventional/Annular illumination.
- `"gaussian_teaching"` — Analytical Gaussian PSF for teaching & rapid debugging.

### `class OpticalModel(roi, *, pixel_nm=6.0, halo_nm=140.0, params=None)`
Compiled Rust Hopkins/SOCS, Abbe, or Gaussian simulator bound to a physical nanometer `GridSpec`. Uses exact band-limited sub-grid SOCS evaluation (`4*K + 1 <= sub_N <= N`, `< 1e-11` parity vs full-grid FFT), zero-full-transpose 2-row Hermitian real FFTs, and exact same-defocus corner reuse.

| Property / Method | Signature & Contract |
| :--- | :--- |
| `.shape` | `tuple[int, int]` — `(ny, nx)` raster grid dimensions. |
| `.nx`, `.ny`, `.pixel_nm`, `.nominal_threshold` | Grid dimensions, pixel pitch in nm, and nominal resist threshold. |
| `.corners`, `.num_corners` | Tuple of configured process corner dicts and count (index 0 = nominal, 1 = outer, 2 = inner). |
| `.socs_summary(corner_idx=0)` | Returns `dict` with `num_kernels`, `total_energy`, `retained_energy`, `energy_ratio`, `eigenvalues`, `source_points`. |
| `.rasterize(polygons, supersample=2)` | Scanline-rasterizes nanometer polygons onto `(ny, nx)` `float64` array in `[0, 1]`. |
| `.simulate(mask, corner_idx=0)` | Exact forward aerial intensity $I_c(x, y)$ at `corner_idx`. |
| `.simulate_corners(mask)` | Simulates all process corners sharing **one** mask FFT and reusing identical-defocus corners via exact dose scaling. |
| `.adjoint(mask, grad_aerial, corner_idx=0)` | Exact analytical VJP $\partial L / \partial M$ given $\partial L / \partial I_c$. |
| `.forward_with_vjp(mask, corner_idx=0)` | Returns `(aerial, vjp_fn)` caching Rust coherent fields (`ForwardCache`) so `vjp_fn(grad_aerial)` computes exact adjoint without redoing forward FFTs. |
| `.litho_loss_and_grad(mask, target, *, resist_steepness=35.0, nominal_weight=1.0, pvb_weight=0.0, corner_weight=0.0, power=2.0, spatial_weight=None)` | Fused Rust multi-corner differentiable lithography loss + exact analytical adjoint returning `LithoGradient`. Supports $L_2$ (`power=2.0`, MOSAIC/CurvyILT/DiffOPC) and $L_4$ (`power=4.0`, A2-ILT/Neural-ILT), PVBand $\|Z_{\text{out}} - Z_{\text{in}}\|_2^2$, and spatial attention map `spatial_weight`. Shares one mask FFT and folds same-defocus corners in both forward and backward passes. |
| `.resist_response(intensity, *, steepness=35.0)` | Returns `(Z, dZ/dI)` for sigmoid resist $Z = \sigma(\theta_z (I - I_{\text{th}}))$. |
| `.prepare_target(polygons, config=None, *, epe_tolerance_nm=4.0, reference_cd_nm=90.0)` | Segments target polygons and places fixed MEPs once; returns `(segmentation, target_binary)`. |
| `.evaluate_mask(mask, target_binary, segmentation, *, epe_tolerance_nm=4.0, reference_cd_nm=90.0)` | Evaluates multi-corner L2, PVBand, signed EPE, NILS, and EPE violations; returns `(summary, meps, nominal_aerial)`. |
| `.extract_contours(field, threshold, simplify_tol_nm=1.5)` | Marching-squares + Ramer–Douglas–Peucker contour vectorization in physical nm. |
| `.mask_polygons(mask, *, dbu_nm=1.0)` | Vectorizes mask at 0.5 preserving holes on integer DBU grid. |
| `.world_to_grid(points_nm)` / `.grid_to_world(rows_cols)` | Exact inverse transforms between physical `(x_nm, y_nm)` and continuous `(row, col)` pixel-center coordinates. |
| `.sample_field(field, points_nm)` | Bilinear interpolation of any 2D grid field at `(x_nm, y_nm)` coordinates. |
| `.resample_field(field, source_grid, *, clip_range=None)` | Physical-nm bilinear resampling between coarse and fine `OpticalModel` grids for Multi-Level ILT (`[sun2023multilevel]`). |
| `.boxes_to_polygons(boxes_px)` | Converts integer pixel boxes `(r0, r1, c0, c1)` to physical nanometer rectangle polygons for OASIS/GDSII export or MRC checking. |

### `class LithoGradient`
Dataclass returned by `OpticalModel.litho_loss_and_grad`:
- `loss: float`
- `grad_mask: FloatArray2D`
- `nominal_intensity: FloatArray2D`
- `nominal_resist: FloatArray2D`
- `nominal_resist_derivative: FloatArray2D`
- `outer_resist: FloatArray2D | None`
- `inner_resist: FloatArray2D | None`

### `make_torch_litho_layer(model: OpticalModel, corner_idx: int = 0) -> torch.nn.Module`
PyTorch `autograd.Function` bridge wrapping Rust SOCS forward + cached analytical adjoint. Accepts unbatched `(ny, nx)` or batched `(..., ny, nx)` tensors (e.g., `(B, 1, H, W)` for GAN-OPC / Neural-ILT / DevelSet).

---

## 2. Paired Model + Layout Templates

Physical OPC/ILT benchmarking requires **matched** optical models and layouts (wavelength, NA, illumination, resist threshold, defocus/dose corners, pixel pitch, reference CD, EPE tolerance, and MRC rules).

### `list_templates(*, include_unavailable=False) -> list[BenchmarkTemplate]`
### `load_template(template_id: str) -> BenchmarkTemplate`
### `register_template(template: BenchmarkTemplate, *, overwrite=False) -> BenchmarkTemplate`

Built-in calibrated templates (`8` total):

| Template ID | Node & Lithography Regime | Optical Model | Pixel / CD / EPE Tol | $k_1$ |
| :--- | :--- | :--- | :--- | ---: |
| `iccad13_m1_193i` | 32 nm M1 (ICCAD-2013 style) | 193i NA=1.35 Annular `(0.60, 0.90)` | 4 nm / 56 nm / 4 nm | 0.39 |
| `via_array_193i_quasar` | 32 nm Contact / Via Array | 193i NA=1.35 Quasar `(0.55, 0.90, 30°)` | 5 nm / 70 nm / 4 nm | 0.49 |
| `canonical_l_corner_193i` | 45 nm L-Corner | 193i NA=1.35 Annular `(0.55, 0.85)` | 6 nm / 80 nm / 4 nm | 0.56 |
| `canonical_m1_193i` | 45 nm M1 Benchmark Clip | 193i NA=1.35 Annular `(0.55, 0.85)` | 6 nm / 80 nm / 4 nm | 0.56 |
| `canonical_sram_193i` | 45 nm 6T-SRAM Dense Clip | 193i NA=1.35 Annular `(0.55, 0.85)` | 6 nm / 70 nm / 4 nm | 0.49 |
| `iso_dense_193dry_dipole` | 65 nm Iso-Dense Pitch | 193 dry NA=0.85 X-Dipole | 6 nm / 72 nm / 5 nm | 0.32 |
| `sky130_inv1_li1_krf248` | SKY130 130 nm `inv_1` `li1` (`67/20`) | 248 nm KrF NA=0.70 VTR | 12 nm / 170 nm / 12 nm | 0.48 |
| `sky130_inv1_poly_krf248` | SKY130 130 nm `inv_1` `poly` (`66/20`) | 248 nm KrF NA=0.70 Annular | 10 nm / 150 nm / 10 nm | 0.42 |

`BenchmarkTemplate` methods:
- `.k1` — Rayleigh resolution factor $k_1 = \text{CD} \cdot \text{NA} / \lambda$.
- `.optical_config(overrides=None)` / `.solver_config(overrides=None)` — Returns matched deep-merged config dicts.
- `.load_clip()` — Loads or materializes the paired `LayoutClip`.
- `.evaluate_baseline()` — Evaluates unoptimized target on the calibrated optical model.
- `.run_solver(solver="ilt_mosaic", *, optical_overrides=None, solver_overrides=None, progress_cb=None)` — Runs any built-in or registered solver.
- `.export_layout(path)` — Writes the paired layout to `.oas` or `.gds`.

---

## 3. Layout I/O & Geometry Interop

- `inspect_layout(path) -> dict` — Returns format (`oasis`/`gds`), `dbu_nm`, cells, layers, bounding box.
- `load_layout(path, *, top_cell=None, layer="1/0", roi=None, include_context=True) -> LayoutClip` — Loads target layer polygons & optional context layers via Rust `layouttk`.
- `from_layouttk(source, *, layer="1/0", top_cell=None, dbu_nm=1.0, roi=None) -> LayoutClip` — Zero-file interop from in-memory `layouttk.Layout`, `Region`, or `PolygonBatch`.
- `create_canonical_layout(pattern, path, *, layer="1/0")` — Generates canonical OASIS/GDSII teaching layouts (`l_corner`, `line_end`, `t_junction`, `contact_array`, `sram_clip`, `m1_benchmark`).
- `parse_layer_spec(spec) -> tuple[int, int]`
- `polygons_to_numpy(polygons)` / `polygons_from_numpy(arrays)`

---

## 4. Callback Solvers: `run_opc` & `run_ilt`

Write only the per-iteration update function; nanoOPC handles optical compilation, target preparation, MRC backoff, metric tracking, best-iterate selection, and OASIS export.

### `run_opc(source, update=None, *, iterations=None, optical=None, solver_config=None, initial_bias_nm=0.0, objective=None, stop_on_tolerance=True, enforce_mrc=True, keep_best=True, progress_cb=None, name=None, citations=None) -> RunResult`
`update(state: EdgeIteration) -> ArrayLike | None` returns per-segment displacement increments in nm (or `None` to stop).

Key `EdgeIteration` attributes & methods:
- `.iteration`, `.model`, `.target`, `.mask`, `.intensity`, `.metrics`, `.segments`, `.bias_nm`, `.meps`, `.target_polygons`, `.mask_polygons`, `.mrc_report`
- `.segment_epe_nm`, `.segment_mean(values)`, `.mep_epe_nm`, `.mep_intensity`, `.mep_threshold`, `.mep_slope`, `.mep_has_crossing`
- `.segment_midpoints_nm`, `.current_segment_midpoints_nm`, `.segment_normals`, `.segment_lengths_nm`
- `.sample_at_segments(field, *, shifted=True)` — Bilinearly samples any 2D field at segment midpoints.
- `.segment_gradient(*, nominal_weight=1.0, pvb_weight=0.0, corner_weight=0.0, epe_weight=0.0, epe_band_px=2, epe_steepness=35.0, resist_steepness=35.0, samples_per_segment=3)` — Exact DiffOPC Algorithm 4 mask-to-edge gradient projection (`[chen2024diffopc]`).

### `run_ilt(source, update, *, iterations=None, optical=None, solver_config=None, objective=None, keep_best=True, progress_cb=None, initial_mask=None, name=None, citations=None) -> RunResult`
`update(state: PixelIteration) -> ArrayLike | None` returns the next continuous mask in `[0, 1]` (or `None` to stop). `initial_mask` accepts a 2D array, a prior `RunResult` (automatically resampled in physical nm), or a callable `(model, target) -> mask`.

Key `PixelIteration` attributes & methods:
- `.iteration`, `.model`, `.target`, `.mask`, `.intensity`, `.resist`, `.resist_derivative`, `.gradient`, `.corner_intensities`, `.metrics`
- `.litho_gradient(*, resist_steepness=None, nominal_weight=1.0, pvb_weight=0.0, corner_weight=0.0, power=2.0, spatial_weight=None) -> LithoGradient`

---

## 5. Built-in Solvers, Plugins, MRC & Citations

- `list_solvers() -> list[SolverMetadata]` — Lists `rule_opc`, `mbopc_epe`, `mbopc_intensity`, `ilt_pixel`, `ilt_mosaic`, `ilt_levelset`, plus registered Python plugins.
- `default_solver_config(solver="mbopc_epe") -> dict`
- `run_solver(source, *, solver="mbopc_epe", optical=None, solver_config=None, layer="1/0", top_cell=None, roi=None, progress_cb=None) -> RunResult`
- `register_solver(cls_or_instance)` / `class BaseSolver` — Register custom Python solver plugins usable across SDK, CLI, and MCP.
- `segment_polygons(polygons, config=None) -> dict`
- `reconstruct_polygons(segmentation, shifts_nm, grid_snap_nm=1.0) -> list[Polygon]`
- `check_mask_rules(polygons, *, min_width_nm=28.0, min_space_nm=28.0, target_polygon_count=None) -> dict` — Exact integer-DBU width/space/topology MRC check.
- `list_citations() -> list[PaperCitation]` / `export_bibtex(keys=None) -> str`

---

## 6. Research Operators, Optimizers & Complexity (`nanoopc.ops`)

All compute-heavy raster operators (`signed_distance_field`, `reinitialize_sdf`, `mean_curvature_flow`, `dilate`/`erode` + VJP, `box_filter` + VJP, `tv_loss_and_grad`, `mask_complexity`) execute in compiled Rust (`nanoopc-core::ops`).

### Mask Parameterizations & Filters
| Function | Mathematical Definition & Citation |
| :--- | :--- |
| `sigmoid_mask(latent, *, steepness=6.0, offset=0.0)` | $M = \sigma(\beta (P - \text{offset}))$, returns `(M, dM/dP)` (`[poonawala2007ilt]`, `[yang2025curvyilt]`). |
| `inverse_sigmoid_mask(mask, *, steepness=6.0, offset=0.0, eps=0.05)` | Exact inverse of `sigmoid_mask` for warm-start latent initialization. |
| `box_filter(field, kernel_size=3, *, pad_mode="zero")` | $O(N)$ separable Rust box filter matching `avg_pool2d` (`[sun2023multilevel]`, `[zheng2023openilt]`). |
| `box_filter_vjp(grad_out, kernel_size=3, *, pad_mode="zero")` | Exact transpose VJP of `box_filter`. |

### Differentiable Morphology (`[yang2025curvyilt]`, `[wang2022a2ilt]`)
| Function | Description |
| :--- | :--- |
| `disc_kernel(radius_px)` | Boolean disc structuring element of shape `(2r+1, 2r+1)`. |
| `dilate(field, kernel, *, return_vjp=False)` / `erode(...)` | Rust grayscale morphological dilation/erosion with exact argmax/argmin subgradient VJP (`[yang2025curvyilt]` Alg. 2). |
| `opening(field, kernel, *, return_vjp=False)` / `closing(...)` | Differentiable opening (`dilate(erode(x))`) and closing (`erode(dilate(x))`). |
| `curvilinear_retarget(target, radius_px=2, *, concave_radius_px=None)` | CurvyILT Alg. 1 CDR: $\text{Open}(Z^*) + \text{Close}(Z^*) - Z^*$. |
| `curvilinear_morph_filter(mask, radius_px=2)` | CurvyILT Alg. 3 differentiable mask cleaner returning `(M_eff, vjp_fn)`. |
| `spatial_attention_map(target, *, erode_radius_px=1, dilate_radii_px=(2,4,6), base_weight=0.2, normalize=True)` | A2-ILT multi-band morphological spatial attention map (`[wang2022a2ilt]` §III-B). |

### Regularizers (return `(loss, grad)`)
- `tv_loss_and_grad(mask, *, eps=1e-4)` — Rust isotropic smoothed Total Variation.
- `binarization_loss_and_grad(mask)` — $\sum M(1 - M)$ and gradient $1 - 2M$.
- `high_freq_loss_and_grad(mask, *, cutoff_ratio=0.35)` — CurvyILT Eq. 14 Fourier high-frequency penalty.
- `curvature_loss_and_grad(field)` — OpenILT discrete 3×3 curvature energy (`[zheng2023openilt]`).

### Level-Set Primitives (`[shen2009levelset]`, `[yu2023gpulevelset]`, `[felzenszwalb2012edt]`)
- `signed_distance_field(binary_mask)` — Exact Rust linear-time 2D Felzenszwalb–Huttenlocher EDT (**~650×–830× faster** than pure Python).
- `reinitialize_sdf(phi, *, steps=4, dt=0.35, clamp_px=25.0)` — Rust Godunov upwind PDE reinitialization.
- `mean_curvature_flow(phi, *, clamp=2.0)` — Rust mean curvature term $\kappa |\nabla \phi|$.
- `gradient_magnitude(field)` — Central-difference $|\nabla \phi|$ (`[yu2023gpulevelset]` Eq. 10).
- `block_max_filter(mask, factor=2)` — Irregular warm-start cleanup (`[yu2023gpulevelset]` §III-E).

### Optimizers (all implement `delta = opt.step(grad, ...)` for `x = x - delta`)
- `AdamOptimizer(lr=0.1, beta1=0.9, beta2=0.999, eps=1e-8)` (`[kingma2014adam]`).
- `SACGOptimizer(lr=1.0, momentum=0.25, cfl_step=None)` — Self-Adaptive Conjugate Gradient (PRP–FR hybrid) + momentum + CFL normalization (`[yu2023gpulevelset]` Eqs. 15–20).
- `HutchinsonSecondOrderOptimizer(lr=0.1, beta1=0.9, beta2=0.99, hessian_interval=8, num_probes=1, fd_eps=1e-3, damping=1e-3, modulation="sign")` — Scalable Rademacher diagonal-Hessian EMA + sign/clip gradient modulation (`[zheng2026ilt2ndopt]` Eqs. 10–16).

### SRAF Generation & Mask Complexity
- `sraf_safe_region(target, *, min_space_px, max_distance_px)` (`[yu2023ctmsraf]` §III-B).
- `select_sraf_seeds(ctm, safe_region, *, min_space_px, seed_size_px=3, min_ctm=0.2, ...)` — 0–1 IQP conflict-free seed selection with exact Theorem 3 line search (`[yu2023ctmsraf]` Alg. 1).
- `evolve_sraf_boxes(ctm, seeds_rc, safe_region, *, threshold_ratio=0.65, min_width_px=2, max_length_px=12, min_space_px=3)` — 4-probe rectangular SRAF shape evolution (`[yu2023ctmsraf]` Eqs. 13–15).
- `filter_printable_srafs(model, main_mask, sraf_boxes, *, corner_idx=1, threshold_margin=0.0)` — Worst-case corner non-printability filter.
- `mask_complexity(mask, pixel_nm) -> dict` — Rust exact `island_count`, `min_shape_area_nm2` (MSA), `min_shape_distance_nm` (MSD), `shot_count` (#Shots), `area_nm2`, `perimeter_nm`.

---

## 7. Full-Layout Tiled OPC

- `run_tiled_solver(source_path, output_path, *, solver="mbopc_intensity", optical=None, solver_config=None, layer="1/0", top_cell=None, tile_size_nm=..., halo_nm=..., max_workers=None) -> dict`
  - Executes parallel core+halo tiling with cross-seam re-solving and full-chip verification (`[liao2022distributedopc]` §3.2; see [TILING.md](../TILING.md)).

---

## 8. Result & Metadata Types

### `class RunResult`
Returned by `run_solver`, `run_opc`, `run_ilt`, and `BenchmarkTemplate.run_solver`:
- Metrics & diagnostics: `metrics_before`, `metrics_after`, `improved`, `total_runtime_ms`, `best_iteration`, `stop_reason`, `history`, `mrc_report`, `socs_summary`, `segmentation`, `segmentation_points`, `meps_before`, `meps_after`
- Raster fields: `target_raster`, `optimized_mask_continuous`, `optimized_mask_binary`, `aerial_before`, `aerial_after`, `aerial_corners_after`
- Vector geometry: `original_polygons`, `optimized_polygons`, `nominal_contour_before`, `nominal_contour_after`, `outer_contour_after`, `inner_contour_after`
- Methods: `mask_complexity()`, `to_json_dict(include_meps=False)`, `to_markdown_report()`, `save_json(path)`, `save_report_markdown(path)`, `save_mask_layout(path)`, `save_comparison_layout(path)`, `save_printed_contour_layout(path)`, `save_opc_review_layout(path)`, `save_replacement_layout(path)`

---

## 9. CLI & MCP Interface Summary

### CLI (`nanoopc`)
```bash
nanoopc describe --json
nanoopc template list --json
nanoopc template inspect iccad13_m1_193i --json
nanoopc template export iccad13_m1_193i out/iccad13_m1.oas
nanoopc template run iccad13_m1_193i --solver ilt_mosaic --output-dir out --json
nanoopc layout inspect <file.oas> --json
nanoopc segment inspect <file.oas> --layer 1/0 --fragmentation diff_opc --json
nanoopc solve run <file.oas> --solver ilt_mosaic --preset arf_193_immersion --embed-opc-review --json
nanoopc solve compare <file.oas> --layer 1/0 --json
nanoopc solve tiled <file.oas> --output stitched.oas --solver mbopc_intensity --json
nanoopc citations bibtex --output references.bib
nanoopc web <file.oas>
nanoopc gui <file.oas>
nanoopc repl --json
nanoopc batch jobs.jsonl
```

### MCP Server (`nanoopc-mcp`, JSON-RPC 2.0 stdio)
Tools: `list_solvers`, `list_citations`, `list_templates`, `inspect_template`, `run_template`, `inspect_layout`, `inspect_segmentation`, `create_canonical_layout`, `run_opc_ilt`, `compare_solvers`.
Resources: `nanoopc://solvers`, `nanoopc://citations`, `nanoopc://presets`, `nanoopc://templates`.
