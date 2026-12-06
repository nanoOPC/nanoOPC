# nanoOPC Python SDK、CLI 与 MCP 完整 API 参考手册

> [English API Reference](../en/api_reference.md) · [开发者指南](developer_guide.md) · [学术论文复现目录](../../papers/README.zh-CN.md) · [参考文献总账](../REFERENCES.md)

本手册完整记录 **nanoOPC** (`v0.5.0`) 的公共编程接口，涵盖 Rust 加速的 Python SDK（`nanoopc`）、可微研究算子库（`nanoopc.ops`）、光刻模型与版图成对标定模板（`nanoopc.templates`）、命令行接口（`nanoopc`）及 MCP JSON-RPC 2.0 服务（`nanoopc-mcp`）。

---

## 目录

1. [光学建模与精确解析伴随（`nanoopc.models`）](#1-光学建模与精确解析伴随)
2. [光刻模型与版图成对标定模板（`nanoopc.templates`）](#2-光刻模型与版图成对标定模板)
3. [版图读写与几何互操作（`nanoopc.layout`）](#3-版图读写与几何互操作)
4. [回调式求解器：`run_opc` 与 `run_ilt`（`nanoopc.callbacks`）](#4-回调式求解器run_opc-与-run_ilt)
5. [内置求解器、插件、MRC 与文献引用（`nanoopc.solvers`）](#5-内置求解器插件mrc-与文献引用)
6. [论文复现算子、优化器与掩膜复杂度（`nanoopc.ops`）](#6-论文复现算子优化器与掩膜复杂度)
7. [全版图分块 OPC 与接缝验证（`nanoopc.tiling`）](#7-全版图分块-opc-与接缝验证)
8. [结果与元数据类型（`nanoopc.types`）](#8-结果与元数据类型)
9. [CLI 与 MCP 接口速查](#9-cli-与-mcp-接口速查)

---

## 1. 光学建模与精确解析伴随

### `optical_preset(name: str = "arf_193_immersion") -> dict[str, Any]`
返回经过参数校验的物理光学、光刻胶与多工艺角配置字典。

内置光学预设（`OPTICAL_PRESETS`）：
- `"arf_193_immersion"` — 193 nm ArF 浸没式，`NA = 1.35`，`n_imm = 1.44`，环形照明 `(0.55, 0.85)`，24 个 SOCS 核，3 个工艺角（`nominal`、`outer_overdose`、`inner_defocus_underdose`）。
- `"arf_193_dry"` — 193 nm ArF 干式，`NA = 0.85`，环形照明。
- `"krf_248"` — 248 nm KrF DUV，`NA = 0.70`。
- `"gaussian_teaching"` — 教学与快速验证用高斯点扩散函数（PSF）。

### `class OpticalModel(roi, *, pixel_nm=6.0, halo_nm=140.0, params=None)`
绑定到物理纳米网格 `GridSpec` 的编译期 Rust Hopkins/SOCS、Abbe 或 Gaussian 仿真器。底层采用**精确零混叠带限子网格 SOCS FFT**（$4K + 1 \le N_s \le N$，与全网格 FFT 正反向及伴随误差均 $< 10^{-11}$）、**零全图转置两行打包 Hermitian 实数 FFT** 及**同离焦工艺角零 FFT 复用**。

| 属性 / 方法 | 签名与契约说明 |
| :--- | :--- |
| `.shape` | `tuple[int, int]` — `(ny, nx)` 栅格尺寸。 |
| `.nx`, `.ny`, `.pixel_nm`, `.nominal_threshold` | 网格像素数、物理像素间距（nm）及标称光刻胶阈值。 |
| `.corners`, `.num_corners` | 工艺角配置元组及数量（0 = 标称，1 = 外工艺角过曝，2 = 内工艺角离焦欠曝）。 |
| `.socs_summary(corner_idx=0)` | 返回 `num_kernels`、`total_energy`、`retained_energy`、`energy_ratio`、`eigenvalues`、`source_points`。 |
| `.rasterize(polygons, supersample=2)` | 将物理纳米多边形超采样栅格化为 `(ny, nx)` 的 `float64` 数组（`[0, 1]`）。 |
| `.simulate(mask, corner_idx=0)` | 计算第 `corner_idx` 工艺角的精确空间像强度 $I_c(x, y)$。 |
| `.simulate_corners(mask)` | 一次性仿真全部工艺角：跨工艺角共享**单次**掩膜 FFT，同离焦工艺角通过剂量比例零 FFT 推导。 |
| `.adjoint(mask, grad_aerial, corner_idx=0)` | 给定 $\partial L / \partial I_c$，计算精确解析伴随梯度 $\partial L / \partial M$。 |
| `.forward_with_vjp(mask, corner_idx=0)` | 返回 `(aerial, vjp_fn)`，通过 Rust `ForwardCache` 缓存正向相干场，调用 `vjp_fn(grad_aerial)` 无需重算正向 FFT。 |
| `.litho_loss_and_grad(mask, target, *, resist_steepness=35.0, nominal_weight=1.0, pvb_weight=0.0, corner_weight=0.0, power=2.0, spatial_weight=None)` | Rust 原生融合多工艺角可微光刻损失与精确解析伴随，返回 `LithoGradient`。支持 $L_2$（`power=2.0`，MOSAIC/CurvyILT/DiffOPC）与 $L_4$（`power=4.0`，A2-ILT/Neural-ILT）、PVBand $\|Z_{\text{out}} - Z_{\text{in}}\|_2^2$ 与空间注意力图 `spatial_weight`。 |
| `.resist_response(intensity, *, steepness=35.0)` | 返回可微 Sigmoid 光刻胶响应 `(Z, dZ/dI)`。 |
| `.prepare_target(polygons, config=None, *, epe_tolerance_nm=4.0, reference_cd_nm=90.0)` | 一次性完成边缘分段与固定 MEP 布点，返回 `(segmentation, target_binary)`。 |
| `.evaluate_mask(mask, target_binary, segmentation, *, epe_tolerance_nm=4.0, reference_cd_nm=90.0)` | 统一量测多工艺角 L2、PVBand、有符号 EPE、NILS 与违例数，返回 `(summary, meps, nominal_aerial)`。 |
| `.extract_contours(field, threshold, simplify_tol_nm=1.5)` | Marching Squares + RDP 物理纳米等值线提取。 |
| `.mask_polygons(mask, *, dbu_nm=1.0)` | 在 0.5 阈值处矢量化掩膜并在整数 DBU 网格上保留孔洞。 |
| `.world_to_grid(points_nm)` / `.grid_to_world(rows_cols)` | 物理坐标 `(x_nm, y_nm)` 与像素中心连续坐标 `(row, col)` 的精确互逆转换。 |
| `.sample_field(field, points_nm)` | 在任意物理坐标 `(x_nm, y_nm)` 上双线性采样二维栅格场。 |
| `.resample_field(field, source_grid, *, clip_range=None)` | 跨不同分辨率/原点的 `OpticalModel` 在物理纳米坐标系下对齐重采样（用于 Multi-Level ILT `[sun2023multilevel]`）。 |
| `.boxes_to_polygons(boxes_px)` | 将整数像素矩形 `(r0, r1, c0, c1)` 转为物理纳米多边形，便于 OASIS 导出与 MRC 校验。 |

### `make_torch_litho_layer(model: OpticalModel, corner_idx: int = 0) -> torch.nn.Module`
可选 PyTorch `autograd.Function` 桥接层，封装 Rust SOCS 正向与缓存伴随，支持任意前置批次维度 `(..., ny, nx)`（例如 U-Net / GAN-OPC / Neural-ILT 的 `(B, 1, H, W)` 张量）。

---

## 2. 光刻模型与版图成对标定模板

OPC/ILT 实验若将光刻模型与版图特征尺寸错配，会导致 $k_1$ 失真。`nanoopc.templates` 内置 **8 套**经过物理 $k_1$ 标定的成对 `(光学/光刻胶/工艺角模型 + 匹配版图 + 网格/EPE/MRC 参数)` 模板：

- `list_templates(*, include_unavailable=False) -> list[BenchmarkTemplate]`
- `load_template(template_id: str) -> BenchmarkTemplate`
- `register_template(template: BenchmarkTemplate, *, overwrite=False) -> BenchmarkTemplate`

| 模板 ID | 工艺节点与场景 | 光学 / 光刻胶配置 | 像素 / CD / EPE 容差 | $k_1$ |
| :--- | :--- | :--- | :--- | ---: |
| `iccad13_m1_193i` | 32 nm M1（ICCAD-2013 风格） | 193i NA=1.35 环形 `(0.60, 0.90)` | 4 nm / 56 nm / 4 nm | 0.39 |
| `via_array_193i_quasar` | 32 nm 接触孔 / 通孔阵列 | 193i NA=1.35 Quasar `(0.55, 0.90, 30°)` | 5 nm / 70 nm / 4 nm | 0.49 |
| `canonical_l_corner_193i` | 45 nm L 形拐角 | 193i NA=1.35 环形 `(0.55, 0.85)` | 6 nm / 80 nm / 4 nm | 0.56 |
| `canonical_m1_193i` | 45 nm M1 基准版图 | 193i NA=1.35 环形 `(0.55, 0.85)` | 6 nm / 80 nm / 4 nm | 0.56 |
| `canonical_sram_193i` | 45 nm 6T-SRAM 密集图形 | 193i NA=1.35 环形 `(0.55, 0.85)` | 6 nm / 70 nm / 4 nm | 0.49 |
| `iso_dense_193dry_dipole` | 65 nm 孤立-密集节距 | 193 干式 NA=0.85 X-偶极照明 | 6 nm / 72 nm / 5 nm | 0.32 |
| `sky130_inv1_li1_krf248` | SKY130 130 nm `inv_1` `li1` (`67/20`) | 248 nm KrF NA=0.70 VTR | 12 nm / 170 nm / 12 nm | 0.48 |
| `sky130_inv1_poly_krf248` | SKY130 130 nm `inv_1` `poly` (`66/20`) | 248 nm KrF NA=0.70 环形照明 | 10 nm / 150 nm / 10 nm | 0.42 |

`BenchmarkTemplate` 常用方法：`.k1`、`.optical_config(overrides=None)`、`.solver_config(overrides=None)`、`.load_clip()`、`.evaluate_baseline()`、`.run_solver(...)`、`.export_layout(path)`。

---

## 3. 版图读写与几何互操作

- `inspect_layout(path)` — 盘点 OASIS/GDSII 格式、`dbu_nm`、单元列表、图层与包围盒。
- `load_layout(path, *, top_cell=None, layer="1/0", roi=None, include_context=True)` — 基于 Rust `layouttk` 读取目标层及上下文图层。
- `from_layouttk(source, *, layer="1/0", top_cell=None, dbu_nm=1.0, roi=None)` — 直接承接内存中的 `layouttk.Layout`、`Region` 或 `PolygonBatch`。
- `create_canonical_layout(pattern, path, *, layer="1/0")` — 生成 6 套经典教学版图。
- `parse_layer_spec(spec)`、`polygons_to_numpy(polygons)`、`polygons_from_numpy(arrays)`。

---

## 4. 回调式求解器：`run_opc` 与 `run_ilt`

研究者只需编写单轮迭代更新函数，SDK 自动处理光学编译、分段布点、MRC 回退合法化、每轮指标追踪与 OASIS 导出。

- **`run_opc(source, update, ...)`**：`update(state: EdgeIteration) -> ArrayLike | None` 返回每条分段边的法向位移增量（nm）。`EdgeIteration` 提供 `segment_epe_nm`、`segment_midpoints_nm`、`current_segment_midpoints_nm`、`segment_normals`、`sample_at_segments(field)` 及 DiffOPC 掩膜到边缘梯度投影 `segment_gradient(...)`（`[chen2024diffopc]` Alg. 4）。
- **`run_ilt(source, update, *, initial_mask=None, ...)`**：`update(state: PixelIteration) -> ArrayLike | None` 返回下一轮 `[0, 1]` 掩膜。`initial_mask` 支持二维数组、上一阶段 `RunResult`（按物理 nm 自动重采样）或初始化回调；`PixelIteration` 提供 `intensity`、`resist`、`gradient`、`corner_intensities` 与多工艺角 `litho_gradient(...)`。

---

## 5. 内置求解器、插件、MRC 与文献引用

- `list_solvers()`、`default_solver_config(solver)`、`run_solver(source, solver=..., optical=..., solver_config=...)`
- `BaseSolver` & `register_solver(cls_or_instance)` — 注册自定义 Python 求解器插件。
- `segment_polygons(polygons, config=None)`、`reconstruct_polygons(segmentation, shifts_nm, grid_snap_nm=1.0)`
- `check_mask_rules(polygons, *, min_width_nm=28.0, min_space_nm=28.0, target_polygon_count=None)` — 整数 DBU 最小线宽/线距/拓扑检查。
- `list_citations()`、`export_bibtex(keys=None)` — 导出结构化文献条目与 BibTeX。

---

## 6. 论文复现算子、优化器与掩膜复杂度（`nanoopc.ops`）

核心栅格热点算子（`signed_distance_field`、`reinitialize_sdf`、`mean_curvature_flow`、`dilate`/`erode` 及 VJP、`box_filter` 及 VJP、`tv_loss_and_grad`、`mask_complexity`）均由 Rust 原生内核（`crates/nanoopc-core/src/ops.rs`）驱动：

- **掩膜参数化与滤波**：`sigmoid_mask`、`inverse_sigmoid_mask`、`box_filter` / `box_filter_vjp`（Rust $O(N)$ 可分离前缀和，`[sun2023multilevel]`、`[zheng2023openilt]`）。
- **可微形态学（`[yang2025curvyilt]`、`[wang2022a2ilt]`）**：`disc_kernel`、`dilate`、`erode`、`opening`、`closing`（`return_vjp=True` 返回精确 argmax/argmin 散射 VJP）、`curvilinear_retarget`（CurvyILT Alg. 1）、`curvilinear_morph_filter`（CurvyILT Alg. 3）、`spatial_attention_map`（A2-ILT §III-B）。
- **正则项（均返回 `(loss, grad)`）**：`tv_loss_and_grad`（Rust）、`binarization_loss_and_grad`、`high_freq_loss_and_grad`（CurvyILT Eq. 14）、`curvature_loss_and_grad`（OpenILT 3×3 曲率能量）。
- **水平集算子（`[shen2009levelset]`、`[yu2023gpulevelset]`、`[felzenszwalb2012edt]`）**：`signed_distance_field`（Rust 线性时间 2D EDT，比纯 Python 快 **645×–830×**）、`reinitialize_sdf`（Godunov 迎风重初始化）、`mean_curvature_flow`、`gradient_magnitude`、`block_max_filter`。
- **优化器（统一 `delta = opt.step(grad, ...)`）**：`AdamOptimizer`（`[kingma2014adam]`）、`SACGOptimizer`（PRP-FR 混合自适共轭梯度 + 动量 + CFL 步长，`[yu2023gpulevelset]` Eqs. 15–20）、`HutchinsonSecondOrderOptimizer`（Rademacher 对角 Hessian EMA + sign/clip 梯度调制，`[zheng2026ilt2ndopt]` Eqs. 10–16）。
- **SRAF 生成与掩膜复杂度**：`sraf_safe_region`、`select_sraf_seeds`（0-1 IQP 精确线搜索，`[yu2023ctmsraf]` Alg. 1）、`evolve_sraf_boxes`（4 探针矩形演化）、`filter_printable_srafs`（最坏工艺角防打印过滤）、`mask_complexity`（Rust 原生计算 `island_count`、`min_shape_area_nm2` MSA、`min_shape_distance_nm` MSD、`shot_count` #Shots、`area_nm2`、`perimeter_nm`）。

---

## 7. 全版图分块 OPC 与接缝验证

`run_tiled_solver(source_path, output_path, ...)` 实现基于真实几何 Halo 的并行分块求解、跨接缝窗口重算与全版图复仿真验收（参考 `[liao2022distributedopc]` §3.2，详见 [TILING.md](../TILING.md)）。

---

## 8. 结果与元数据类型

`RunResult` 包含优化前后量测指标（`metrics_before`/`metrics_after`）、迭代历史（`history`）、MRC 报告（`mrc_report`）、SOCS 特征谱（`socs_summary`）、固定 MEP 列表（`meps_before`/`meps_after`）、二维栅格场与矢量多边形，并提供 `mask_complexity()`、`to_json_dict()`、`to_markdown_report()` 及多种 OASIS/GDSII 导出方法（`save_mask_layout`、`save_comparison_layout`、`save_printed_contour_layout`、`save_opc_review_layout`、`save_replacement_layout`）。

---

## 9. CLI 与 MCP 接口速查

### 命令行（`nanoopc`）
```bash
nanoopc describe --json
nanoopc template list --json
nanoopc template inspect iccad13_m1_193i --json
nanoopc template export iccad13_m1_193i out/iccad13_m1.oas
nanoopc template run iccad13_m1_193i --solver ilt_mosaic --output-dir out --json
nanoopc solve run <file.oas> --solver ilt_mosaic --preset arf_193_immersion --embed-opc-review --json
nanoopc solve compare <file.oas> --layer 1/0 --json
nanoopc solve tiled <file.oas> --output stitched.oas --solver mbopc_intensity --json
nanoopc citations bibtex --output references.bib
```

### MCP 服务（`nanoopc-mcp`，JSON-RPC 2.0 stdio）
- 工具（10 个）：`list_solvers`、`list_citations`、`list_templates`、`inspect_template`、`run_template`、`inspect_layout`、`inspect_segmentation`、`create_canonical_layout`、`run_opc_ilt`、`compare_solvers`。
- 资源（4 个）：`nanoopc://solvers`、`nanoopc://citations`、`nanoopc://presets`、`nanoopc://templates`。
