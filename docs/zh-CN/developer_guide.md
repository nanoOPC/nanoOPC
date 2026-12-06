# 开发者、Python SDK、GUI 与 AI Agent 接入指南

[English](../en/developer_guide.md) | 简体中文

## 1. 用 Python 编写自定义 OPC / ILT 求解器

用 `run_opc(版图, 更新函数)` 或 `run_ilt(版图, 更新函数)` 开始。SDK 自动进行仿真、固定测点的前后量测、迭代记录和 GDSII/OASIS 导出。两种算法可以从同一份目标版图分别运行。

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

从仓库根目录运行完整示例。它会写出带目标、掩膜和前后轮廓的 OASIS，以及各自的量测报告。

```bash
.venv/bin/python examples/scripts/callback_solver_demo.py
```

### `run_opc` 怎么跑一轮

1. **准备目标与初始掩膜。** 对目标分段并固定模型评估点。初始掩膜默认使用目标图形。传入 `initial_bias_nm` 可先对每段应用统一或逐段的预偏置，测点仍在目标边上。
2. **仿真与量测。** 仿真当前掩膜，在固定位置量测 EPE、空间像强度和斜率。回调只提出各段沿外法线的本轮位移，单位为 nm。直接调用 `run_opc(target)` 使用默认的阻尼 EPE 反馈。
3. **限幅、重建与掩膜规则检查（MRC）。** `solver_config` 中的 `max_step_nm` 和 `max_total_shift_nm` 分别限制单次与累计位移。默认在重建后做 MRC。候选未通过时，依次以半步、四分之一步和八分之一步重试。仍无合法候选时保留已选掩膜，停止原因为 `no_legal_edge_move`。
4. **确认收敛。** 默认每个标称测点都要找到印刷轮廓交点，且其绝对 EPE 不超过 `epe_tolerance_nm`（默认 4 nm）。未收敛时继续迭代并保留评分最低的合法掩膜。对于固定迭代次数的实验，传 `stop_on_tolerance=False`。报告记录采用的缩步比例 `step_scale` 和 MRC 状态。

```python
opc = nopc.run_opc(
    target,
    edge_step,
    iterations=20,
    initial_bias_nm=5,
    epe_tolerance_nm=4,
    solver_config={"max_step_nm": 8, "max_total_shift_nm": 32},
)
```

此处的 `metrics_before` 和校正前轮廓来自预偏置后的初始掩膜。两次量测使用同一版目标。研究时可以传 `enforce_mrc=False` 以探索未通过 MRC 的候选。

### OPC 回调可用的数据

| 属性或方法 | 用途 |
| --- | --- |
| `state.segments` | 固定目标分段。每段有 `id`、`polygon_id`、`start_nm`、`end_nm`、`normal`、`length_nm` 和 `tag`。 |
| `state.bias_nm` | 当前每段的累计位移，单位 nm，初始为零。回调返回每段的**本轮增量**，数组顺序与 `segments` 相同。正值沿外法线移动。 |
| `state.target_polygons`、`state.mask_polygons`、`state.mrc_report` | 固定目标几何、这一轮用来仿真的掩膜几何，以及当前掩膜的规则检查结果。 |
| `state.segment_epe_nm` | 每段测点的平均有符号 EPE。正值表示印刷轮廓偏外。 |
| `state.mep_intensity`、`state.mep_threshold`、`state.mep_slope` | 固定测点的空间像强度、阈值和沿外法线的有符号强度斜率。用 `state.segment_mean(values)` 将每点的更新信号平均到所属分段。 |
| `state.mep_epe_nm`、`state.mep_segment_ids`、`state.mep_has_crossing`、`state.meps` | 逐点 EPE、对应的分段编号及测点坐标等明细。找不到轮廓交点时，明细里的 `printed_point_nm` 为 `None`。 |

例如，可以把 `edge_step` 中的信号换成强度残差。分母设下限，防止低斜率处产生过大的位移。

```python
def intensity_step(state):
    slope = np.maximum(np.abs(state.mep_slope), 0.004)
    displacement_nm = -(state.mep_intensity - state.mep_threshold) / slope
    return 0.65 * state.segment_mean(displacement_nm)
```

### ILT 回调可用的数据

| 属性或方法 | 用途 |
| --- | --- |
| `state.mask`、`state.target` | 当前连续掩膜与目标二值栅格，形状为 `(ny, nx)`。回调返回相同形状、取值在 `[0, 1]` 的**下一张掩膜**。 |
| `state.intensity`、`state.resist_image` | 当前连续掩膜的标称空间像与可微光刻胶图像。 |
| `state.resist_derivative`、`state.gradient` | 光刻胶图像对强度的导数，以及半平方和印刷误差对掩膜的梯度。SDK 按需计算这些数据。 |
| `state.model` | 两种回调都可访问。用 `simulate(mask, corner_idx)`、`resist_response(intensity)` 和 `adjoint(mask, dloss_d_intensity, corner_idx)` 编写自己的损失或工艺角约束。 |

### 量测、停止与导出

- 第一轮更新时 `state.iteration == 0`，对应原始目标。回调返回 `None` 即停止。传入 `progress_cb(record, total)` 可在基线和每个已量测候选后得到记录，返回 `False` 可取消。
- 未达到收敛条件时，默认保留评分最低的结果。OPC 按标称平均绝对 EPE 评分，ILT 按二值掩膜的标称面积误差评分。`objective(metrics)` 可自定义评分，`keep_best=False` 则保留最后一次更新。ILT 回调的连续空间像用于求梯度，`state.metrics` 来自 0.5 阈值的二值掩膜。
- 返回值是标准 `RunResult`，包含量测、历史、最终边缘偏移和几何 MRC 报告。OPC 回调提出位移，SDK 应用位移限制和 MRC。ILT 的 MRC 报告检查返回的掩膜。
- 可直接传入文件路径、`LayoutClip` 或纳米坐标的多边形。需要指定目标层、顶层单元或 ROI 时，先调用 `load_layout(..., layer=..., top_cell=..., roi=...)`。`optical` 选择光学预设，`solver_config` 可设置 `pixel_nm`、`epe_tolerance_nm` 和 `segmentation` 等参数。
- 如果研究需要完全掌控迭代流程，可以继承 `BaseSolver` 并用 `@nopc.register_solver(...)` 注册。类示例见 [自管理求解器](../../examples/scripts/custom_solver_demo.py)。

### 论文复现与研究算子 API（`nanoopc.ops`、多工艺角伴随、多分辨率暖启动）

为了让研究者无需依赖 PyTorch 或 OpenCV 即可用极少代码复现近年 OPC/ILT 学术论文，Python SDK 提供了一组基于 Rust SOCS FFT 核心的可组合高层原语：

- **光刻模型与版图成对搭配模板（`list_templates`、`load_template`、`register_template`、`BenchmarkTemplate`）**：内置 8 套物理标定并对齐 $k_1$ 区间的“光学/光刻胶/工艺角模型 + 匹配 CD 版图 + 网格/MRC/分段配方”成对模板（如 32nm 级 M1 `iccad13_m1_193i`、70nm 通孔四极照明 `via_array_193i_quasar`、193nm 干式偶极孤密线 `iso_dense_193dry_dipole`、真实开源 SKY130 `sky130_inv1_li1_krf248` / `sky130_inv1_poly_krf248` VTR 等）。每个模板可直接调用 `tpl.k1`、`tpl.load_clip()`、`tpl.build_model()`、`tpl.evaluate_baseline()`、`tpl.run_solver()`、`tpl.run_opc()`、`tpl.run_ilt()` 与 `tpl.export_bundle()`，并同步接入 CLI（`nanoopc template list/inspect/export/run`）与 MCP（`list_templates`、`inspect_template`、`run_template`、`nanoopc://templates`）。
- **多工艺角光刻损失与缓存式 Rust SOCS 伴随（`OpticalModel.forward_with_vjp`、`OpticalModel.litho_loss_and_grad`、`PixelIteration.litho_gradient`）**：通过 Rust `ForwardCache` 复用正向相干场，避免重复 FFT（约 1.8 倍提速），一次调用即可计算标称 $L_2$/$L_4$ 误差、PVBand $\|Z_{\text{outer}} - Z_{\text{inner}}\|_2^2$、角点保真度及空间注意力加权。`make_torch_litho_layer` 同样复用缓存并支持 `(B, 1, H, W)` 批处理张量，便于对接 GAN-OPC / Neural-ILT / DevelSet 训练。
- **可微边缘 OPC 梯度投影（`EdgeIteration.segment_gradient`、`sample_at_segments`）**：将像素级多工艺角光学伴随与 DiffOPC 法向带可微 EPE 梯度直接投影到当前已偏移的曼哈顿边缘分段上，支持在 `run_opc` 中结合 Adam 与 MRC 缩步合法化。
- **物理坐标互转与多级分辨率暖启动（`OpticalModel.world_to_grid`、`grid_to_world`、`boxes_to_polygons`、`sample_field`、`resample_field`、`run_ilt(..., initial_mask=...)`）**：将粗网格阶段返回的 `RunResult` 直接传给细网格 `run_ilt(..., initial_mask=coarse)`，SDK 按精确纳米坐标重采样对齐，并保持 `metrics_before` 始终基于原始未优化目标计算。
- **可微掩膜算子、优化器、水平集与 SRAF 原语（`nanoopc.ops`）**：
  - 参数化与滤波：`sigmoid_mask`（支持平移偏移 `offset=0.5`）、`inverse_sigmoid_mask`、`box_filter` 与精确伴随 `box_filter_vjp`、`block_max_filter`。
  - 可微形态学算子：`disc_kernel`、`dilate`、`erode`、`opening`、`closing`（均支持 `return_vjp=True` 返回精确次梯度 VJP）、`curvilinear_retarget`（CurvyILT CDR）、`curvilinear_morph_filter` 与 `spatial_attention_map`（A2-ILT）。
  - 正则化与水平集原语：`tv_loss_and_grad`、`binarization_loss_and_grad`、`high_freq_loss_and_grad`（CurvyILT 高频频谱正则）、`curvature_loss_and_grad`、`signed_distance_field`、`reinitialize_sdf`、`mean_curvature_flow` 与 `gradient_magnitude`。
  - 统一接口优化器（`param = param - opt.step(...)`）：`AdamOptimizer`、`SACGOptimizer`（PRP–FR 自适应共轭梯度 + 动量 + CFL 步长，Yu et al. TCAD'23）与 `HutchinsonSecondOrderOptimizer`（Rademacher 对角 Hessian EMA + 梯度调制，Zheng et al. DATE'26）。
  - 约束感知 SRAF 生成（CTM-SRAF，Yu et al. TCAD'23）：`sraf_safe_region`、`select_sraf_seeds`（0-1 二次规划 + 精确线搜索）、`evolve_sraf_boxes` 与 `filter_printable_srafs`。
- **论文标准掩膜可制造性指标（`RunResult.mask_complexity()`、`ops.mask_complexity`、`check_mask_rules`）**：与晶圆 L2、PVBand、EPE 并列输出孤岛数量、最小图形面积（MSA）、最小图形间距（MSD）、曼哈顿水平条带 `#Shots` 数量、周长与面积。

完整可运行的 **DiffOPC (ICCAD'24)**、**CurvyILT (ISPD'25)**、**A2-ILT (DAC'22)**、**Multi-Level ILT (DAC'23)**、**GPU-LevelSet (TCAD'23)**、**CTM-SRAF (TCAD'23)**、**2nd-Order ILT (DATE'26)** 与 **Neural-ILT / GAN-OPC (TCAD'20/'22)** 论文复现与对比基准见 [`papers/`](../../papers/README.zh-CN.md)，完整公共接口与数学定义见 [Python API 参考手册](api_reference.md)。

## 2. `layouttk` 与 PyTorch 生态互通

- **直接衔接 `layouttk.Layout` / `Region` / `PolygonBatch`**：
  ```python
  from layouttk import Layer, Layout
  import nanoopc as nopc

  ly = Layout.read("examples/layouts/canonical/l_corner.oas")
  clip = nopc.from_layouttk(ly, layer=Layer(1, 0))
  res = nopc.run_solver(clip, solver="mbopc_epe")
  verts, indptr = nopc.polygons_to_numpy(res.optimized_polygons, dbu_nm=1.0)
  ```
- **PyTorch 可微光刻算子**（安装 `torch` 后可用）：
  ```python
  import torch
  import nanoopc as nopc

  model = nopc.OpticalModel((0, 0, 380, 380), pixel_nm=8.0, params="arf_193_immersion")
  litho = nopc.make_torch_litho_layer(model, corner_idx=0)
  mask = torch.zeros(model.shape, dtype=torch.float64, requires_grad=True)
  aerial = litho(mask)
  aerial.sum().backward()  # 反向传播直接调用 Rust SOCS 解析伴随！
  ```

## 3. 纯 Rust 跨平台原生 GUI 检视说明

编译并启动独立原生桌面程序（支持 `macOS` / `Windows` / `Linux`，零 Qt/LGPL 依赖）：

```bash
cargo build --release -p nanoopc-gui
./target/release/nanoopc-gui examples/layouts/canonical/m1_benchmark.oas
```

1. **原始 OASIS 与上下文图层**：打开任意 `.oas` 或 `.gds` 文件，切换 Top Cell 与 Layer/Datatype，自由开关 `Original OASIS`（青色）与 `Context`（灰蓝）显示。
2. **Segmentation Points（分段点）**：勾选 `Segmentation Pts` 可在视口查看菱形分段顶点（青色 = 原始拐角、橙色 = 近拐角分段、黄色 = 均匀分段）与边缘外法线；在右侧 **Segmentation Pts** 表格点击任意行即可自动缩放聚焦该顶点。
3. **Model Evaluation Points（MEPs / 模型评估点）**：勾选 `Model Eval Pts (MEPs)` 与 `EPE Vectors` 可查看绿色通过点、红色违例点以及从 MEP 指向实际打印轮廓的有符号 EPE 位移矢量；画布点击与右侧 **Model Eval Points** 表格双向联动高亮。
4. **Before/After 对比与导出**：拖动 **Before/After Wipe** 卷帘滑块实时对比优化前后空间像；在左侧引用卡片查看规范 IEEE 文献与 DOI 并一键复制 BibTeX；支持导出多图层对比 OASIS 或全版图替换 OASIS。

### 对比 OASIS 默认图层映射

| Layer/DT | 图层含义 |
| --- | --- |
| `1/0` | 原始目标版图多边形 |
| `2/0` | 优化后的 OPC / ILT 掩膜多边形 |
| `10/0` | 标称工艺角打印轮廓 |
| `11/0` | 工艺窗口外轮廓（过曝 / 最佳焦面） |
| `12/0` | 工艺窗口内轮廓（欠曝 / 离焦） |
| `20/0` | Segmentation Point 分段点菱形标记 |
| `21/0` | Model Evaluation Point (MEP) 菱形标记 |

## 4. AI Agent 接入（CLI-Anything + MCP + Skill）

### JSON 优先 CLI、有状态 REPL 与批处理
- 命令自发现：`nanoopc describe --json`
- 有状态交互式 REPL（支持 `undo`）：`nanoopc repl --json`
- JSONL 批处理流：`nanoopc batch jobs.jsonl`

### MCP 服务器配置示例（Claude Code / Cursor / Codex / Antigravity）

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

### Agent Skill
将 `skills/nanoopc/SKILL.md` 复制或软链接到 Agent 的 Skill 目录，AI Agent 即可免提示词自动掌握 `nanoopc` 全流程操作。
