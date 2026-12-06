# nanoOPC 示例与基准套件

[English](README.md) | 简体中文

## 内置 OASIS 与 GDSII 测试版图

1. **经典计算光刻教学与基准版图（`examples/layouts/canonical/*.oas`）** — 原创 MIT 许可、1 nm DBU 精度的 OASIS 版图，目标层 `1/0`，上下文边界层 `100/0`：
   - `iso_dense_lines.oas`：孤立线（90 nm）与密集线（80 nm / 160 nm 节距）对比，用于演示疏密偏差（Iso-Dense Bias）。
   - `l_corner.oas`：经典 90 nm L 型拐角，集中展现线端回缩（Line-End Pullback）与内外拐角圆化。
   - `t_junction.oas`：T 型结邻近效应热点。
   - `sram_clip.oas`：耦合二维互连版图片段。
   - `contact_array.oas`：2×3 90 nm 接触孔阵列。
   - `m1_benchmark.oas`：多特征 M1 综合基准图形。
2. **开源 SKY130 标准单元（`examples/layouts/sky130/`）** — 来自 Google/SkyWater 的 Apache-2.0 开源标准单元（`sky130_fd_sc_hd__inv_1.{oas,gds}` 与 `sky130_fd_sc_hd__fah_1.{oas,gds}`，推荐目标层 `67/20`），附固定来源记录 `*.SOURCE.json` 与完整许可证文本。

## 可运行脚本

```bash
# 重新生成全部经典 OASIS 基准版图
.venv/bin/python examples/scripts/generate_benchmarks.py

# 横向对比全部 6 个内置论文求解器（L-Corner / M1 / SKY130）
.venv/bin/python examples/scripts/benchmark_solvers.py

# 运行分块接触孔样例并按 10% CD 验收 EPE
.venv/bin/python examples/scripts/tiled_epe_demo.py --output-dir out/epe_demo

# 运行仅需更新函数的 OPC 和 ILT 示例
.venv/bin/python examples/scripts/callback_solver_demo.py

# 运行 25 行 Python 自定义 Nesterov ILT 求解器（底层调用 Rust SOCS 伴随梯度）
.venv/bin/python examples/scripts/custom_solver_demo.py

# 在成对光刻模型+版图模板上对比全部 8 篇学术论文复现
.venv/bin/python papers/benchmark_papers.py --templates iccad13_m1_193i via_array_193i_quasar
```

全部 8 篇同行评审论文复现与 BibTeX 详见 [`papers/README.zh-CN.md`](../papers/README.zh-CN.md)；成对标定模板与完整接口详见 [`docs/zh-CN/api_reference.md`](../docs/zh-CN/api_reference.md)。
