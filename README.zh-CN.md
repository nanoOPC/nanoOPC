<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/nanoopc-logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/nanoopc-logo-light.svg">
    <img alt="nanoOPC — 计算光刻 OPC / ILT 平台" src="docs/assets/nanoopc-logo-dark.svg" width="520">
  </picture>

  <p><strong>从第一性原理出发构建的现代计算光刻（OPC &amp; ILT）教学、算法研究与 AI-Agent 协同平台。</strong></p>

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

  <p><a href="README.md">English</a> | <strong>简体中文</strong></p>
</div>

---

## 为什么构建 nanoOPC？

计算光刻（OPC / ILT）是先进半导体制造的核心环节，但高校教学、算法研发与 EDA 工具探索长期面临断层：商业 EDA 厂商套件闭源且存在严格 IP 限制；而学术研究脚本往往无法真实读写 **OASIS** 版图、缺乏对 **Segmentation Points（分段点）** 与 **Model Evaluation Points（模型评估点）** 的可视化检视，或纯 Python 运行缓慢。

**nanoOPC** 抛弃历史包袱，从第一性原理重新设计：

- **原生 OASIS / GDSII 整数精度**：底层直接集成 Rust [`layouttk`](https://github.com/nanoOPC/layouttk)，在整数 DBU 网格上完成版图读写、层级解析、ROI 裁剪、布尔/偏置 MRC 检查与多图层对比 OASIS 导出。
- **精确带限子网格 Rust 光学引擎**：基于 `rustfft` + `rayon` 的多线程二维 FFT，采用**精确对偶空间 TCC 特征分解**（满秩与 Abbe 误差 `< 1e-9`）、**零混叠带限子网格 SOCS FFT**（与全网格正反向及伴随误差 `< 1e-11`）、**同离焦工艺角零 FFT 复用**及 **Rust 原生 `ops`**（二维 EDT/SDF 提速 **645×–830×**，`800×810` 24 核 3 工艺角仿真仅 **2.14 ms**）。
- **光刻模型与版图成对标定模板（`nanoopc.templates`）**：内置 **8 套**经过物理 $k_1$ 标定的成对 `(光学/光刻胶/工艺角模型 + 匹配版图 + 网格/EPE/MRC 参数)` 模板，覆盖 32 nm 193i M1 / Quasar 通孔、45 nm 经典图形、65 nm 干式偶极与 SKY130 130 nm KrF 248 nm 标准单元。
- **独立学术论文复现目录（`papers/`）+ 6 个内置 Rust 求解器**：洁净室复现 **DiffOPC (ICCAD'24)**、**CurvyILT (ISPD'25)**、**A2-ILT (DAC'22)**、**Multi-Level ILT / OpenILT (DAC'23)**、**GPU-LevelSet (TCAD'23)**、**CTM-SRAF (TCAD'23)**、**2nd-Order ILT (DATE'26)** 与 **Neural-ILT / GAN-OPC (TCAD'20/'22)**，全部附 CrossRef 核验 DOI、代码行内公式引用与 [`papers/REFERENCES.bib`](papers/REFERENCES.bib)。
- **纯 Rust 跨平台原生桌面 GUI**：基于 `eframe`/`egui` + `rfd` 构建的单文件原生二进制（约 7 MB，零 Qt / LGPL 依赖），原生支持 **macOS、Linux、Windows**，交互式检视原始 OASIS、Segmentation Points、MEPs、EPE 矢量、空间像、PVBand 工艺窗口与论文引用卡片。
- **Python 算法开发生态**：PyO3 + Maturin 零拷贝 NumPy 扩展，提供 `nanoopc.ops` 可微形态学/水平集/SRAF/优化器算子、`run_opc`/`run_ilt` 回调接口及可选 PyTorch 批处理自动微分桥接。完整接口见 [Python API 参考手册](docs/zh-CN/api_reference.md)。
- **AI-Agent 与 GEO 原生友好**：JSON 优先 CLI（`describe --json`、`repl --json`、`batch` JSONL）、标准 **MCP** JSON-RPC 2.0 服务（`nanoopc-mcp`）、即插即用 **Agent Skill**（[skills/nanoopc/SKILL.md](skills/nanoopc/SKILL.md)）及机器可读 [`llms.txt`](llms.txt) / [`CITATION.cff`](CITATION.cff)。

### 平台能力对比

| 能力维度 | **nanoOPC (MIT)** | OpenILT / 学术脚本 | 商业 OPC 套件 |
| :--- | :---: | :---: | :---: |
| 原生 OASIS / GDSII 整数 DBU 读写与层级 | ✅ Rust `layouttk` | ⚠️ 栅格 / 有限 GDS | ✅ 闭源 |
| 精确 Hopkins/SOCS + 解析伴随（VJP） | ✅ Rust CPU 毫秒级 | ✅ PyTorch GPU | ✅ 闭源专用 |
| 边缘 MBOPC + 像素/水平集 ILT + SRAF | ✅ 统一 SDK | ⚠️ 偏重 ILT | ✅ 分模块授权 |
| 光刻模型与版图成对标定模板 | ✅ 内置 8 套配方 | ⚠️ 需自行拼装 | 🔒 晶圆厂 PDK |
| 分段点 / MEP / EPE 交互可视化 GUI | ✅ 纯 Rust 桌面 + Web | ❌ 无 | ✅ 商业 GUI |
| AI-Agent CLI、MCP 服务与 `llms.txt` | ✅ 原生内置 | ❌ 无 | ❌ 无 |

---

## 目录

- [系统架构](#系统架构)
- [内置学术论文求解器](#内置学术论文求解器)
- [学术论文复现目录（`papers/`）](#学术论文复现目录papers)
- [光刻模型与版图成对标定模板](#光刻模型与版图成对标定模板)
- [安装方式](#安装方式)
- [快速开始](#快速开始)
  - [1. 纯 Rust 跨平台原生 GUI](#1-纯-rust-跨平台原生-gui)
  - [2. Python SDK 与自定义算法开发](#2-python-sdk-与自定义算法开发)
  - [3. AI-Agent CLI、REPL、批处理与 MCP 服务](#3-ai-agent-clirepl批处理与-mcp-服务)
  - [4. 全版图分块 OPC 与边界缝合](#4-全版图分块-opc-与边界缝合)
- [实测性能基准](#实测性能基准)
- [对比 OASIS 图层约定](#对比-oasis-图层约定)
- [文档导航](#文档导航)
- [常见问题（FAQ）](#常见问题faq)
- [验证门禁与自动化发布](#验证门禁与自动化发布)
- [算法与软件参考文献](#算法与软件参考文献)

---

## 系统架构

```text
┌────────────────────────────────────────────────────────────────────────────┐
│  纯 Rust 原生跨平台 GUI (crates/nanoopc-gui: eframe/egui + rfd, Mac/Win/Lin) │
│  • GPU 物理 nm 交互视口（OASIS / SegPts / MEPs / EPE / 空间像 / PVBand）     │
│  • 实时二维光源预览 · 收敛曲线与 SOCS 特征谱 · 论文引用卡片与原生导出          │
└───────────────────────────────────┬────────────────────────────────────────┘
                                    │ 零开销 Rust 原生调用
┌───────────────────────────────────▼────────────────────────────────────────┐
│                    Rust 核心数值引擎 (crates/nanoopc-core)                   │
│  ┌──────────────┐ ┌─────────────────────────┐ ┌─────────────────────────┐  │
│  │ layouttk 0.5 │ │ Hopkins/SOCS + 精确伴随  │ │ 6 个同行评审论文求解器    │  │
│  │ OASIS/GDSII  │ │ Abbe / Gaussian / VTR   │ │ rule_opc · mbopc_epe    │  │
│  │ 整数 DBU 网格 │ │ rustfft + rayon FFT2D   │ │ mbopc_intensity         │  │
│  │ 布尔与 MRC   │ │ 多工艺角 PVBand 量测     │ │ ilt_pixel · ilt_mosaic  │  │
│  └──────────────┘ └─────────────────────────┘ │ ilt_levelset + BibTeX   │  │
│                                               └─────────────────────────┘  │
└───────────────────────────────────┬────────────────────────────────────────┘
                                    │ PyO3 + NumPy (crates/nanoopc-py, Maturin)
┌───────────────────────────────────▼────────────────────────────────────────┐
│      Python SDK、Agent CLI 与 MCP 服务器 (python/nanoopc + skills/)         │
│  • layouttk / NumPy / PyTorch 桥接与 OPC/ILT 更新回调     │
│  • CLI-Anything 风格 JSON/REPL/Batch CLI (`nanoopc`)                       │
│  • 标准 MCP JSON-RPC 2.0 Stdio 服务器 (`nanoopc-mcp`) + Agent Skill         │
└────────────────────────────────────────────────────────────────────────────┘
```

---

## 内置学术论文求解器

每个求解器均绑定结构化文献元数据（`SolverMetadata` + `PaperCitation`），在 Rust、Python、CLI、MCP 与 GUI 引用卡片中统一展示。完整参考文献见 [docs/REFERENCES.md](docs/REFERENCES.md) 与 [docs/references.bib](docs/references.bib)。

| Solver ID | 类别 | 核心数学原理 | 主要同行评审文献 |
| --- | --- | --- | --- |
| `rule_opc` | 规则法 OPC | 边缘偏置 + 线端锤头延伸（Hammerhead）+ 内外拐角衬线（Serif） | N. B. Cobb & A. Zakhor, *Proc. SPIE 2440*, 1995 — [DOI: 10.1117/12.209263](https://doi.org/10.1117/12.209263) |
| `mbopc_epe` | 边缘 EPE MBOPC | 拐角感知边缘分段、MEP 有符号 EPE 射线二分采样、阻尼法向位移与 MRC 合法化 | N. B. Cobb et al., *Proc. SPIE 2726*, 1996 — [DOI: 10.1117/12.240907](https://doi.org/10.1117/12.240907); *SPIE 3051*, 1997 — [DOI: 10.1117/12.275977](https://doi.org/10.1117/12.275977); UC Berkeley Ph.D., 1998 |
| `mbopc_intensity` | 光强斜率 MBOPC | 在 MEP 直接基于 $\Delta s_i = -\alpha (I(p_i) - I_{\text{th}})/\max(\|\partial I/\partial n\|, g_{\min})$ 更新边缘位移 | P. Yu & D. Z. Pan, *Proc. IEEE/ACM ICCAD*, 2007 — [DOI: 10.1109/ICCAD.2007.4397371](https://doi.org/10.1109/ICCAD.2007.4397371) |
| `ilt_pixel` | 连续像素 ILT | Sigmoid 掩膜松弛 $M=\sigma(\theta_M P)$、可微光刻胶、$L_2$ + 全变分（TV）+ 二值化正则 + Rust SOCS 伴随 | A. Poonawala & P. Milanfar, *IEEE Trans. Image Processing*, 2007 — [DOI: 10.1109/TIP.2006.891332](https://doi.org/10.1109/TIP.2006.891332) |
| `ilt_mosaic` | 工艺窗口 ILT | 标称保真度与多工艺角 PVBand（$\|Z_{\text{out}} - Z_{\text{in}}\|^2$）联合优化，采用 ICCAD-2013 指标评估 | J.-R. Gao 等, *Proc. 51st ACM/IEEE DAC*, 2014 — [DOI: 10.1145/2593069.2593163](https://doi.org/10.1145/2593069.2593163); S. Banerjee 等, *ICCAD*, 2013 — [DOI: 10.1109/ICCAD.2013.6691131](https://doi.org/10.1109/ICCAD.2013.6691131) |
| `ilt_levelset` | 水平集曲线 ILT | 有符号距离函数 $\phi(x,y)$ 速度场演化 + 平均曲率正则化 + Godunov PDE 重新初始化 | Y. Shen, N. Wong & E. Y. Lam, *Optics Express*, 2009 — [DOI: 10.1364/OE.17.023690](https://doi.org/10.1364/OE.17.023690); Y. Shen 等, *Optics Express*, 2011 — [DOI: 10.1364/OE.19.005511](https://doi.org/10.1364/OE.19.005511) |

**光学与光刻胶模型**：Hopkins/SOCS（[Hopkins 1953](https://doi.org/10.1098/rspa.1953.0071)；[Pati & Kailath 1994](https://doi.org/10.1364/JOSAA.11.002438)）、二维离散光源 Abbe 参考模型、Gaussian PSF；恒定阈值（CTR）、可微 Sigmoid 与可变阈值光刻胶 VTR（[Cobb 等 1997](https://doi.org/10.1117/12.275977)）。

---

## 学术论文复现目录（`papers/`）

独立目录 [`papers/`](papers/README.zh-CN.md) 仅使用 `nanoopc` 公共 Python SDK 洁净室复现了 **8 篇** 同行评审 OPC/ILT 论文，提供 CrossRef 核验的 [`papers/REFERENCES.bib`](papers/REFERENCES.bib) 与逐公式行内引用注释：

- **DiffOPC**（Chen, Yang, Ren, Yu, Pan, *ICCAD 2024*, DOI `10.1145/3676536.3676764`）— [`papers/reproduce_diffopc.py`](papers/reproduce_diffopc.py)
- **CurvyILT**（Yang & Ren, *ISPD 2025*, DOI `10.1145/3698364.3705343`）— [`papers/reproduce_curvyilt.py`](papers/reproduce_curvyilt.py)
- **A2-ILT**（Wang, Jiang, Wong, Young, *DAC 2022*, DOI `10.1145/3489517.3530579`）— [`papers/reproduce_a2ilt.py`](papers/reproduce_a2ilt.py)
- **Multi-Level ILT & OpenILT**（Sun 等, *DAC 2023*, DOI `10.1109/DAC56929.2023.10247704`；Zheng 等, *ASICON 2023*, DOI `10.1109/ASICON58565.2023.10396314`）— [`papers/reproduce_multilevel_ilt.py`](papers/reproduce_multilevel_ilt.py)
- **GPU-Enabled Level-Set ILT**（Yu 等, *DATE 2021* / *IEEE TCAD 2023*, DOI `10.1109/TCAD.2022.3175939`）— [`papers/reproduce_gpu_levelset.py`](papers/reproduce_gpu_levelset.py)
- **CTM-SRAF**（Yu 等, *IEEE TCAD 2023*, DOI `10.1109/TCAD.2023.3239559`）— [`papers/reproduce_ctm_sraf.py`](papers/reproduce_ctm_sraf.py)
- **Scalable 2nd-Order ILT**（Zheng, Yu, Yu, Wong, *DATE 2026*, DOI `10.23919/DATE69613.2026.11539366`）— [`papers/reproduce_second_order_ilt.py`](papers/reproduce_second_order_ilt.py)
- **Neural-ILT / GAN-OPC 协同优化**（Jiang 等, *IEEE TCAD 2022*, DOI `10.1109/TCAD.2021.3109556`；Yang 等, *IEEE TCAD 2020*, DOI `10.1109/TCAD.2019.2939329`）— [`papers/reproduce_neural_ilt_coopt.py`](papers/reproduce_neural_ilt_coopt.py)

```bash
python papers/benchmark_papers.py --templates iccad13_m1_193i via_array_193i_quasar
```

---

## 光刻模型与版图成对标定模板

通过 `nanoopc.templates` 直接加载经过物理 $k_1$ 标定的成对 `(光刻模型 + 版图)` 配方，避免模型波长/NA 与版图特征尺寸错配：

```python
import nanoopc as nopc

tpl = nopc.load_template("iccad13_m1_193i")  # 32 nm M1，193i NA=1.35 环形照明，k1=0.39，4 nm 像素
res = tpl.run_solver("ilt_mosaic")
print(tpl.k1, res.metrics_after["l2_error_pixels"], res.metrics_after["pvband_nm2"])
```

```bash
nanoopc template list --json
nanoopc template run iccad13_m1_193i --solver ilt_levelset --output-dir out --json
```

全部 8 套内置模板详情见 [Python API 参考手册](docs/zh-CN/api_reference.md#2-光刻模型与版图成对标定模板)。

---

## 安装方式

### 方式一：下载安装包

发布后，可在 [GitHub Releases](https://github.com/nanoOPC/nanoOPC/releases) 下载对应平台的安装包。若暂未提供安装包，可按下文从源码编译。

- **macOS（Apple Silicon & Intel）**：下载 `nanoOPC-<ver>-macos-arm64.dmg` 或 `nanoOPC-<ver>-macos-x86_64.dmg` → 打开并将 **`nanoOPC.app`** 拖入 Applications 即可双击启动（内置 `.oas`/`.gds` 文件关联与全部示例版图）。
  - *开源未公证应用提示*：首次打开请右键 → **打开**，或在终端执行 `xattr -dr com.apple.quarantine /Applications/nanoOPC.app`。
- **Windows（x86_64）**：下载 `nanoOPC-<ver>-windows-x86_64.zip` → 解压后直接双击 **`nanoOPC.exe`** 启动原生窗口（无黑色控制台弹窗）。
- **Linux（x86_64）**：下载 `nanoOPC-<ver>-linux-x86_64.tar.gz` → 解压后直接运行 **`./nanoopc-gui`**（附带 `run-nanoopc.sh` 与 `nanoopc.desktop` 桌面快捷方式）。
- **Python ABI3 Wheel（`cp311-abi3`）**：支持 macOS / Linux / Windows，Python 3.11+ 直接 `pip install nanoopc-*.whl`。

### 方式二：从源码编译（Rust 1.95+ & Python 3.11+）

```bash
git clone https://github.com/nanoOPC/nanoOPC.git
cd nanoOPC

# 1. 编译纯 Rust 跨平台原生桌面 GUI
cargo build --release -p nanoopc-gui

# 2. 编译 Python SDK、Agent CLI 与 MCP 服务器（无需安装 Qt）
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python maturin numpy click "layouttk>=0.5.0" pytest ruff
VIRTUAL_ENV=$PWD/.venv .venv/bin/maturin develop --release
```

> **Linux 源码编译 GUI 说明**：请先安装 GTK/OpenGL 开发头文件（`sudo apt-get install libgtk-3-dev libxkbcommon-dev libgl1-mesa-dev pkg-config`）。

---

## 快速开始

### 1. 纯 Rust 跨平台原生 GUI

```bash
./target/release/nanoopc-gui examples/layouts/canonical/m1_benchmark.oas
# 或打开开源 SKY130 标准单元 OASIS：
./target/release/nanoopc-gui examples/layouts/sky130/sky130_fd_sc_hd__inv_1.oas
# 或通过 CLI 快捷启动：
.venv/bin/nanoopc gui examples/layouts/canonical/l_corner.oas
```

在原生 GUI 中你可以：
- 通过系统原生对话框打开任意 `.oas` / `.gds` 版图，或一键加载 6 套经典计算光刻教学版图。
- 独立开关每一层检视叠加：**Original OASIS**、**Context**、**Optimized Mask**、**Segmentation Points**（青色原始拐角 / 橙色近拐角分段 / 黄色均分顶点 + 外法线）、**Model Evaluation Points（MEPs）**（绿色通过 `+` / 红色违例 `o` + 有符号 EPE 矢量）、**Aerial Image**、**Printed Contour**、**PVBand Corners** 与 **ILT Field**。
- 点击右侧 **Model Eval Points** 或 **Segmentation Pts** 表格任意行（或直接点击画布标记），视口立即高亮并缩放聚焦该点。
- 在 **Optical & Resist Model** 中查看二维光源。填色表示照明形状，亮点表示仿真实际使用的采样点，外圈为单位光瞳。还可查看 **迭代收敛曲线**、**SOCS 特征值谱**与**论文引用卡片**（含 DOI 链接与一键复制 BibTeX）。
- 拖动 **Before/After Wipe** 卷帘滑块对比优化前后空间像，并导出 **对比 OASIS** 或 **全版图替换 OASIS**。
- 点击 **Ruler** 或按 `R`，在版图上点两下即可读取距离和带符号的 ΔX、ΔY，单位为 nm。**Snap to segment** 默认开启，端点会吸附到 8 个屏幕像素内最近的可见线段，吸附位置以方框标出。放置第二点时按住 `Shift` 可约束到 X 或 Y 轴，并吸附到量测线与边缘的交点。用 **Clear ruler** 或 `Esc` 清除。

#### 浏览器版图检查

```bash
nanoopc web examples/layouts/canonical/l_corner.oas
```

在浏览器打开本机的 `.oas` 或 `.gds`，选择单元并开关图层。量取 OPC correction 时，打开导出的 [OPC 检查版图](#opc-检查版图)，同时显示原始 target 和校正后掩膜。**Ruler**、**Snap to segment**、`Shift`、`Esc` 与原生 GUI 的操作一致。缩放和平移时，两个端点保持在原有版图坐标。

查看器在本机运行。直接执行 `nanoopc web` 可在浏览器选取文件。超过浏览器 64 MiB 上传上限的文件可以在命令行传入路径。

### 2. Python SDK 与自定义算法开发

```python
import nanoopc as nopc

# 读取 OASIS/GDSII（也可通过 nopc.from_layouttk 直接接收内存中的 layouttk.Layout / Region）
clip = nopc.load_layout("examples/layouts/canonical/l_corner.oas", layer="1/0")

# 运行任意内置 Rust 论文求解器
res = nopc.run_solver(clip, solver="ilt_mosaic", optical="arf_193_immersion")
print(f"L2: {res.metrics_before['l2_error_pixels']:.0f} -> {res.metrics_after['l2_error_pixels']:.0f} px")
print(f"PVBand: {res.metrics_before['pvband_nm2']:.0f} -> {res.metrics_after['pvband_nm2']:.0f} nm²")
print(f"SegPts: {len(res.segmentation_points)} | MEPs: {len(res.meps_after)} | Time: {res.total_runtime_ms:.1f} ms")

# 导出多图层对比 OASIS 与全版图替换 OASIS
res.save_comparison_layout("out/l_corner_compare.oas")
res.save_replacement_layout("out/l_corner_full.oas")
```

每个算法只写一个更新函数。SDK 负责准备目标和模型、每轮量测、选择结果以及导出版图。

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

测点强度、边缘偏移、分段几何和自定义目标函数的用法见 [Python 算法指南](docs/zh-CN/developer_guide.md)。

### 3. AI-Agent CLI、REPL、批处理与 MCP 服务

```bash
# 机器可读 CLI 自发现（CLI-Anything 范式）
.venv/bin/nanoopc describe --json

# 盘点 OASIS 版图、Segmentation Points 与初始 MEPs
.venv/bin/nanoopc layout inspect examples/layouts/canonical/m1_benchmark.oas --json
.venv/bin/nanoopc segment inspect examples/layouts/canonical/m1_benchmark.oas --layer 1/0 --json

# 无头运行求解器并导出全版图 OASIS、对比 OASIS 及 JSON/Markdown 报告
.venv/bin/nanoopc solve run examples/layouts/canonical/m1_benchmark.oas \
  --solver ilt_mosaic --preset arf_193_immersion \
  --output-dir out --base-name m1_mosaic --format oas --json

# 一键横向对比 6 个求解器
.venv/bin/nanoopc solve compare examples/layouts/canonical/m1_benchmark.oas --layer 1/0

# 有状态交互式 REPL（支持 undo）
.venv/bin/nanoopc repl --json

# JSONL 批处理流
.venv/bin/nanoopc batch jobs.jsonl
```

**接入 Claude Code / Cursor / Codex / Antigravity MCP 服务器**：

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

将 [skills/nanoopc/SKILL.md](skills/nanoopc/SKILL.md) 放入 Agent 的 Skill 目录即可实现免提示词自发现。

---

### 4. 全版图分块 OPC 与边界缝合

`solve tiled` 对 OASIS 或 GDSII 中选定顶层单元的目标层运行内置求解器。各块读取相邻图形作为光学上下文，只写回自己的核心区。接缝使用跨越块边界的窗口重算。拼合后重新仿真，检查所有接缝及其外侧保护带的误差是否增加。

```bash
.venv/bin/python examples/scripts/tiled_epe_demo.py --output-dir out/epe_demo
nanoopc web out/epe_demo/contact_review.oas
```

120 nm 接触孔样例回读拼合掩膜，用 336 个固定点验收。标称平均绝对 EPE 从 **32.92 降至 0.74 nm**，最大绝对 EPE 从 **36.06 降至 3.08 nm**，低于 **12 nm（10% CD）**。8 个 tile 保留了两处接缝修复，三个预设工艺角的最坏绝对 EPE 为 **9.30 nm**。[验收方法和量测明细](docs/TILING.md)。

用 `--top-cell` 和 `--layer` 选择单元和目标层。校正图形写入输出的顶层单元，其他图层保留层级。直接调用 CLI 时，`.tiling.json` 记录各接缝的坐标、修复前后误差像素数和修复状态。可用原生 GUI 或 `nanoopc web stitched.oas` 打开结果，也可从 Python 调用 `nanoopc.run_tiled_solver`。[分块参数与报告说明](docs/TILING.md) · [重叠窗口参考文献](docs/REFERENCES.md#liao2022distributedopc)。

---

## 实测性能基准

运行 `.venv/bin/python examples/scripts/benchmark_solvers.py` 与 `.venv/bin/python papers/benchmark_papers.py --templates iccad13_m1_193i via_array_193i_quasar` 可在本地复现（Apple Silicon CPU，Rust Release 模式）。

### 核心引擎加速实测（精确带限子网格 SOCS + Rust 原生 `ops`，精度误差 `< 1e-11`）

| 算子 / 流程（`iccad13_m1_193i`，24 SOCS 核，3 工艺角） | 优化前 | 优化后 | 加速比 |
| :--- | ---: | ---: | ---: |
| `ops.signed_distance_field`（`200×216`，精确 2D EDT） | 235.59 ms | **0.36 ms** | **645×** |
| `OpticalModel.litho_loss_and_grad`（`200×216`，3 工艺角融合伴随） | 16.01 ms | **1.41 ms** | **11.4×** |
| `OpticalModel.forward_with_vjp`（`200×216`，单工艺角） | 3.17 ms | **0.36 ms** | **8.7×** |
| `Rust ilt_mosaic`（`200×216`，25 轮，3 工艺角） | 611.00 ms | **72.46 ms** | **8.4×** |
| `OpticalModel.evaluate_mask`（`200×216`，3 工艺角 + MEP） | 8.20 ms | **1.19 ms** | **6.9×** |
| `ops.curvilinear_morph_filter`（`200×216`，r=1 + 精确 VJP） | 2.13 ms | **0.47 ms** | **4.5×** |
| `OpticalModel.simulate_corners`（`800×810` @ 1 nm，24 核 3 工艺角） | ~260 ms\* | **2.14 ms** | **~120×** |
| `OpticalModel.litho_loss_and_grad`（`800×810` @ 1 nm，3 工艺角融合） | ~580 ms\* | **7.01 ms** | **~83×** |

*\*对照同一 `800×810` 网格上的未裁剪全网格 24 核 3 工艺角二维复数 FFT；带限子网格在正反向与伴随上均满足 `< 1e-11` 精确等价（由 `bandlimited_subgrid_matches_full_grid_forward_and_adjoint` 持续回归验证）。*

### L-Corner（`l_corner.oas`，ArF 193 nm 浸没式 NA 1.35，6 nm 像素，32 个 MEP）

| 求解器 | 优化前 L2 (px) | 优化后 L2 (px) | 优化后 PVBand (nm²) | 优化前平均 \|EPE\| (nm) | 优化后平均 \|EPE\| (nm) | EPE 违例 | 耗时 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rule_opc` | 205 | 119 | 5,580 | 9.18 | 5.86 | 18/32 | **20.0** |
| `mbopc_epe` | 205 | 120 | 6,732 | 9.18 | **1.35** | **0/32** | **20.7** |
| `mbopc_intensity` | 205 | 132 | 6,516 | 9.18 | **1.34** | **0/32** | **16.9** |
| `ilt_pixel` | 205 | 24 | 5,148 | 9.18 | 3.32 | 10/32 | **28.6** |
| `ilt_mosaic` | 205 | **23** | **4,248** | 9.18 | 3.74 | 8/32 | **29.1** |
| `ilt_levelset` | 205 | 40 | 4,356 | 9.18 | 3.11 | 10/32 | **39.4** |

### SKY130 标准单元反相器（`sky130_fd_sc_hd__inv_1.oas`，层 `67/20`，KrF 248 nm，311 个 MEP）

| 求解器 | 优化前 L2 (px) | 优化后 L2 (px) | 优化后 PVBand (nm²) | 优化前平均 \|EPE\| (nm) | 优化后平均 \|EPE\| (nm) | 耗时 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `mbopc_epe` | 715 | 477 | 123,392 | 23.05 | 8.63 | **36.5** |
| `mbopc_intensity` | 715 | 477 | 121,600 | 23.05 | **8.59** | **55.7** |
| `ilt_mosaic` | 715 | 408 | 79,872 | 23.05 | 17.70 | **92.8** |
| `ilt_levelset` | 715 | **217** | **67,328** | 23.05 | 12.87 | **93.9** |

8 篇复现论文与内置求解器在 `iccad13_m1_193i` 和 `via_array_193i_quasar` 上的完整 11 方法对照表见 [`papers/README.zh-CN.md`](papers/README.zh-CN.md)。

---

## 对比 OASIS 图层约定

### 模拟印刷轮廓与 OPC 量测

```bash
nanoopc solve run examples/layouts/canonical/l_corner.oas \
  --solver mbopc_intensity --pixel-nm 8 --output-dir out --base-name l_corner
```

在 KLayout 中打开 `l_corner_printed_contours.oas`，叠加目标 `1/0`、OPC 前标称印刷轮廓 `9/0` 和 OPC 后标称印刷轮廓 `10/0`。轮廓由前后两张空中像在同一个标称光刻胶阈值处提取，沿用版图坐标和 DBU。某次仿真没有印出图形时，对应的图层为空。

结合 `l_corner_report.md` 比较平均和 P95 |EPE|、超容差 MEP 数、L2 面积误差及 PVBand。L2 面积误差和 PVBand 以仿真像素为基础计算，使用可变阈值光刻胶时，MEP 的 EPE 使用各测点的局部阈值。

也可以从 GUI 选择 **Export Printed Contours**，或调用 Python SDK 的 `result.save_printed_contour_layout("printed.oas")`。MCP 的 `run_opc_ilt` 接收 `export_printed_contours_path`。这三种入口都支持 `.oas` 和 `.gds`。

### OPC 检查版图

给上面的命令加上 `--embed-opc-review`，可将以下图层写入 `l_corner_full.oas` 的同一个顶层单元：

| 默认层号 | 内容 |
| --- | --- |
| 输入目标层 | 修正后的 OPC mask |
| 源图层 | 原始 SRAF／SRIF，如有 |
| `900/0` | OPC 前标称印刷轮廓 |
| `900/1` | OPC 后标称印刷轮廓 |
| `900/2` | 原始 target |
| `900/3` | Segmentation points |
| `900/4` | Model evaluation points（MEP），如有 |

如果 900 已被占用，nanoOPC 使用后续空闲层号。JSON 的 `opc_review_layers` 字段列出实际图层，OASIS 同时保存可辨识的图层名称。对于使用 SRAF／SRIF 图层名称的 OASIS，程序自动识别辅助图形。其他版图可用 `--sraf-layer 30/0 --srif-layer 31/0` 指定，可重复填写以标记多层。辅助图形与 target 共用同一个源层时，需要先在源版图中分层才能独立标注。

在 GUI 中勾选 **Include OPC review layers in full layout** 后点 **Export Full OASIS**。Python 调用 `path, layers = result.save_opc_review_layout("full.oas")`，也可传入 `sraf_layers` 和 `srif_layers`。MCP 使用 `export_replacement_path` 和 `embed_printed_contours: true`，并支持同名辅助层参数。

### 边缘分段与评估点放置

分段决定边缘可以独立移动的区间，MEP 放置决定在这些区间的哪里测量 EPE。两项准备工作都可以独立运行，在 OPC 开始前完成。MBOPC 每轮用新掩模在固定坐标重新量测，量测值驱动边缘位移。规则 OPC 和内置 ILT 用这些点记录边缘误差。默认采用 `corner_aware` 分段与 `uniform_per_fragment` 放点。

| 选项 | 方法 |
| --- | --- |
| `--fragmentation diff_opc` | 按 DiffOPC 算法 1 从每条原始边的中点向两端按设定长度分段。长度不超过两倍设定值的边从中点一分为二。nanoOPC 按边的弧长处理斜边，遇到过短的角部余段时在各半边上均分。 |
| `--mep-placement fragment_midpoint` | 每个片段在中点放一个 MEP，可作为对照。 |
| `--mep-placement baseline_max_epe` | 对未校正目标做一次标称仿真，在各片段 10%、30%、50%、70%、90% 处测量，选择绝对 EPE 最大的点。中点在并列时优先，选定后在 OPC 全程使用相同的目标坐标。 |

分段选项采用论文中的几何规则。模型选点借鉴了针对空中像起伏的自适应放点研究，在 nanoOPC 中简化为一次测量的固定选点。 [Chen 等，ICCAD 2024，算法 1](https://www.cse.cuhk.edu.hk/~byu/papers/C240-ICCAD2024-DiffOPC.pdf#page=3) · [Bahnas 等，SPIE 2006](https://doi.org/10.1117/12.660180)

```bash
nanoopc solve run examples/layouts/canonical/l_corner.oas \
  --solver mbopc_intensity --pixel-nm 8 --fragmentation diff_opc --max-segment-nm 80 \
  --mep-placement baseline_max_epe --include-meps --output-dir out --embed-opc-review
```

`segment inspect` 接收同样的分段和放点参数，可以在启动 OPC 前查看结果。GUI 在 **Segmentation and MEP placement** 中设置，载入版图即可预览分段，求解后可查看量测值。Python 可用 `OpticalModel.prepare_target()` 独立生成目标和测点，然后传给 `evaluate_mask()` 量测不同的掩模。求解时在 `solver_config["segmentation"]` 传入 `fragmentation`、`mep_placement` 和 `max_segment_len_nm`。MCP 的检查、求解和对比工具接收 `fragmentation`、`mep_placement` 和 `max_segment_nm`。

比较不同选点策略时，用同一套独立且足够密集的验证点重新量测 EPE，并检查 L2 和 PVBand。

### 通用对比版图

导出的对比 `.oas`/`.gds` 文件可直接用 `nanoOPC`、`layouttk` 或 KLayout 回读验证：

| Layer/Datatype | 图层含义 |
| --- | --- |
| `1/0` | 原始 OASIS 目标版图多边形 |
| `2/0` | 优化后的 OPC / ILT 掩膜多边形 |
| `10/0` | 标称工艺角打印轮廓 |
| `11/0` | 工艺窗口外轮廓（过曝 / 最佳焦面） |
| `12/0` | 工艺窗口内轮廓（欠曝 / 离焦） |
| `20/0` | Segmentation Point 分段点菱形标记 |
| `21/0` | Model Evaluation Point（MEP）菱形标记 |

---

## 文档导航

| 主题 | 简体中文 | English |
| --- | --- | --- |
| Python SDK、CLI 与 MCP 完整 API 手册 | [api_reference.md](docs/zh-CN/api_reference.md) | [api_reference.md](docs/en/api_reference.md) |
| 学术论文复现目录（8 篇论文 + BibTeX） | [papers/README.zh-CN.md](papers/README.zh-CN.md) · [REFERENCES.bib](papers/REFERENCES.bib) | [papers/README.md](papers/README.md) |
| 总体架构设计与分阶段路线图 | [design_and_roadmap.md](docs/zh-CN/design_and_roadmap.md) | [design_and_roadmap.md](docs/en/design_and_roadmap.md) |
| 光刻物理、Hopkins/SOCS 与解析伴随推导 | [architecture.md](docs/zh-CN/architecture.md) | [architecture.md](docs/en/architecture.md) |
| Python SDK、自定义求解器、GUI 与 AI Agent 指南 | [developer_guide.md](docs/zh-CN/developer_guide.md) | [developer_guide.md](docs/en/developer_guide.md) |
| 示例版图与性能基准套件 | [examples/README.zh-CN.md](examples/README.zh-CN.md) | [examples/README.md](examples/README.md) |
| 分块 OPC 与接缝报告 | [docs/TILING.md](docs/TILING.md) | [docs/TILING.md](docs/TILING.md) |
| 算法、软件来源与 BibTeX | [docs/REFERENCES.md](docs/REFERENCES.md) · [references.bib](docs/references.bib) | — |
| LLM / AI 搜索索引、变更日志与学术引用元数据 | [llms.txt](llms.txt) · [docs/llms-full.txt](docs/llms-full.txt) · [CITATION.cff](CITATION.cff) · [CHANGELOG.md](CHANGELOG.md) | — |
| AI Agent Skill | [skills/nanoopc/SKILL.md](skills/nanoopc/SKILL.md) | — |
| 开源协议、第三方声明与 IP 审计报告 | [LICENSE](LICENSE) · [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) · [IP_AND_LICENSE_AUDIT.md](docs/IP_AND_LICENSE_AUDIT.md) | — |

---

## 常见问题（FAQ）

**nanoOPC 是什么？**
nanoOPC 是一个基于 MIT 协议的开源计算光刻（OPC / ILT / SRAF）与 OASIS/GDSII 版图量测平台，由高性能 Rust 核心、Python 研究 SDK、跨平台原生 GUI 及 AI-Agent CLI/MCP 组成。

**复现论文必须使用 GPU 或 PyTorch 吗？**
不需要。6 个内置求解器与 [`papers/`](papers/README.zh-CN.md) 中的全部 8 篇论文均可直接运行在普通 CPU 上（耗时 6–150 ms）；如需接入 U-Net/GAN 等深度学习模型，可通过可选的 `make_torch_litho_layer` 无缝接入 PyTorch 自动微分。

**带限子网格 SOCS 加速是否会损失数值精度？**
不会。在满足零混叠条件 $N_s \ge 4K + 1$ 时它是精确傅里叶恒等式：测试套件持续校验其与全网格 SOCS 正反向及伴随误差 `< 1e-11`，满秩 SOCS 与 Abbe 参考仿真误差 `< 1e-9`。

**如何规范引用 nanoOPC 及复现论文？**
引用平台请见根目录 [`CITATION.cff`](CITATION.cff)；引用全部复现论文可使用 [`papers/REFERENCES.bib`](papers/REFERENCES.bib) 或运行 `nanoopc citations bibtex`。

---

## 验证门禁与自动化发布

推送到 `main` 或向它发起 PR 会在 Linux、macOS 和 Windows 上运行 Rust、原生 GUI、Python SDK、CLI 和 MCP 检查。也可以在 [Actions → CI](https://github.com/nanoOPC/nanoOPC/actions/workflows/ci.yml) 里手动运行。

正式发布时更新 `Cargo.toml` 和 `pyproject.toml` 中的版本号，刷新 `Cargo.lock`，再推送匹配的 `v<版本号>` 标签。工作流会测试标签对应的提交，并构建四个原生 GUI 包、四个 Python ABI3 wheel、源码包及分块 EPE 样例 ZIP。测试和产物校验全部通过后，GitHub Release 会发布这些文件及 `SHA256SUMS.txt`。

`main` 上的发布工作流有改动时会自动试打包。在 [Actions → Release](https://github.com/nanoOPC/nanoOPC/actions/workflows/release.yml) 中选择 **Run workflow**，也可对指定分支或标签试打包。到运行页面下载 **release-assets** 即可拿到完整产物。正式发布由版本标签推送触发。

本地运行全量验证：

```bash
cargo fmt --all -- --check
cargo clippy -p nanoopc-core -p nanoopc-gui -p nanoopc-py --all-targets -- -D warnings
cargo test -p nanoopc-core -p nanoopc-gui --release
.venv/bin/ruff check python tests examples papers
.venv/bin/pytest -v
```

---

## 算法与软件参考文献

`nanoOPC` 基于 [MIT License](LICENSE) 开源，定位为计算光刻教学与算法研发平台。模块索引记录算法来源、项目改编、依赖软件及样例来源。[项目参考文献](docs/REFERENCES.md)。

可用 CLI 导出内置学术引用。

```bash
nanoopc citations bibtex --output references.bib
```
