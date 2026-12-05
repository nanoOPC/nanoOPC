# nanoOPC 总体架构设计与分阶段实施路线图

[English](../en/design_and_roadmap.md) | 简体中文

## 1. 设计目标与第一性原理原则

`nanoOPC` 从第一性原理出发，抛弃历史包袱，旨在打造一个兼具**教学直观性、算法研究扩展性与 AI-Agent 原生友好性**的现代计算光刻（OPC & ILT）平台：

1. **可追溯的算法来源**。按模块记录公开方法、项目改编、软件依赖、DOI 和 BibTeX。[参考文献索引](../REFERENCES.md)。
2. **高性能 Rust 原生内核**：基于 Rust 2024（`crates/nanoopc-core`），直接复用 `layouttk` 实现整数 DBU 精度的 OASIS/GDSII 读写与区域几何布尔运算；结合 `rustfft` + `rayon` + `nalgebra` 实现多线程二维 FFT、精确对偶空间 Hopkins TCC → SOCS 分解与精确解析伴随梯度（VJP）。
3. **跨平台纯 Rust 原生 GUI**：采用纯 Rust `eframe`/`egui` + `rfd` 原生文件对话框构建（`crates/nanoopc-gui`），编译为单个零外部运行时依赖的原生桌面程序，原生支持 **macOS、Windows、Linux**，全栈 MIT / Apache-2.0 许可（无 Qt/LGPL 依赖包袱），支持实时检视 **原始 OASIS、Segmentation Points、Model Evaluation Points（MEPs）、EPE 矢量、空间像、优化掩膜、PVBand 工艺窗口、收敛曲线、SOCS 特征谱与学术引用卡片**。
4. **Python 科学生态互通**：参考 `layouttk` 的 **PyO3 + Maturin** 架构（`crates/nanoopc-py` → `nanoopc._core`），提供零拷贝 NumPy 接口、`layouttk` 的 `Layout`/`Region`/`PolygonBatch` 无缝转换、`@nanoopc.register_solver` 自定义 Python 求解器插件机制以及可选 PyTorch 自动微分算子。
5. **AI-Agent 原生接口**：参考 `HKUDS/CLI-Anything` 与 `layouttk`，提供 JSON 优先 CLI（`--json`、`describe --json`、带 `undo` 的有状态 `repl --json`、`batch jobs.jsonl`）、标准 **MCP** JSON-RPC 2.0 stdio 服务器（`nanoopc-mcp`）以及即插即用的 Agent Skill（`skills/nanoopc/SKILL.md`）。

---

## 2. 系统总体架构

```text
┌────────────────────────────────────────────────────────────────────────────┐
│  纯 Rust 原生跨平台 GUI (crates/nanoopc-gui: eframe/egui + rfd, Mac/Win/Lin) │
│  • 物理 nm 坐标交互视口（OASIS / SegPts / MEPs / EPE / 空间像 / PVBand）     │
│  • 实时光源/光瞳预览、收敛曲线与 SOCS 谱图、论文引用卡片与原生 OASIS 导出      │
└───────────────────────────────────┬────────────────────────────────────────┘
                                    │ 零开销 Rust 原生调用
┌───────────────────────────────────▼────────────────────────────────────────┐
│                    Rust 核心数值引擎 (crates/nanoopc-core)                   │
│  ┌──────────────┐ ┌─────────────────────────┐ ┌─────────────────────────┐  │
│  │ layouttk 0.5 │ │ Hopkins/SOCS + 精确伴随  │ │ 6 个同行评审论文求解器    │  │
│  │ OASIS/GDSII  │ │ Abbe / Gaussian / VTR   │ │ rule_opc, mbopc_epe,    │  │
│  │ 整数 DBU 网格 │ │ rustfft + rayon FFT2D   │ │ mbopc_intensity,        │  │
│  │ 布尔与 MRC   │ │ 多工艺角 PVBand 量测     │ │ ilt_pixel, ilt_mosaic,  │  │
│  └──────────────┘ └─────────────────────────┘ │ ilt_levelset + 引用注册  │  │
│                                               └─────────────────────────┘  │
└───────────────────────────────────┬────────────────────────────────────────┘
                                    │ PyO3 + NumPy (crates/nanoopc-py, Maturin)
┌───────────────────────────────────▼────────────────────────────────────────┐
│      Python SDK、Agent CLI 与 MCP 服务器 (python/nanoopc + skills/)         │
│  • layouttk / NumPy / PyTorch 桥接 & @register_solver 自定义算法开发接口     │
│  • CLI-Anything 风格 JSON/REPL/Batch CLI (`nanoopc`)                       │
│  • 标准 MCP JSON-RPC 2.0 Stdio 服务器 (`nanoopc-mcp`) + Agent Skill         │
└────────────────────────────────────────────────────────────────────────────┘
```

---

## 3. 内置同行评审论文求解器规格

| Solver ID | 类别 | 核心数学形式 | 主要学术引用 |
| --- | --- | --- | --- |
| `rule_opc` | 规则法 OPC | 边缘偏置 + 线端锤头延伸 + 内外拐角衬线 | Cobb & Zakhor, *Proc. SPIE 2440*, 1995 (`10.1117/12.209263`) |
| `mbopc_epe` | 边缘 EPE MBOPC | 拐角感知边缘分段 + MEP 有符号 EPE 反馈 + MRC 合法化 | Cobb et al., *Proc. SPIE 2726/3051*, 1996/1997 (`10.1117/12.240907`, `10.1117/12.275977`); Cobb 1998 |
| `mbopc_intensity` | 光强斜率 MBOPC | 在 MEP 直接执行 $\Delta s_i = -\alpha (I - I_{\text{th}})/\max(|\partial I/\partial n|, g_{\min})$ | Yu & Pan, *ICCAD*, 2007 (`10.1109/ICCAD.2007.4397371`) |
| `ilt_pixel` | 连续像素 ILT | Sigmoid 掩膜松弛 + 可微光刻胶 + $L_2$ + TV + 二值化正则 + Rust SOCS 伴随 | Poonawala & Milanfar, *IEEE TIP*, 2007 (`10.1109/TIP.2006.891332`) |
| `ilt_mosaic` | 工艺窗口 ILT | 标称误差与多工艺角 PVBand 联合优化（ICCAD-2013 指标） | Gao 等, *DAC*, 2014 (`10.1145/2593069.2593163`); Banerjee 等, *ICCAD*, 2013 (`10.1109/ICCAD.2013.6691131`) |
| `ilt_levelset` | 水平集曲线 ILT | 有符号距离函数（SDF）演化 + 曲率正则 + Godunov 重新初始化 | Shen, Wong & Lam, *Optics Express*, 2009 (`10.1364/OE.17.023690`); Shen 等, 2011 (`10.1364/OE.19.005511`) |

---

## 4. 分阶段实施步骤与验收门禁

| 阶段 | 里程碑 | 核心交付物 | 验收门禁 |
| --- | --- | --- | --- |
| **Phase 1** | 工作区与工具链初始化 | Rust 2024 Cargo Workspace（`nanoopc-core`、`nanoopc-py`、`nanoopc-gui`）、Maturin `pyproject.toml`、`citation.rs` 文献库、保留 Apache-2.0 SKY130 示例 | `cargo check --workspace` |
| **Phase 2** | OASIS/GDSII 读写、分段与 MEP | `layouttk` 整数 DBU 读写/ROI/导出、拐角感知边缘分段（`SegmentationPoint`、`EdgeSegment`、`MepSite`）、MRC 检查、并行扫描线光栅化、Marching Squares 轮廓矢量化 | Rust 单元测试 + 外部 `layouttk inventory` 回读验证 |
| **Phase 3** | Hopkins/SOCS 光学与光刻胶引擎 | 多线程 `rustfft` 二维 FFT、对偶空间精确 TCC → SOCS 分解、精确解析伴随 VJP、Abbe/Gaussian 参考模型、CTR/Sigmoid/VTR 光刻胶与多工艺角 PVBand 量测 | Parseval $< 10^{-12}$、SOCS vs Abbe $< 10^{-9}$、伴随 vs 有限差分 $< 10^{-7}$ |
| **Phase 4** | 6 个论文级 OPC & ILT 求解器 | 独立实现 `rule_opc`、`mbopc_epe`、`mbopc_intensity`、`ilt_pixel`、`ilt_mosaic`、`ilt_levelset`，支持进度/取消回调与规范引用 | 6 个求解器全部量化改善成像质量并可回读 OASIS |
| **Phase 5** | PyO3 SDK、Agent CLI、MCP 与 Skill | `nanoopc._core` PyO3/NumPy 扩展、`.pyi` 类型存根、`layouttk`/PyTorch 适配、`@register_solver` Python 插件、JSON/REPL/Batch CLI、`nanoopc-mcp` 服务、`skills/nanoopc/SKILL.md` | `pytest -v` 全量通过（核心、6 求解器、自定义求解器、CLI/REPL/Batch、MCP） |
| **Phase 6** | 纯 Rust 跨平台原生 GUI | `crates/nanoopc-gui`（`eframe`/`egui` + `rfd`），物理 nm 交互画布、OASIS/Context/SegPts/MEPs/EPE/空间像/PVBand 图层、双向点击缩放表格、实时光源预览、收敛与 SOCS 图表、引用卡片与原生导出 | `cargo test -p nanoopc-gui --release`、`cargo build --release -p nanoopc-gui`、`cargo clippy --workspace --all-targets -- -D warnings` |
| **Phase 7** | 开源基准套件、双语文档与全量 QA | 6 套经典 OASIS 版图 + SKY130 OASIS/GDS 单元、基准与自定义求解器脚本、完整中英文文档、`docs/REFERENCES.md` + `docs/references.bib`、`THIRD_PARTY_NOTICES.md` | Rust + Clippy + Ruff + Pytest 零警告全绿通过 |
| **分块 OPC** | 分块并行与边界缝合 | [选定顶层单元的并行 OPC](../TILING.md)，含真实几何 Halo 与接缝复核 | OASIS/GDSII 回读与接缝量测 |

---

## 5. 后续演进路线

- **可微边缘 OPC（`diffopc`）**：引入可微边缘光栅化与 MRC 感知多边形梯度更新（Chen 等, ICCAD 2024）。
- **次分辨率辅助图形（SRAF）自动生成**：面向边缘 MBOPC 的干涉图（Interference Map）SRAF 放置模块。
- **全芯片规模扩展**。按区域流式读取几何，并在实际芯片版图上量测性能与接缝质量。
- **外部开源光学核适配器**：支持直接导入社区开源 SOCS 核文件包（OpenILT / LithoBench 约定格式）。
