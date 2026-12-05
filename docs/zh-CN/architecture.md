# nanoOPC 系统架构与第一性原理光刻物理推导

[English](../en/architecture.md) | 简体中文

## 1. 第一性原理分层设计

`nanoOPC` 将版图几何、光学物理、优化求解与交互界面清晰解耦，零历史包袱：

1. **整数 DBU 版图与几何层（`layout_io.rs`、`geometry.rs`）**：直接基于 Rust `layouttk` crate，在原始整数数据库单位（DBU）网格上执行 OASIS/GDSII 读写、布尔运算、偏置、ROI 裁剪与多边形分解（Fracture）。
2. **光学与光刻胶仿真引擎（`optics/`）**：纯 Rust 多线程二维 FFT 引擎（`rustfft` + `rayon`），原生支持 Hopkins/SOCS、Abbe 二维离散光源、Gaussian PSF 以及 CTR / Sigmoid / VTR 光刻胶模型。
3. **边缘分段与量测层（`geometry.rs`、`metrology.rs`）**：将 `EdgeSegment`、`SegmentationPoint`（原始拐角与分段顶点）和 `ModelEvaluationPoint`（光强、斜率、NILS、有符号 EPE 与违例状态）作为一等数据结构，贯穿求解、导出与 GUI 检视。
4. **纯学术求解器库（`solvers/`）**：6 个基于同行评审公开论文的 Clean-Room OPC/ILT 求解器，内嵌规范 IEEE/DOI/BibTeX 元数据。
5. **多形态用户与 Agent 接口（`crates/nanoopc-gui`、`crates/nanoopc-py`、`python/nanoopc/`）**：纯 Rust 跨平台原生 GUI（`eframe`/`egui` + `rfd`）、PyO3 + 零拷贝 NumPy 绑定、兼容 `layouttk`/PyTorch 的 Python SDK、CLI-Anything 范式 JSON/REPL/batch CLI、MCP JSON-RPC 2.0 stdio 服务与 Agent Skill。

---

## 2. 对偶空间精确 Hopkins TCC → SOCS 特征分解

根据 Hopkins 部分相干成像方程（Hopkins, 1953），晶圆空间像强度为：

$$I(\mathbf{r}) = \sum_{m=1}^{S} w_m \left| \mathcal{F}^{-1}\!\left\{ P(\mathbf{f} + \mathbf{s}_m; z)\,\hat{M}(\mathbf{f}) \right\}(\mathbf{r}) \right|^2$$

其中 $P(\mathbf{f}; z) = \mathbb{1}[\|\mathbf{f}\| \le \text{NA}/\lambda]\exp\!\big(i\tfrac{2\pi n_{\text{imm}}}{\lambda} z (1 - \sqrt{1 - (\lambda \|\mathbf{f}\|/n_{\text{imm}})^2})\big)$ 为浸没式离焦光瞳函数。

令矩阵 $A \in \mathbb{C}^{M_f \times S}$ 的各列为有效频率集合（$\|\mathbf{f}\| \le (1+\sigma_{\max})\text{NA}/\lambda$）上的加权平移光瞳 $\sqrt{w_m}\,P(\mathbf{f}_j + \mathbf{s}_m; z)$，则传输交叉系数矩阵精确满足 $\text{TCC} = A A^\dagger$。`nanoOPC` 不直接对大尺寸 $M_f \times M_f$ 矩阵分解，而是对紧凑的 $S \times S$ 厄米特 Gram 矩阵 $G = A^\dagger A$ 做精确 $2S \times 2S$ 实对称嵌入特征分解（`nalgebra::symmetric_eigen`）并结合改进 Gram-Schmidt 正交去重，直接得到精确 SOCS 核：

$$\hat{\Phi}_k = \frac{1}{\sqrt{\mu_k}} A \mathbf{v}_k, \qquad I(\mathbf{r}) = \text{dose} \sum_{k=1}^{K} \mu_k \left|\mathcal{F}^{-1}\!\left\{\hat{\Phi}_k \odot \hat{M}\right\}(\mathbf{r})\right|^2$$

- **数值精确性**：当 $K = S$ 时，SOCS 在最佳焦面与任意离焦工艺角下与 Abbe 精确求和的误差均 `< 1e-9`。
- **计算性能**：Gram 分解仅需约 2 ms 且与空间网格尺寸无关；单次正向仿真仅需 1 次正向 FFT 与 $K$ 次并行稀疏光瞳 IFFT。

---

## 3. ILT 与可微 OPC 的精确解析伴随梯度（Adjoint / VJP）

给定任意上游标量损失对空间像的梯度 $g_I = \partial \mathcal{L} / \partial I \in \mathbb{R}^{N_y \times N_x}$ 及前向缓存的相干场 $E_k = \mathcal{F}^{-1}\{\hat{\Phi}_k \odot \hat{M}\}$，损失对掩膜 $M$ 的精确解析梯度为：

$$\frac{\partial \mathcal{L}}{\partial M} = \text{Re}\!\left( \mathcal{F}^{-1}\!\left\{ 2\,\text{dose} \sum_{k=1}^{K} \mu_k \,\overline{\hat{\Phi}_k} \odot \mathcal{F}\!\left\{ g_I \odot E_k \right\} \right\} \right)$$

该解析伴随算子在单元测试中已与中心有限差分比对验证，误差 `< 1e-7`，同时驱动内置 `ilt_pixel`、`ilt_mosaic`、`ilt_levelset`、用户自定义 Python 求解器以及 PyTorch `SOCSLithoLayer`。

---

## 4. Segmentation Points、MEPs 与有符号 EPE 约定

- **Segmentation Points（分段点）**：将目标多边形边界切分为边缘片段的显式顶点，区分 `OriginalCorner`（原始拐角）、`CornerSplit`（近拐角分段点）与 `FragmentSplit`（长边均分点）。
- **Model Evaluation Points（MEPs / 模型评估点）**：每条 `EdgeSegment` 上的光学评估采样点，附带外法线单位矢量 $\mathbf{n}$（逆时针多边形指向图形外部）。
- **有符号 EPE**：
  - `signed_epe_nm > 0`：曝光轮廓超出目标边界（过宽 / 桥接风险）。
  - `signed_epe_nm < 0`：曝光轮廓缩入目标内部（过窄 / 线端回缩）。
- **NILS（归一化对数光强斜率）**：$\text{NILS} = \text{CD}_{\text{ref}} \cdot |\partial I / \partial n| / I$。
- **PVBand（工艺变化带）**：所有焦深/剂量工艺角曝光结果的并集与交集之差 $\bigcup_c Z_c \setminus \bigcap_c Z_c$（Banerjee 等, ICCAD 2013）。
