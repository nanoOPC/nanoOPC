# Algorithm and Software References / 算法与软件参考文献

本页按模块记录可复核的技术来源。论文采用 IEEE 式条目和稳定引用键，链接指向 DOI、出版方、作者存档或项目上游。算法依据、背景阅读、对照实现与项目依赖分别标注。改编范围以模块说明为准。

学术条目见 [BibTeX](references.bib)。`nanoopc citations bibtex` 可导出内置引用，求解器元数据使用相同的引用键。第三方软件和样例的许可与声明见 [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)。

## 模块引用索引 / Module index

源码路径相对于仓库根目录。表中的引用键链接到下方正式条目。

| 模块 | 算法、工程决策及其来源 |
| --- | --- |
| 光源、光瞳、Hopkins TCC、SOCS、Abbe 逐源成像、焦距/剂量工艺角（[`optics/mod.rs`](../crates/nanoopc-core/src/optics/mod.rs)） | 部分相干成像依据 [hopkins1953](#hopkins1953)，相干系统分解依据 [pati1994socs](#pati1994socs)。Abbe、光源形状、光瞳和工艺角的物理背景见 [mack2007lithography](#mack2007lithography)。离散源采样、双空间分解与伴随算子按项目的离散模型实现。Gaussian PSF 属教学近似。 |
| 光刻胶与曝光阈值（[`optics/mod.rs`](../crates/nanoopc-core/src/optics/mod.rs)） | 硬阈值及可微 sigmoid 见 [poonawala2007ilt](#poonawala2007ilt)。可变阈值受 [cobb1997vtr](#cobb1997vtr) 启发，项目用局部强度和梯度构造教学近似。 |
| FFT 和特征分解（[`optics/fft2d.rs`](../crates/nanoopc-core/src/optics/fft2d.rs)、`optics/mod.rs`） | 项目采用零全图转置带限 2D 实数 FFT（两行打包实数 FFT 与 Hermitian 共轭对称性）、精确零混叠带限子网格 SOCS 求解（$N_s \ge 4K + 1$，对正反向 FFT 与伴随均满足 $<10^{-11}$ 精确等价）、同离焦工艺角零 FFT 复用及多工艺角融合伴随 `litho_loss_and_grad`。FFT 和并行调度使用 [RustFFT](#rustfft) 和 [Rayon](#rayon)，特征分解使用 [nalgebra](#nalgebra)。 |
| 几何布尔、偏置、布局读写及图层叠加（[`geometry.rs`](../crates/nanoopc-core/src/geometry.rs)、[`layout_io.rs`](../crates/nanoopc-core/src/layout_io.rs)） | 使用 [layouttk](#layouttk) 解析 OASIS/GDSII、展开选定层的层级及做整数 DBU 几何运算，几何内核间接使用 [Clipper2 Rust](#clipper2)。掩膜规则的宽度/间距近似、诊断图层和导出命名由项目定义。 |
| 边缘分段与 MEP 布点（`geometry.rs`、[`metrology.rs`](../crates/nanoopc-core/src/metrology.rs)） | 拐角感知分段和采样点的基础见 [cobb1996socs](#cobb1996socs)、[cobb1998thesis](#cobb1998thesis) 和 [trouiller2006opc](#trouiller2006opc)。`diff_opc` 分段选项改编自 [chen2024diffopc](#chen2024diffopc) 的 Algorithm 1。`baseline_max_epe` 受 [bahnas2006adaptive_sites](#bahnas2006adaptive_sites) 启发，项目用一次标称仿真及五个候选点选取最大绝对 EPE。 |
| `rule_opc`（[`rule_opc.rs`](../crates/nanoopc-core/src/solvers/rule_opc.rs)） | 边缘偏置与角部辅助图形的公开背景见 [cobb1995fast](#cobb1995fast)。规则参数、偏置和几何合法化由项目定义。 |
| `mbopc_epe`、`mbopc_intensity`（[`mbopc.rs`](../crates/nanoopc-core/src/solvers/mbopc.rs)） | 前者依据 [cobb1996socs](#cobb1996socs) 和 [cobb1998thesis](#cobb1998thesis) 的 EPE 反馈。后者据 [yu2007intensity](#yu2007intensity) 的强度残差方法，使用局部法向斜率近似更新。阻尼、限幅和掩膜规则由项目定义。 |
| `ilt_pixel`、`ilt_mosaic`、`ilt_levelset`（[`ilt.rs`](../crates/nanoopc-core/src/solvers/ilt.rs)） | 像素松弛依据 [poonawala2007ilt](#poonawala2007ilt)，工艺窗口损失依据 [gao2014mosaic](#gao2014mosaic)，水平集演化依据 [shen2009levelset](#shen2009levelset) 和 [shen2011robust_levelset](#shen2011robust_levelset)。前两个像素求解器使用 [kingma2014adam](#kingma2014adam) 的 Adam 更新。[OpenILT](#openilt) 是独立评估框架的对照来源。 |
| 栅格化、轮廓矢量化（[`raster.rs`](../crates/nanoopc-core/src/raster.rs)） | 项目使用扫描线与超采样构造栅格，以 Marching Squares 提取等值线。二维等值线算法对照 [VTK](#vtkmarchingsquares)，按 [ramer1972](#ramer1972) 和 [douglas1973peucker](#douglas1973peucker) 简化折线。 |
| EPE、面积误差、PVBand（`metrology.rs`） | EPE 的物理意义和沿法向定位见 [cobb1998thesis](#cobb1998thesis)。面积、工艺窗口和 EPE 违例指标参照 [banerjee2013iccad](#banerjee2013iccad)。射线步进、二分、边缘采样及多工艺角汇总以项目实现为准。 |
| 全版图分块与边界缝合（[`tiling.rs`](../crates/nanoopc-core/src/tiling.rs)） | 并行处理带真实图形重叠区的窗口参考 [liao2022distributedopc](#liao2022distributedopc) §3.2。共享像素坐标、数据库单位上的不重叠写回区、跨缝重求解、误差带及其外缘的验收和回退均为 nanoOPC 实现。调度与几何分别使用 [Rayon](#rayon) 和 [layouttk](#layouttk)。 |
| GUI、Web、光源可视化和标尺（[`nanoopc-gui`](../crates/nanoopc-gui/src)、[`web_review.py`](../python/nanoopc/web_review.py)、[`_web_assets`](../python/nanoopc/_web_assets)） | GUI 使用 [egui/eframe](#egui) 和 [rfd](#rfd)，网页使用 [Canvas 2D](#canvas) 和 [Python HTTP 服务](#python-http)。光源预览由成像模块的实采样点生成，标尺按线段的最近点投影及纳米距离计算。GUI 强度色阶为 [Inferno](#inferno) 的分段近似。 |
| Python OPC/ILT 更新函数、论文复现算子与成对模板（[`callbacks.py`](../python/nanoopc/callbacks.py)、[`models.py`](../python/nanoopc/models.py)、[`ops.py`](../python/nanoopc/ops.py)、[`crates/nanoopc-core/src/ops.rs`](../crates/nanoopc-core/src/ops.rs)、[`templates.py`](../python/nanoopc/templates.py)、[`crates/nanoopc-py/src/lib.rs`](../crates/nanoopc-py/src/lib.rs)、[`papers/`](../papers/README.md)） | 标称与多工艺角可微光刻伴随（$L_2$/$L_p$、PVBand、空间注意力加权）在 Rust 中融合执行并通过 `ForwardCache` / 带限子网格复用相干场，并提供物理坐标互转、采样、矩形多边形化及跨网格重采样。`crates/nanoopc-core/src/ops.rs` 以原生 Rust 实现二维线性时间欧氏距离变换 [felzenszwalb2012edt](#felzenszwalb2012edt)、水平集重初始化/曲率流、可微形态学开闭及 VJP、$O(N)$ 可分离盒式滤波、TV 与掩膜复杂度指标。`templates.py` 提供光刻模型与版图成对标定模板（参照 [banerjee2013iccad](#banerjee2013iccad)、[chen2024diffopc](#chen2024diffopc)、[cobb1997vtr](#cobb1997vtr) 与 [sky130](#sky130)，全部为洁净室合成或 Apache-2.0 开源版图）。独立论文复现目录 [`papers/`](../papers/README.md) 含 [chen2024diffopc](#chen2024diffopc)、[yang2025curvyilt](#yang2025curvyilt)、[wang2022a2ilt](#wang2022a2ilt)、[sun2023multilevel](#sun2023multilevel)、[zheng2023openilt](#zheng2023openilt)、[yu2021gpulevelset](#yu2021gpulevelset)、[yu2023gpulevelset](#yu2023gpulevelset)、[yu2023ctmsraf](#yu2023ctmsraf)、[zheng2026ilt2ndopt](#zheng2026ilt2ndopt)、[jiang2020neuralilt](#jiang2020neuralilt)、[jiang2022neuralilt2](#jiang2022neuralilt2)、[yang2018ganopc](#yang2018ganopc) 与 [yang2020ganopc](#yang2020ganopc)。 |
| Python、CLI 和 MCP（[`nanoopc-py`](../crates/nanoopc-py)、[`python/nanoopc`](../python/nanoopc)） | 绑定使用 [PyO3](#pyo3) 与 [NumPy](#numpy)，可选自动微分桥接使用 [PyTorch](#pytorch)，构建使用 [Maturin](#maturin)，命令行使用 [Click](#click)。[CLI-Anything](#cli-anything) 提供接口设计参考。[MCP 规范](#mcp) 用于版本协商与 JSON-RPC 方法。 |
| 样例与基准（[`examples/layouts`](../examples/layouts)） | 教学图形由项目生成。SKY130 样例取自 [sky130_fd_sc_hd](#sky130)，各文件的来源、修订和 SHA-256 见本地清单。 |
| 工程设计（[`AGENTS.md`](../AGENTS.md)） | 深模块、信息隐藏、清晰接口和避免增加复杂度的准则见 [ousterhout2021philosophy](#ousterhout2021philosophy)。 |

## Optical Imaging & Resist Models

1. <a id="hopkins1953"></a> **[hopkins1953]** H. H. Hopkins, *"On the diffraction theory of optical images,"* *Proceedings of the Royal Society of London. Series A. Mathematical and Physical Sciences*, vol. 217, no. 1130, pp. 408–432, 1953. DOI: [10.1098/rspa.1953.0071](https://doi.org/10.1098/rspa.1953.0071).
   - *Used in*: `crates/nanoopc-core/src/optics/mod.rs` (Hopkins Transmission Cross-Coefficient formulation).
2. <a id="pati1994socs"></a> **[pati1994socs]** Y. C. Pati and T. Kailath, *"Phase-shifting masks for microlithography: automated design and mask requirements,"* *Journal of the Optical Society of America A*, vol. 11, no. 9, pp. 2438–2452, 1994. DOI: [10.1364/JOSAA.11.002438](https://doi.org/10.1364/JOSAA.11.002438).
   - *Used in*: `crates/nanoopc-core/src/optics/mod.rs` (Sum-of-Coherent-Systems eigen-decomposition of TCC).
3. <a id="cobb1997vtr"></a> **[cobb1997vtr]** N. B. Cobb, A. Zakhor, M. Reihani, F. Jahansooz, and V. N. V. Raghavan, *"Experimental results on optical proximity correction with variable-threshold resist model,"* *Proceedings of SPIE*, vol. 3051 (*Optical Microlithography X*), pp. 458–468, 1997. DOI: [10.1117/12.275977](https://doi.org/10.1117/12.275977).
   - *Used in*: `ResistModel::VariableThreshold` and `mbopc_epe`.

## OPC Solvers

4. <a id="cobb1995fast"></a> **[cobb1995fast]** N. B. Cobb and A. Zakhor, *"Fast, low-complexity mask design,"* *Proceedings of SPIE*, vol. 2440 (*Optical/Laser Microlithography VIII*), pp. 313–327, 1995. DOI: [10.1117/12.209263](https://doi.org/10.1117/12.209263).
   - *Used in*: `rule_opc` (`crates/nanoopc-core/src/solvers/rule_opc.rs`).
5. <a id="cobb1996socs"></a> **[cobb1996socs]** N. B. Cobb, A. Zakhor, and E. A. Miloslavsky, *"Mathematical and CAD framework for proximity correction,"* *Proceedings of SPIE*, vol. 2726 (*Optical Microlithography IX*), pp. 208–222, 1996. DOI: [10.1117/12.240907](https://doi.org/10.1117/12.240907).
   - *Used in*: `mbopc_epe` (`crates/nanoopc-core/src/solvers/mbopc.rs`) and edge segmentation (`geometry.rs`).
6. <a id="cobb1998thesis"></a> **[cobb1998thesis]** N. B. Cobb, *"Fast Optical and Process Proximity Correction Algorithms for Integrated Circuit Manufacturing,"* Ph.D. Dissertation, Department of Electrical Engineering and Computer Sciences, University of California, Berkeley, 1998. [University archive and dissertation](https://www2.eecs.berkeley.edu/Pubs/TechRpts/1998/8059.html).
   - *Used in*: `mbopc_epe` and EPE metrology.
7. <a id="yu2007intensity"></a> **[yu2007intensity]** P. Yu and D. Z. Pan, *"A Novel Intensity based Optical Proximity Correction Algorithm with Speedup in Lithography Simulation,"* *Proceedings of the 2007 IEEE/ACM International Conference on Computer-Aided Design (ICCAD)*, pp. 854–859, 2007. DOI: [10.1109/ICCAD.2007.4397371](https://doi.org/10.1109/ICCAD.2007.4397371). [Author PDF](https://www.cerc.utexas.edu/utda/publications/iccad_07_intensity_based_opc.pdf).
   - *Used in*: `mbopc_intensity` (`crates/nanoopc-core/src/solvers/mbopc.rs`).

## ILT Solvers & Benchmarks

8. <a id="poonawala2007ilt"></a> **[poonawala2007ilt]** A. Poonawala and P. Milanfar, *"Mask Design for Optical Microlithography—An Inverse Imaging Problem,"* *IEEE Transactions on Image Processing*, vol. 16, no. 3, pp. 774–788, 2007. DOI: [10.1109/TIP.2006.891332](https://doi.org/10.1109/TIP.2006.891332).
   - *Used in*: `ilt_pixel` (`crates/nanoopc-core/src/solvers/ilt.rs`).
9. <a id="shen2009levelset"></a> **[shen2009levelset]** Y. Shen, N. Wong, and E. Y. Lam, *"Level-set-based inverse lithography for photomask synthesis,"* *Optics Express*, vol. 17, no. 26, pp. 23690–23701, 2009. DOI: [10.1364/OE.17.023690](https://doi.org/10.1364/OE.17.023690).
   - *Used in*: `ilt_levelset` (`crates/nanoopc-core/src/solvers/ilt.rs`).
10. <a id="shen2011robust_levelset"></a> **[shen2011robust_levelset]** Y. Shen, N. Jia, N. Wong, and E. Y. Lam, *"Robust level-set-based inverse lithography,"* *Optics Express*, vol. 19, no. 6, pp. 5511–5521, 2011. DOI: [10.1364/OE.19.005511](https://doi.org/10.1364/OE.19.005511).
    - *Used in*: `ilt_levelset` (multi-corner process-variation robustness).
11. <a id="banerjee2013iccad"></a> **[banerjee2013iccad]** S. Banerjee, Z. Li, and S. R. Nassif, *"ICCAD-2013 CAD contest in mask optimization and benchmark suite,"* *Proceedings of the 2013 IEEE/ACM International Conference on Computer-Aided Design (ICCAD)*, pp. 271–274, 2013. DOI: [10.1109/ICCAD.2013.6691131](https://doi.org/10.1109/ICCAD.2013.6691131).
    - *Used in*: `metrology.rs` ($L_2$, PVBand, and EPE violation evaluation definitions).
12. <a id="gao2014mosaic"></a> **[gao2014mosaic]** J.-R. Gao, X. Xu, B. Yu, and D. Z. Pan, *"MOSAIC: Mask Optimizing Solution With Process Window Aware Inverse Correction,"* *Proceedings of the 51st Annual Design Automation Conference (DAC)*, pp. 1–6, 2014. DOI: [10.1145/2593069.2593163](https://doi.org/10.1145/2593069.2593163).
    - *Used in*: `ilt_mosaic` (`crates/nanoopc-core/src/solvers/ilt.rs`).
13. <a id="zheng2023openilt"></a> **[zheng2023openilt]** S. Zheng, B. Yu, and M. D. F. Wong, *"OpenILT: An Open Source Inverse Lithography Technique Framework (Invited Paper),"* *Proceedings of the 2023 IEEE 15th International Conference on ASIC (ASICON)*, pp. 1–4, 2023. DOI: [10.1109/ASICON58565.2023.10396314](https://doi.org/10.1109/ASICON58565.2023.10396314).
    - *Used in*: Modular evaluation architecture reference.
14. <a id="chen2024diffopc"></a> **[chen2024diffopc]** G. Chen, H. Yang, H. M. Ren, B. Yu, and D. Z. Pan, *"Differentiable Edge-based OPC,"* *Proceedings of the 43rd IEEE/ACM International Conference on Computer-Aided Design (ICCAD)*, pp. 1–9, 2024. DOI: [10.1145/3676536.3676764](https://doi.org/10.1145/3676536.3676764).
    - Algorithm 1 provides the basis for midpoint-anchored fragmentation (`diff_opc` in `geometry.rs`); Algorithm 4 and Eqs. 6–17 provide the mask-to-edge gradient projection and differentiable EPE loss in `callbacks.py` (`EdgeIteration.segment_gradient`) and `papers/reproduce_diffopc.py`. [arXiv](https://arxiv.org/abs/2408.08969) · [Author PDF](https://www.cse.cuhk.edu.hk/~byu/papers/C240-ICCAD2024-DiffOPC.pdf#page=3)
15. <a id="yang2025curvyilt"></a> **[yang2025curvyilt]** H. Yang and H. Ren, *"GPU-Accelerated Inverse Lithography Towards High Quality Curvy Mask Generation,"* *Proceedings of the 2025 International Symposium on Physical Design (ISPD)*, pp. 42–50, 2025. DOI: [10.1145/3698364.3705343](https://doi.org/10.1145/3698364.3705343). [arXiv:2411.07311](https://arxiv.org/abs/2411.07311).
    - *Used in*: `python/nanoopc/ops.py` (Algorithms 1 & 2: Curvilinear Design Retargeting, differentiable morphological operators, Eq. 14 high-frequency spectral regularization, Defs. 3 & 4 MSA/MSD metrics) and `papers/reproduce_curvyilt.py`.
16. <a id="wang2022a2ilt"></a> **[wang2022a2ilt]** Q. Wang, B. Jiang, M. D. F. Wong, and E. F. Y. Young, *"A2-ILT: GPU Accelerated ILT with Spatial Attention Mechanism,"* *Proceedings of the 59th ACM/IEEE Design Automation Conference (DAC)*, pp. 967–972, 2022. DOI: [10.1145/3489517.3530579](https://doi.org/10.1145/3489517.3530579). [Official repo](https://github.com/cuhk-eda/A2-ILT).
    - *Used in*: `python/nanoopc/ops.py` (`spatial_attention_map`), `OpticalModel.litho_loss_and_grad` ($L_4$ process-window loss with spatial weighting), and `papers/reproduce_a2ilt.py`.
17. <a id="sun2023multilevel"></a> **[sun2023multilevel]** S. Sun, F. Yang, B. Yu, L. Shang, and X. Zeng, *"Efficient ILT via Multi-level Lithography Simulation,"* *Proceedings of the 60th ACM/IEEE Design Automation Conference (DAC)*, pp. 1–6, 2023. DOI: [10.1109/DAC56929.2023.10247704](https://doi.org/10.1109/DAC56929.2023.10247704). [Author PDF](https://www.cse.cuhk.edu.hk/~byu/papers/C163-DAC2023-Multi-ILT.pdf).
    - *Used in*: `OpticalModel.resample_field`, `run_ilt(..., initial_mask=...)`, `python/nanoopc/ops.py` (`box_filter` / `box_filter_vjp`), and `papers/reproduce_multilevel_ilt.py`.
18. <a id="yang2018ganopc"></a> **[yang2018ganopc]** H. Yang, S. Li, Y. Ma, B. Yu, and E. F. Y. Young, *"GAN-OPC: Mask Optimization with Lithography-guided Generative Adversarial Nets,"* *Proceedings of the 55th ACM/ESDA/IEEE Design Automation Conference (DAC)*, pp. 1–6, 2018. DOI: [10.1109/DAC.2018.8465816](https://doi.org/10.1109/DAC.2018.8465816). [Author PDF](https://www.cse.cuhk.edu.hk/~byu/papers/C73-DAC2018-GAN-OPC.pdf).
    - *Used in*: Warm-start ILT refinement workflow in `papers/reproduce_neural_ilt_coopt.py` and batched PyTorch bridge `make_torch_litho_layer`.
19. <a id="yang2020ganopc"></a> **[yang2020ganopc]** H. Yang, S. Li, Z. Deng, Y. Ma, B. Yu, and E. F. Y. Young, *"GAN-OPC: Mask Optimization With Lithography-Guided Generative Adversarial Nets,"* *IEEE Transactions on Computer-Aided Design of Integrated Circuits and Systems*, vol. 39, no. 10, pp. 2822–2834, Oct. 2020. DOI: [10.1109/TCAD.2019.2939329](https://doi.org/10.1109/TCAD.2019.2939329). [Author PDF](https://www.cse.cuhk.edu.hk/~byu/papers/J47-TCAD2020-GAN-OPC.pdf).
    - *Used in*: `papers/reproduce_neural_ilt_coopt.py` and `make_torch_litho_layer`.
20. <a id="jiang2020neuralilt"></a> **[jiang2020neuralilt]** B. Jiang, L. Liu, Y. Ma, H. Zhang, B. Yu, and E. F. Y. Young, *"Neural-ILT: Migrating ILT to Neural Networks for Mask Printability and Complexity Co-optimization,"* *Proceedings of the 39th IEEE/ACM International Conference on Computer-Aided Design (ICCAD)*, pp. 1–9, 2020. DOI: [10.1145/3400302.3415704](https://doi.org/10.1145/3400302.3415704). [Author PDF](https://www.cse.cuhk.edu.hk/~byu/papers/C103-ICCAD2020-Neural-ILT.pdf).
    - *Used in*: `OpticalModel.litho_loss_and_grad` ($L_4$ printability + PVB complexity co-optimization) and `papers/reproduce_neural_ilt_coopt.py`.
21. <a id="jiang2022neuralilt2"></a> **[jiang2022neuralilt2]** B. Jiang, L. Liu, Y. Ma, B. Yu, and E. F. Y. Young, *"Neural-ILT 2.0: Migrating ILT to Domain-Specific and Multitask-Enabled Neural Network,"* *IEEE Transactions on Computer-Aided Design of Integrated Circuits and Systems*, vol. 41, no. 8, pp. 2671–2684, Aug. 2022. DOI: [10.1109/TCAD.2021.3109556](https://doi.org/10.1109/TCAD.2021.3109556). [Author PDF](https://www.cse.cuhk.edu.hk/~byu/papers/J67-TCAD2022-Neural-ILT.pdf).
    - *Used in*: Eq. 10 printability/complexity co-optimization in `papers/reproduce_neural_ilt_coopt.py`.
22. <a id="yu2021gpulevelset"></a> **[yu2021gpulevelset]** Z. Yu, G. Chen, Y. Ma, and B. Yu, *"A GPU-enabled Level Set Method for Mask Optimization,"* *Proceedings of the 2021 Design, Automation & Test in Europe Conference & Exhibition (DATE)*, pp. 1835–1838, 2021. DOI: [10.23919/DATE51398.2021.9474212](https://doi.org/10.23919/DATE51398.2021.9474212). [Author PDF](https://www.cse.cuhk.edu.hk/~byu/papers/C115-DATE2021-LevelSet.pdf).
    - *Used in*: `python/nanoopc/ops.py` (`gradient_magnitude`, `SACGOptimizer`) and `papers/reproduce_gpu_levelset.py`.
23. <a id="yu2023gpulevelset"></a> **[yu2023gpulevelset]** Z. Yu, G. Chen, Y. Ma, and B. Yu, *"A GPU-Enabled Level-Set Method for Mask Optimization,"* *IEEE Transactions on Computer-Aided Design of Integrated Circuits and Systems*, vol. 42, no. 2, pp. 594–605, Feb. 2023. DOI: [10.1109/TCAD.2022.3175939](https://doi.org/10.1109/TCAD.2022.3175939). [Author PDF](https://www.cse.cuhk.edu.hk/~byu/papers/J80-TCAD2023-LevelSet.pdf).
    - *Used in*: Eqs. 5–20 & Algorithm 1 (`SACGOptimizer`, `gradient_magnitude`, `block_max_filter`) and `papers/reproduce_gpu_levelset.py`.
24. <a id="yu2023ctmsraf"></a> **[yu2023ctmsraf]** Z. Yu, P. Liao, Y. Ma, B. Yu, and M. D. F. Wong, *"CTM-SRAF: Continuous Transmission Mask-Based Constraint-Aware Subresolution Assist Feature Generation,"* *IEEE Transactions on Computer-Aided Design of Integrated Circuits and Systems*, vol. 42, no. 10, pp. 3402–3411, Oct. 2023. DOI: [10.1109/TCAD.2023.3239559](https://doi.org/10.1109/TCAD.2023.3239559). [Author PDF](https://www.cse.cuhk.edu.hk/~byu/papers/J91-TCAD2023-SRAF.pdf).
    - *Used in*: `python/nanoopc/ops.py` (`sraf_safe_region`, `select_sraf_seeds`, `evolve_sraf_boxes`, `filter_printable_srafs`), `OpticalModel.boxes_to_polygons`, and `papers/reproduce_ctm_sraf.py`.
25. <a id="zheng2026ilt2ndopt"></a> **[zheng2026ilt2ndopt]** S. Zheng, Z. Yu, B. Yu, and M. Wong, *"Scalable Second-Order Optimizer for Full-Chip Inverse Lithography Techniques,"* *Proceedings of the 2026 Design, Automation & Test in Europe Conference (DATE)*, pp. 1–7, Apr. 2026. DOI: [10.23919/DATE69613.2026.11539366](https://doi.org/10.23919/DATE69613.2026.11539366). [Author PDF](https://www.cse.cuhk.edu.hk/~byu/papers/C328-DATE2026-ILT2ndOpt.pdf).
    - *Used in*: `python/nanoopc/ops.py` (`HutchinsonSecondOrderOptimizer`, Eqs. 10–16) and `papers/reproduce_second_order_ilt.py`.
26. <a id="trouiller2006opc"></a> **[trouiller2006opc]** Y. Trouiller, *"From 120 to 32 nm CMOS technology: development of OPC and RET to rescue optical lithography,"* *Comptes Rendus Physique*, vol. 7, pp. 887–895, 2006. Section 2.2 and Fig. 4 distinguish fragmentation and simulation site placement. [Publisher PDF](https://comptes-rendus.academie-sciences.fr/physique/item/10.1016/j.crhy.2006.10.001.pdf#page=4)
27. <a id="bahnas2006adaptive_sites"></a> **[bahnas2006adaptive_sites]** M. Bahnas, M. Al-Imam, A. Seoud, P. LaCour, and H. F. Ragai, *"Implementation of adaptive site optimization in model-based OPC for minimizing ripples,"* *Proceedings of SPIE*, vol. 6156, 615615, 2006. The paper studies locating local aerial-image excursions to choose simulation sites. `baseline_max_epe` adapts this idea using one nominal simulation and five EPE candidates per fragment. [Paper](https://doi.org/10.1117/12.660180) · [Authors' summary](https://www.eetimes.com/implementation-of-adaptive-site-optimization-in-model-based-opc-for-minimizing-ripples-item-1/)

The patent by J. Word, N. B. Cobb, and P. J. LaCour describes using simulated EPE to adjust fragmentation and site placement. Su et al. use EPE sensitivity for fragmentation in process-variation-aware mask optimization. IBM researchers studied genetic algorithms for tuning fragmentation recipe parameters. [US8566753B2](https://patents.google.com/patent/US8566753B2/en) · [Su et al., ICCAD 2014](https://doi.org/10.1109/ICCAD.2014.7001357) · [IBM Research, SPIE 2008](https://research.ibm.com/publications/optimizing-models-based-opc-fragmentation-using-genetic-algorithms)

## 分块、数值算法与设计 / Tiling, numerical algorithms and design

28. <a id="liao2022distributedopc"></a> **[liao2022distributedopc]** W.-P. Liao *et al*., “I-line photolithographic metalenses enabled by distributed optical proximity correction with a deep-learning model,” *Optics Express*, vol. 30, no. 12, pp. 21184–21194, 2022. §3.2 covers overlap, parallel correction and assembly. [Publisher and full text](https://doi.org/10.1364/OE.456469).
29. <a id="kingma2014adam"></a> **[kingma2014adam]** D. P. Kingma and J. Ba, “Adam: A Method for Stochastic Optimization,” arXiv:1412.6980, 2014. [Author preprint](https://arxiv.org/abs/1412.6980) · [DOI](https://doi.org/10.48550/arXiv.1412.6980).
30. <a id="mack2007lithography"></a> **[mack2007lithography]** C. A. Mack, *Fundamental Principles of Optical Lithography: The Science of Microfabrication*. John Wiley & Sons, 2007. [Publisher](https://doi.org/10.1002/9780470723876).
31. <a id="ramer1972"></a> **[ramer1972]** U. Ramer, “An iterative procedure for the polygonal approximation of plane curves,” *Computer Graphics and Image Processing*, vol. 1, no. 3, pp. 244–256, 1972. [Publisher](https://doi.org/10.1016/S0146-664X%2872%2980017-0).
32. <a id="douglas1973peucker"></a> **[douglas1973peucker]** D. H. Douglas and T. K. Peucker, “Algorithms for the reduction of the number of points required to represent a digitized line or its caricature,” *The Canadian Cartographer*, vol. 10, no. 2, pp. 112–122, 1973. [Publisher](https://doi.org/10.3138/FM57-6770-U75U-7727).
33. <a id="ousterhout2021philosophy"></a> **[ousterhout2021philosophy]** J. Ousterhout, *A Philosophy of Software Design*, 2nd ed. Yaknyam Press, 2021. [Author’s book page](https://web.stanford.edu/~ouster/cgi-bin/book.php).
34. <a id="felzenszwalb2012edt"></a> **[felzenszwalb2012edt]** P. F. Felzenszwalb and D. P. Huttenlocher, *"Distance Transforms of Sampled Functions,"* *Theory of Computing*, vol. 8, no. 19, pp. 415–428, 2012. DOI: [10.4086/toc.2012.v008a019](https://doi.org/10.4086/toc.2012.v008a019).
    - *Used in*: `python/nanoopc/ops.py` (exact separable 2D Euclidean distance transform for `signed_distance_field` and `mask_complexity` MSD fallback).

## 软件、标准与样例 / Software, standards and data

Rust 的实际依赖版本见 [Cargo.lock](../Cargo.lock)，Python API 依赖见 [pyproject.toml](../pyproject.toml)。以下条目同时给出使用关系与上游链接。

| 引用 | 使用关系及上游 |
| --- | --- |
| <a id="layouttk"></a> **layouttk** | 直接依赖，版图 I/O、层级、DBU 几何及导出。[项目源代码](https://github.com/nanoOPC/layouttk) · [v0.5.0 API](https://docs.rs/layouttk/0.5.0/layouttk/) |
| <a id="clipper2"></a> **Clipper2 Rust** | 由 layouttk 引入的多边形布尔与偏置内核。[Rust 移植](https://github.com/larsbrubaker/clipper2-rust) · [Angus Johnson 的 Clipper2 原版](https://github.com/AngusJohnson/Clipper2) |
| <a id="rustfft"></a> **RustFFT** | 直接依赖，一维 FFT。[上游 API](https://docs.rs/rustfft/6.4.1/rustfft/) |
| <a id="rayon"></a> **Rayon** | 直接依赖，分块、光学和部分栅格运算的共享并行执行。[线程池 API](https://docs.rs/rayon/1.12.0/rayon/struct.ThreadPool.html#method.install) |
| <a id="nalgebra"></a> **nalgebra** | 直接依赖，SOCS 编译涉及的特征分解。[上游](https://github.com/dimforge/nalgebra) |
| <a id="vtkmarchingsquares"></a> **Kitware, vtkMarchingSquares** | 二维规则网格上等值线的算法对照。[VTK API](https://vtk.org/doc/release/6.3/html/classvtkMarchingSquares.html) |
| <a id="openilt"></a> **OpenILT** | ILT 算法与评价拆分的对照实现。项目运行独立的 Rust 求解器。[上游源代码](https://github.com/OpenOPC/OpenILT) · [论文](#zheng2023openilt) |
| <a id="egui"></a> **egui / eframe** | GUI 直接依赖，绘制与应用运行框架。[上游](https://github.com/emilk/egui) |
| <a id="rfd"></a> **Rusty File Dialog** | GUI 直接依赖，原生文件对话框。[上游](https://github.com/PolyMeilex/rfd) |
| <a id="inferno"></a> **Matplotlib Inferno** | 空间像显示色阶的视觉参考，使用项目自己的近似色标。[Matplotlib 色标参考](https://matplotlib.org/stable/gallery/color/colormap_reference.html) |
| <a id="canvas"></a> **WHATWG, The HTML Living Standard** | Web 版图使用标准 Canvas 2D 接口。[Canvas 标准](https://html.spec.whatwg.org/multipage/canvas.html#the-canvas-element) |
| <a id="python-http"></a> **Python, `http.server`** | 使用 Python 标准库提供本地检查服务。[Python 官方文档](https://docs.python.org/3/library/http.server.html) |
| <a id="pyo3"></a> **PyO3 / rust-numpy** | 直接依赖，Rust 与 Python/NumPy 的调用及数组桥接。[PyO3](https://pyo3.rs/) · [rust-numpy](https://github.com/PyO3/rust-numpy) |
| <a id="numpy"></a> **NumPy** | Python 直接依赖，布局及仿真数组的公共类型。[NumPy 文档](https://numpy.org/doc/) |
| <a id="pytorch"></a> **PyTorch** | 可选依赖，使用 `torch.autograd.Function` 连接 Rust 的正向与伴随算子。[PyTorch 自动微分接口](https://docs.pytorch.org/docs/stable/notes/extending.html#extending-torch-autograd) |
| <a id="maturin"></a> **Maturin** | Python 扩展的构建工具。[用户指南](https://www.maturin.rs/) |
| <a id="click"></a> **Pallets Click** | Python 直接依赖，CLI 命令和选项解析。[上游](https://github.com/pallets/click) |
| <a id="cli-anything"></a> **HKUDS, CLI-Anything** | CLI 自发现和 agent 工作流的设计参考。[上游](https://github.com/HKUDS/CLI-Anything) |
| <a id="mcp"></a> **Model Context Protocol, 2024-11-05** | Python stdio 服务支持的协议版本。[官方规范](https://modelcontextprotocol.io/specification/2024-11-05) |
| <a id="sky130"></a> **SkyWater / Google, SKY130 HD standard cells** | Apache-2.0 样例版图来源，修订固定在 `ac7fb61f`。[上游固定修订](https://github.com/google/skywater-pdk-libs-sky130_fd_sc_hd/tree/ac7fb61f06e6470b94e8afdf7c25268f62fbd7b1) · [INV 清单](../examples/layouts/sky130/inv_1.SOURCE.json) · [FAH 清单](../examples/layouts/sky130/fah_1.SOURCE.json) |
