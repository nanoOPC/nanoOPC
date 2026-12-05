# 全版图分块并行与边界缝合 / Tiled OPC and Boundary Healing

`nanoopc solve tiled` 对一个选定顶层单元的目标层运行分块 OPC/ILT。它接受 OASIS 和 GDSII，并写出拼合后的校正版图与接缝报告。

```bash
nanoopc solve tiled chip.oas chip_corrected.oas \
  --top-cell CHIP --layer 1/0 --solver mbopc_epe \
  --tile-nm 2000 --overlap-nm 200 --heal-nm 48 --jobs 4 --json
```

相同流程可从 Python 调用。函数返回报告字典，并写出校正版图。CLI 另外保存 `.tiling.json` 文件。

```python
from nanoopc import run_tiled_solver

report = run_tiled_solver(
    "chip.oas",
    "chip_corrected.oas",
    top_cell="CHIP",
    layer="1/0",
    solver="mbopc_epe",
    solver_config={"pixel_nm": 6, "max_iters": 20},
    tiling={"tile_size_nm": 2000, "overlap_nm": 200, "heal_nm": 48, "jobs": 4},
)
```

## 分块和缝合

1. 读取所选顶层单元及其依赖单元。按数据库单位（DBU）划分互斥矩形核心，以选定目标层的外接矩形及外侧余量覆盖整个求解范围。
2. 每块按核心外扩 `overlap_nm`，读取真实的目标层邻域图形作为 halo。各块共享同一全局像素坐标系并在限定大小的 FFT 网格内求解。保留核心内的结果，再在源文件 DBU 网格上拼合。
3. 将横缝、竖缝及交叉点分成互斥回写区。每个跨缝窗口含两侧上下文。保留能降低接缝带误差且保护带误差没有增加的候选。应用候选后重新测量所有接缝。如果任何区域误差变大，回退本次修复批次。
4. 将修正后的选定层材料图形写到顶层单元，保留其他层、文字与引用层级。结果可在原生 GUI 或 `nanoopc web chip_corrected.oas` 中检查。

带重叠区的并行 OPC 窗口参考 Liao 等人 §3.2。上面的版图所有权、回写与接缝验收是 nanoOPC 的实现。[参考条目 liao2022distributedopc](REFERENCES.md#liao2022distributedopc) · [原始论文](https://doi.org/10.1364/OE.456469)。

## 参数与接缝报告

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `--tile-nm` | 2000 nm | 核心的最大边长，按源文件 DBU 向下对齐。 |
| `--overlap-nm` | 200 nm | 每侧读取真实邻域几何的宽度，按 DBU 向上对齐。求解器的 FFT 空白边距由其 `halo_nm` 参数设置。 |
| `--heal-nm` | 48 nm | 接缝带最大半宽，按 DBU 向上对齐。内部边界处会裁限宽度以让各回写区互斥。传入 `0` 可只拼合核心。 |
| `--jobs` | 最多 4 | 分块与块内光学计算共享的 CPU 线程预算。 |
| `--pixel-nm` | 6 nm | 标称仿真与接缝复核的像素边长。区域误差像素数乘以此值的平方即离散面积误差。 |

报告保留光学、求解器和分块参数。`tiling.seams` 列出各区域的坐标（nm）、修复前后的 `band_error_pixels` 和 `guard_error_pixels`，以及是否最终采用修复。`repairs_reverted` 表示应用多块补丁后复核触发批次回退。误差像素计数是标称曝光条件下的二值印刷图与目标图的异或。保护带的外扩宽度取 `heal_nm` 和 `overlap_nm` 的较小值。采用可变阈值光刻胶时，此验收使用其基础阈值。相邻报告中的保护带可能相交，应按区域分别读数。

分块降低的是连续仿真网格的峰值内存。目标图形展开、几何索引和输出拼合保留在内存中。当前只将所选材料层送入光学模型，独立图层上的 SRAF/SRIF 随层级保存在输出中。接缝的标称面积误差适合比较局部修复质量，整片工艺窗口、MRC 和掩膜制造验证需要各自的评估。

## 可复现的 10% CD 验收样例

样例使用直径 **120 nm** 的圆形接触孔，含一个孤立孔和节距 **228 nm** 的 3 × 2 密集阵列。求解采用 ArF 193 nm 干式预设、4 nm 像素、470 nm 核心上限、每侧 200 nm halo 和 32 nm 接缝半宽。

```bash
.venv/bin/python examples/scripts/tiled_epe_demo.py --output-dir out/epe_demo
nanoopc web out/epe_demo/contact_review.oas
```

验收从导出的 `contact_stitched.oas` 回读掩膜，同一套 **336 个固定测点**在 **2 nm** 独立网格上量测校正前后轮廓。其中 102 个测点位于接缝带内。验收要求初始标称平均绝对 EPE 至少为 CD 的 20%，校正前后每个标称测点都能找到轮廓交点，且预设的三个工艺角上最大绝对 EPE 均不超过 **12 nm（10% CD）**。

| 标称条件量测 | 校正前 | 拼合后 |
| --- | ---: | ---: |
| 平均绝对 EPE | 32.92 nm | 0.74 nm |
| P95 绝对 EPE | 35.74 nm | 2.08 nm |
| 最大绝对 EPE | 36.06 nm | 3.08 nm |
| 超过 12 nm 的测点 | 336/336 | 0/336 |

此次处理 8 个块并保留 2 处接缝修复。两处接缝带内的标称印刷误差像素数均从 20 降到 10。接缝带内最大标称绝对 EPE 为 **1.99 nm**，三个工艺角中最大的绝对 EPE 为 **9.30 nm**。这些数值来自该合成版图和预设的模拟结果。

`contact_epe.json` 保存逐点量测、各工艺角结果、实际求解参数与接缝记录。用 `contact_review.oas` 叠加目标层 `900/2`、校正前轮廓 `900/0` 与拼合后轮廓 `900/1`。同一文件包含拼合掩膜 `1/0`、验收分段点 `900/3` 和验收测点 `900/4`。

## English summary

`nanoopc solve tiled INPUT OUTPUT` corrects one material layer in one top-cell hierarchy. The process uses disjoint cores, real neighboring geometry in each halo, and a shared pixel lattice. Seam windows are solved across tile edges and intersections. Before/after errors in the seam band and its guard are compared with the same nominal optical model. The assembled mask is checked again and the batch of repairs is rolled back if any measured seam or guard gets worse. Corrected material is flattened into the selected output cell. The remaining layers keep their hierarchy.

The CLI writes `OUTPUT.tiling.json` with the suffix replacing `.oas` or `.gds`. Reported error pixels are the XOR of the binary nominal print and the sampled target. The selected target geometry and stitched polygons are held in memory. [Tiling source and project attribution](REFERENCES.md#liao2022distributedopc).

The contact demo uses 120 nm targets and a fixed set of 336 sites on a separate 2 nm grid. It reopens the stitched OASIS before verifying EPE. Nominal mean absolute EPE falls from 32.92 to 0.74 nm and nominal maximum absolute EPE from 36.06 to 3.08 nm. The largest sampled EPE across the three preset corners is 9.30 nm, inside the 12 nm limit. The script writes the target, stitched mask, review overlays and per-site JSON. [Demo script](../examples/scripts/tiled_epe_demo.py).
