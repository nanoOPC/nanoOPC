#!/usr/bin/env python3
"""Reproduce A2-ILT: GPU Accelerated ILT with Spatial Attention Mechanism (Wang et al., DAC 2022).

Reference
---------
[wang2022a2ilt] Q. Wang, B. Jiang, M. D. F. Wong, and E. F. Y. Young,
"A2-ILT: GPU Accelerated ILT with Spatial Attention Mechanism,"
Proc. 59th ACM/IEEE Design Automation Conference (DAC), pp. 967-972, Jul. 2022.
DOI: 10.1145/3489517.3530579 · Code: https://github.com/cuhk-eda/A2-ILT

Citation keys also used: [poonawala2007ilt] (sigmoid mask relaxation), [kingma2014adam] (Adam).

Equation & Algorithm Traceability
---------------------------------
- [wang2022a2ilt] §III-B     -> multi-band morphological spatial attention map (`ops.spatial_attention_map`)
- [wang2022a2ilt] §III-A     -> L4 (gamma=4) nominal + process-window loss (`alpha=0.8, beta=0.2`)
- [wang2022a2ilt] §III-B     -> attention-modulated latent gradient update (`grad_latent * attn`)
- [poonawala2007ilt] §III    -> quadratic binarization penalty `M * (1 - M)`
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import nanoopc as nopc
import numpy as np

A2ILT_CITATION = nopc.PaperCitation(
    key="wang2022a2ilt",
    authors="Q. Wang, B. Jiang, M. D. F. Wong, and E. F. Y. Young",
    title="A2-ILT: GPU Accelerated ILT with Spatial Attention Mechanism",
    venue="Proc. 59th ACM/IEEE Design Automation Conference (DAC)",
    year=2022,
    pages="967-972",
    doi="10.1145/3489517.3530579",
    url="https://github.com/cuhk-eda/A2-ILT",
    bibtex=(
        "@inproceedings{wang2022a2ilt,\n"
        "  author = {Wang, Qijing and Jiang, Bentian and Wong, Martin D. F. and Young, Evangeline F. Y.},\n"
        "  title = {A2-ILT: GPU Accelerated ILT with Spatial Attention Mechanism},\n"
        "  booktitle = {Proc. 59th ACM/IEEE DAC},\n"
        "  pages = {967--972},\n"
        "  year = {2022},\n"
        "  doi = {10.1145/3489517.3530579}\n"
        "}"
    ),
    role="Spatial-attention L4 process-window ILT reproduction",
)


def run_a2ilt(
    source: str | Path | nopc.LayoutClip,
    *,
    optical: str | dict[str, Any] = "arf_193_immersion",
    iterations: int = 35,
    pixel_nm: float = 6.0,
    alpha: float = 0.8,
    beta: float = 0.2,
    bin_weight: float = 0.025,
    mask_steepness: float = 4.0,
    resist_steepness: float = 40.0,
    lr: float = 0.25,
) -> nopc.RunResult:
    """Run A2-ILT spatial-attention weighted L4 process-window ILT."""
    opt = nopc.ops.AdamOptimizer(lr=lr)
    latent: np.ndarray | None = None
    attn: np.ndarray | None = None

    def a2ilt_step(state: nopc.PixelIteration) -> np.ndarray:
        nonlocal latent, attn
        if latent is None or attn is None:
            # [wang2022a2ilt] §III-B: multi-band morphological spatial attention map W(x, y)
            # highlighting target edges, corners, and near-edge SRAF bands.
            attn = nopc.ops.spatial_attention_map(
                state.target,
                erode_radius_px=1,
                dilate_radii_px=(2, 4, 7),
                base_weight=0.15,
                normalize=True,
            )
            # [poonawala2007ilt] §II: initialize latent parameter from binary target via inverse sigmoid.
            latent = nopc.ops.inverse_sigmoid_mask(state.target, steepness=mask_steepness, eps=0.15)

        # [poonawala2007ilt] §II: continuous sigmoid mask relaxation M = sigmoid(theta_M * P).
        mask_c, dm_dl = nopc.ops.sigmoid_mask(latent, steepness=mask_steepness)
        # [wang2022a2ilt] §III-A: L4 (gamma=4) nominal + process-window fidelity loss (alpha=0.8, beta=0.2).
        lg = state.model.litho_loss_and_grad(
            mask_c,
            state.target,
            resist_steepness=resist_steepness,
            nominal_weight=alpha,
            corner_weight=beta,
            pvb_weight=beta,
            power=4.0,
        )
        # [poonawala2007ilt] §III: quadratic binarization penalty sum M * (1 - M).
        _, grad_bin = nopc.ops.binarization_loss_and_grad(mask_c)
        grad_latent = (lg.grad_mask + bin_weight * grad_bin) * dm_dl
        # [wang2022a2ilt] §III-B & [kingma2014adam]: spatial attention modulates latent gradient before Adam step.
        latent = np.clip(latent - opt.step(grad_latent * attn), -4.0, 4.0)
        next_mask, _ = nopc.ops.sigmoid_mask(latent, steepness=mask_steepness)
        return next_mask

    return nopc.run_ilt(
        source,
        a2ilt_step,
        iterations=iterations,
        optical=optical,
        solver_config={"pixel_nm": pixel_nm, "resist_steepness": resist_steepness},
        objective=lambda m: m["l2_error_pixels"] + 0.35 * m["pvband_pixels"],
        name="A2-ILT (Wang et al., DAC 2022)",
        citations=[A2ILT_CITATION],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--layout",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "examples" / "layouts" / "canonical" / "l_corner.oas",
    )
    parser.add_argument("--preset", default="arf_193_immersion")
    parser.add_argument("--pixel-nm", type=float, default=6.0)
    parser.add_argument("--iterations", type=int, default=35)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    res = run_a2ilt(
        args.layout,
        optical=args.preset,
        iterations=args.iterations,
        pixel_nm=args.pixel_nm,
    )
    mb, ma = res.metrics_before, res.metrics_after
    cplx = res.mask_complexity()
    print(f"Solver:   {res.solver_metadata.display_name}")
    print(f"L2:       {mb['l2_error_pixels']:.0f} -> {ma['l2_error_pixels']:.0f} px")
    print(f"PVBand:   {mb['pvband_nm2']:.0f} -> {ma['pvband_nm2']:.0f} nm^2")
    print(f"Mean EPE: {mb['mean_abs_epe_nm']:.2f} -> {ma['mean_abs_epe_nm']:.2f} nm")
    print(f"Mask:     Islands={cplx['island_count']} | #Shots={cplx['shot_count']} | MSA={cplx['min_shape_area_nm2']:.0f} nm^2")
    print(f"Runtime:  {res.total_runtime_ms:.1f} ms")
    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        res.save_opc_review_layout(args.output_dir / "a2ilt_review.oas")
        res.save_report_markdown(args.output_dir / "a2ilt_report.md")


if __name__ == "__main__":
    main()
