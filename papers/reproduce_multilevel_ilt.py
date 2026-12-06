#!/usr/bin/env python3
"""Reproduce Multi-Level ILT (Sun et al., DAC 2023 / OpenILT MultiLevel, Zheng et al., ASICON 2023).

References
----------
[sun2023multilevel] S. Sun, F. Yang, B. Yu, L. Shang, and X. Zeng,
"Efficient ILT via Multi-level Lithography Simulation,"
Proc. 60th ACM/IEEE Design Automation Conference (DAC), pp. 1-6, Jul. 2023.
DOI: 10.1109/DAC56929.2023.10247704 · PDF: https://www.cse.cuhk.edu.hk/~byu/papers/C163-DAC2023-Multi-ILT.pdf

[zheng2023openilt] S. Zheng, B. Yu, and M. D. F. Wong,
"OpenILT: An Open Source Inverse Lithography Technique Framework (Invited Paper),"
Proc. 2023 IEEE 15th International Conference on ASIC (ASICON), pp. 1-4, Oct. 2023.
DOI: 10.1109/ASICON58565.2023.10396314 · Code: https://github.com/OpenOPC/OpenILT

Equation & Algorithm Traceability
---------------------------------
- [sun2023multilevel] §III     -> coarse-to-fine multi-resolution optimization & nm-aligned resampling (`initial_mask=coarse`)
- [zheng2023openilt] §III      -> box-filtered shifted-sigmoid mask `M = sigmoid(s * (avg_pool(P) - 0.5))` (`ops.box_filter`)
- [zheng2023openilt] §III      -> discrete 3x3 curvature regularization (`ops.curvature_loss_and_grad`)
- [kingma2014adam]             -> per-stage Adam optimizer (`ops.AdamOptimizer`)
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import nanoopc as nopc
import numpy as np

MULTILEVEL_CITATIONS = [
    nopc.PaperCitation(
        key="sun2023multilevel",
        authors="S. Sun, F. Yang, B. Yu, L. Shang, and X. Zeng",
        title="Efficient ILT via Multi-level Lithography Simulation",
        venue="Proc. 60th ACM/IEEE Design Automation Conference (DAC)",
        year=2023,
        pages="1-6",
        doi="10.1109/DAC56929.2023.10247704",
        url="https://www.cse.cuhk.edu.hk/~byu/papers/C163-DAC2023-Multi-ILT.pdf",
        bibtex=(
            "@inproceedings{sun2023multilevel,\n"
            "  author = {Sun, Shuyuan and Yang, Fan and Yu, Bei and Shang, Li and Zeng, Xuan},\n"
            "  title = {Efficient ILT via Multi-level Lithography Simulation},\n"
            "  booktitle = {Proc. 60th ACM/IEEE DAC},\n"
            "  pages = {1--6},\n"
            "  year = {2023},\n"
            "  doi = {10.1109/DAC56929.2023.10247704}\n"
            "}"
        ),
        role="Coarse-to-fine multi-level ILT strategy",
    ),
    nopc.PaperCitation(
        key="zheng2023openilt",
        authors="S. Zheng, B. Yu, and M. D. F. Wong",
        title="OpenILT: An Open Source Inverse Lithography Technique Framework (Invited Paper)",
        venue="Proc. 2023 IEEE 15th International Conference on ASIC (ASICON)",
        year=2023,
        pages="1-4",
        doi="10.1109/ASICON58565.2023.10396314",
        url="https://github.com/OpenOPC/OpenILT",
        bibtex=(
            "@inproceedings{zheng2023openilt,\n"
            "  author = {Zheng, Su and Yu, Bei and Wong, Martin D. F.},\n"
            "  title = {OpenILT: An Open Source Inverse Lithography Technique Framework},\n"
            "  booktitle = {Proc. IEEE ASICON},\n"
            "  pages = {1--4},\n"
            "  year = {2023},\n"
            "  doi = {10.1109/ASICON58565.2023.10396314}\n"
            "}"
        ),
        role="OpenILT multilevel box-filtered shifted-sigmoid formulation",
    ),
]


def _make_stage_updater(
    *,
    kernel_size: int,
    mask_steepness: float,
    resist_steepness: float,
    pvb_weight: float,
    corner_weight: float,
    curv_weight: float,
    lr: float,
) -> Any:
    opt = nopc.ops.AdamOptimizer(lr=lr)
    latent: np.ndarray | None = None

    def step(state: nopc.PixelIteration) -> np.ndarray:
        nonlocal latent
        if latent is None:
            # [zheng2023openilt] pyilt/multilevel.py: initialize latent field via shifted inverse sigmoid (offset=0.5).
            latent = nopc.ops.inverse_sigmoid_mask(
                state.mask, steepness=mask_steepness, offset=0.5, eps=0.10
            )
        # [zheng2023openilt] §III & [sun2023multilevel] §III: box-filter smoothing + shifted sigmoid relaxation.
        pooled = nopc.ops.box_filter(latent, kernel_size=kernel_size, pad_mode="edge")
        mask_c, dm_dpool = nopc.ops.sigmoid_mask(pooled, steepness=mask_steepness, offset=0.5)

        # [sun2023multilevel] §III & [gao2014mosaic]: multi-corner L2 + PVBand lithographic loss & exact SOCS adjoint.
        lg = state.model.litho_loss_and_grad(
            mask_c,
            state.target,
            resist_steepness=resist_steepness,
            nominal_weight=1.0,
            pvb_weight=pvb_weight,
            corner_weight=corner_weight,
        )
        grad_mask = lg.grad_mask
        if curv_weight > 0.0:
            # [zheng2023openilt] §III: discrete 3x3 curvature energy penalty for smooth manufacturable contours.
            _, grad_curv = nopc.ops.curvature_loss_and_grad(mask_c)
            grad_mask = grad_mask + curv_weight * grad_curv

        # [zheng2023openilt] §III & [kingma2014adam]: exact box-filter transpose VJP + Adam step.
        grad_latent = nopc.ops.box_filter_vjp(grad_mask * dm_dpool, kernel_size=kernel_size, pad_mode="edge")
        latent = np.clip(latent - opt.step(grad_latent), -2.5, 3.5)
        next_pooled = nopc.ops.box_filter(latent, kernel_size=kernel_size, pad_mode="edge")
        next_mask, _ = nopc.ops.sigmoid_mask(next_pooled, steepness=mask_steepness, offset=0.5)
        return next_mask

    return step


def run_multilevel_ilt(
    source: str | Path | nopc.LayoutClip,
    *,
    optical: str | dict[str, Any] = "arf_193_immersion",
    coarse_pixel_nm: float = 12.0,
    fine_pixel_nm: float = 6.0,
    coarse_iters: int = 18,
    fine_iters: int = 20,
    pvb_weight: float = 0.8,
    corner_weight: float = 0.25,
    curv_weight: float = 0.05,
) -> nopc.RunResult:
    """Run two-level coarse-to-fine Multi-Level ILT."""
    coarse_step = _make_stage_updater(
        kernel_size=3,
        mask_steepness=6.0,
        resist_steepness=35.0,
        pvb_weight=pvb_weight,
        corner_weight=corner_weight,
        curv_weight=curv_weight,
        lr=0.18,
    )
    # [sun2023multilevel] §III: Stage 1 solves at coarse pixel pitch to capture global mask & SRAF topology.
    coarse = nopc.run_ilt(
        source,
        coarse_step,
        iterations=coarse_iters,
        optical=optical,
        solver_config={"pixel_nm": coarse_pixel_nm},
        objective=lambda m: m["l2_error_pixels"] + 0.5 * m["pvband_pixels"],
        name="Multi-Level ILT (Coarse Stage)",
    )

    fine_step = _make_stage_updater(
        kernel_size=3,
        mask_steepness=8.0,
        resist_steepness=35.0,
        pvb_weight=pvb_weight,
        corner_weight=corner_weight,
        curv_weight=curv_weight,
        lr=0.10,
    )
    # [sun2023multilevel] §III: Stage 2 physically resamples coarse mask onto fine grid via `initial_mask=coarse`.
    fine = nopc.run_ilt(
        source,
        fine_step,
        iterations=fine_iters,
        optical=optical,
        initial_mask=coarse,
        solver_config={"pixel_nm": fine_pixel_nm},
        objective=lambda m: m["l2_error_pixels"] + 0.5 * m["pvband_pixels"],
        name="Multi-Level ILT (Sun et al. DAC 2023 / OpenILT)",
        citations=MULTILEVEL_CITATIONS,
    )
    fine.total_runtime_ms += coarse.total_runtime_ms
    return fine


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--layout",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "examples" / "layouts" / "canonical" / "l_corner.oas",
    )
    parser.add_argument("--preset", default="arf_193_immersion")
    parser.add_argument("--coarse-pixel-nm", type=float, default=12.0)
    parser.add_argument("--fine-pixel-nm", type=float, default=6.0)
    parser.add_argument("--coarse-iters", type=int, default=18)
    parser.add_argument("--fine-iters", type=int, default=20)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    res = run_multilevel_ilt(
        args.layout,
        optical=args.preset,
        coarse_pixel_nm=args.coarse_pixel_nm,
        fine_pixel_nm=args.fine_pixel_nm,
        coarse_iters=args.coarse_iters,
        fine_iters=args.fine_iters,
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
        res.save_opc_review_layout(args.output_dir / "multilevel_ilt_review.oas")
        res.save_report_markdown(args.output_dir / "multilevel_ilt_report.md")


if __name__ == "__main__":
    main()
