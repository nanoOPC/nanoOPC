#!/usr/bin/env python3
"""Reproduce CurvyILT: Curvilinear Mask Generation with Differentiable Morphology (Yang & Ren, ISPD 2025).

Reference
---------
[yang2025curvyilt] H. Yang and H. Ren, "GPU-Accelerated Inverse Lithography
Towards High Quality Curvy Mask Generation," Proc. 2025 International Symposium
on Physical Design (ISPD), pp. 42-50, Mar. 2025.
DOI: 10.1145/3698364.3705343 · arXiv: https://arxiv.org/abs/2411.07311

Citation keys also used: [kingma2014adam] (Adam), [hopkins1953] & [pati1994socs] (SOCS adjoint).

Equation & Algorithm Traceability
---------------------------------
- [yang2025curvyilt] Alg. 1       -> Curvilinear Design Retargeting (`ops.curvilinear_retarget`)
- [yang2025curvyilt] Eq. 3        -> shifted sigmoid relaxation `M_c = sigmoid(beta_1 * (M - 0.5))`
- [yang2025curvyilt] Algs. 2 & 3  -> differentiable morphological cleaner (`ops.curvilinear_morph_filter`)
- [yang2025curvyilt] Eq. 14       -> nominal L2 + PVBand + Fourier high-frequency penalty (`ops.high_freq_loss_and_grad`)
- [yang2025curvyilt] Defs. 3 & 4  -> Minimum Shape Area (MSA) & Minimum Shape Distance (MSD) (`mask_complexity`)
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import nanoopc as nopc
import numpy as np

CURVYILT_CITATION = nopc.PaperCitation(
    key="yang2025curvyilt",
    authors="H. Yang and H. Ren",
    title="GPU-Accelerated Inverse Lithography Towards High Quality Curvy Mask Generation",
    venue="Proc. 2025 International Symposium on Physical Design (ISPD)",
    year=2025,
    pages="42-50",
    doi="10.1145/3698364.3705343",
    url="https://arxiv.org/abs/2411.07311",
    bibtex=(
        "@inproceedings{yang2025curvyilt,\n"
        "  author = {Yang, Haoyu and Ren, Haoxing},\n"
        "  title = {GPU-Accelerated Inverse Lithography Towards High Quality Curvy Mask Generation},\n"
        "  booktitle = {Proc. 2025 International Symposium on Physical Design (ISPD)},\n"
        "  pages = {42--50},\n"
        "  year = {2025},\n"
        "  doi = {10.1145/3698364.3705343},\n"
        "  url = {https://arxiv.org/abs/2411.07311}\n"
        "}"
    ),
    role="Curvilinear ILT with CDR and differentiable morphology reproduction",
)


def run_curvyilt(
    source: str | Path | nopc.LayoutClip,
    *,
    optical: str | dict[str, Any] = "arf_193_immersion",
    iterations: int = 35,
    pixel_nm: float = 6.0,
    cdr_radius_px: int = 2,
    morph_radius_px: int = 1,
    morph_start_iter: int = 10,
    morph_step: int = 3,
    mask_steepness: float = 6.0,
    resist_steepness: float = 35.0,
    pvb_weight: float = 1.0,
    high_freq_weight: float = 1e-2,
    lr: float = 0.14,
) -> nopc.RunResult:
    """Run CurvyILT-style curvilinear mask optimization."""
    opt = nopc.ops.AdamOptimizer(lr=lr)
    latent: np.ndarray | None = None
    target_cdr: np.ndarray | None = None

    def curvy_step(state: nopc.PixelIteration) -> np.ndarray:
        nonlocal latent, target_cdr
        if target_cdr is None or latent is None:
            # [yang2025curvyilt] Alg. 1: Curvilinear Design Retargeting (CDR) on Manhattan target.
            target_cdr = nopc.ops.curvilinear_retarget(state.target, radius_px=cdr_radius_px)
            # [yang2025curvyilt] Alg. 3 line 5: initialize M = Z*_r under shifted sigmoid (offset=0.5).
            latent = target_cdr.copy()

        # [yang2025curvyilt] Eq. 3: shifted sigmoid relaxation M_c = sigmoid(beta_1 * (M - 0.5)).
        mc, dm_dl = nopc.ops.sigmoid_mask(latent, steepness=mask_steepness, offset=0.5)
        morph_vjp = None
        if morph_radius_px > 0 and state.iteration >= morph_start_iter and state.iteration % morph_step == 0:
            # [yang2025curvyilt] Alg. 2 & Alg. 3: differentiable morphological opening + closing cleaner.
            mc_eff, morph_vjp = nopc.ops.curvilinear_morph_filter(mc, radius_px=morph_radius_px)
        else:
            mc_eff = mc

        # [yang2025curvyilt] Eq. 14: nominal L2 against CDR target + PVBand + high-frequency spectral loss.
        lg = state.model.litho_loss_and_grad(
            mc_eff,
            target_cdr,
            resist_steepness=resist_steepness,
            nominal_weight=1.0,
            pvb_weight=pvb_weight,
        )
        _, grad_hf = nopc.ops.high_freq_loss_and_grad(mc_eff, cutoff_ratio=0.35)
        grad_mc = lg.grad_mask + high_freq_weight * grad_hf
        if morph_vjp is not None:
            # [yang2025curvyilt] Alg. 2: exact max/min-pooling subgradient VJP through morph filter.
            grad_mc = morph_vjp(grad_mc)

        # [kingma2014adam]: Adam step on latent mask parameter.
        latent = np.clip(latent - opt.step(grad_mc * dm_dl), -2.5, 3.5)
        next_mc, _ = nopc.ops.sigmoid_mask(latent, steepness=mask_steepness, offset=0.5)
        # [yang2025curvyilt] Alg. 3 lines 21-25: enforce curvilinear opening + closing to remove
        # isolated sub-resolution speckles and sharp notches while preserving optimality.
        if morph_radius_px > 0 and state.iteration >= morph_start_iter:
            next_mc = nopc.ops.closing(nopc.ops.opening(next_mc, morph_radius_px), morph_radius_px)
        return next_mc

    return nopc.run_ilt(
        source,
        curvy_step,
        iterations=iterations,
        optical=optical,
        solver_config={"pixel_nm": pixel_nm, "resist_steepness": resist_steepness},
        objective=lambda m: m["l2_error_pixels"] + 0.5 * m["pvband_pixels"],
        name="CurvyILT (Yang & Ren, ISPD 2025)",
        citations=[CURVYILT_CITATION],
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

    res = run_curvyilt(
        args.layout,
        optical=args.preset,
        iterations=args.iterations,
        pixel_nm=args.pixel_nm,
    )
    mb, ma = res.metrics_before, res.metrics_after
    cplx = res.mask_complexity()
    msd = f"{cplx['min_shape_distance_nm']:.1f} nm" if cplx["min_shape_distance_nm"] is not None else "n/a"
    print(f"Solver:   {res.solver_metadata.display_name}")
    print(f"L2:       {mb['l2_error_pixels']:.0f} -> {ma['l2_error_pixels']:.0f} px")
    print(f"PVBand:   {mb['pvband_nm2']:.0f} -> {ma['pvband_nm2']:.0f} nm^2")
    print(f"Mean EPE: {mb['mean_abs_epe_nm']:.2f} -> {ma['mean_abs_epe_nm']:.2f} nm")
    print(f"CurvyMRC: Islands={cplx['island_count']} | MSA={cplx['min_shape_area_nm2']:.0f} nm^2 | MSD={msd}")
    print(f"Runtime:  {res.total_runtime_ms:.1f} ms")
    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        res.save_opc_review_layout(args.output_dir / "curvyilt_review.oas")
        res.save_report_markdown(args.output_dir / "curvyilt_report.md")


if __name__ == "__main__":
    main()
