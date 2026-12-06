#!/usr/bin/env python3
"""Reproduce CTM-SRAF: Constraint-Aware SRAF Generation + Co-Optimization (Yu et al., TCAD 2023).

Reference
---------
[yu2023ctmsraf] Z. Yu, P. Liao, Y. Ma, B. Yu, and M. D. F. Wong,
"CTM-SRAF: Continuous Transmission Mask-Based Constraint-Aware Subresolution
Assist Feature Generation," IEEE Transactions on Computer-Aided Design of
Integrated Circuits and Systems (TCAD), vol. 42, no. 10, pp. 3402-3411, Oct. 2023.
DOI: 10.1109/TCAD.2023.3239559 · PDF: https://www.cse.cuhk.edu.hk/~byu/papers/J91-TCAD2023-SRAF.pdf

Citation keys also used: [yu2023gpulevelset] (Stage 5 main+SRAF level-set co-optimization),
[kingma2014adam] (Stage 1 relaxed CTM solver).

Equation & Algorithm Traceability
---------------------------------
- [yu2023ctmsraf] §III-A, Eqs. 3-5       -> smooth relaxed CTM optimization (`steepness=1.5`)
- [yu2023ctmsraf] §III-B                 -> safe SRAF region `R_sraf = R_eff \\ R_opc` (`ops.sraf_safe_region`)
- [yu2023ctmsraf] §III-C, Alg. 1, Eqs. 6-12, Thm. 3 -> 0-1 IQP seed selection (`ops.select_sraf_seeds`)
- [yu2023ctmsraf] §III-D, Eqs. 13-15     -> 4-probe rectangular SRAF evolution (`ops.evolve_sraf_boxes`)
- [yu2023ctmsraf] §III-D                 -> worst-case corner non-printability filter (`ops.filter_printable_srafs`)
- [yu2023ctmsraf] §IV & [yu2023gpulevelset] -> main+SRAF co-optimization (`run_gpu_levelset(..., initial_mask=...)`)
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import nanoopc as nopc
import numpy as np
from reproduce_gpu_levelset import run_gpu_levelset

CTM_SRAF_CITATION = nopc.PaperCitation(
    key="yu2023ctmsraf",
    authors="Z. Yu, P. Liao, Y. Ma, B. Yu, and M. D. F. Wong",
    title="CTM-SRAF: Continuous Transmission Mask-Based Constraint-Aware Subresolution Assist Feature Generation",
    venue="IEEE Transactions on Computer-Aided Design of Integrated Circuits and Systems (TCAD), vol. 42, no. 10",
    year=2023,
    pages="3402-3411",
    doi="10.1109/TCAD.2023.3239559",
    url="https://www.cse.cuhk.edu.hk/~byu/papers/J91-TCAD2023-SRAF.pdf",
    bibtex=(
        "@article{yu2023ctmsraf,\n"
        "  author = {Yu, Ziyang and Liao, Peiyu and Ma, Yuzhe and Yu, Bei and Wong, Martin D. F.},\n"
        "  title = {CTM-SRAF: Continuous Transmission Mask-Based Constraint-Aware Subresolution Assist Feature Generation},\n"
        "  journal = {IEEE Transactions on Computer-Aided Design of Integrated Circuits and Systems},\n"
        "  volume = {42},\n"
        "  number = {10},\n"
        "  pages = {3402--3411},\n"
        "  year = {2023},\n"
        "  doi = {10.1109/TCAD.2023.3239559}\n"
        "}"
    ),
    role="CTM-based constraint-aware SRAF generation and co-optimization",
)


@dataclass(frozen=True)
class CtmSrafOutput:
    """Complete CTM-SRAF output including evolved SRAF geometry and co-optimized mask."""

    result: nopc.RunResult
    ctm: np.ndarray
    sraf_mask: np.ndarray
    sraf_boxes_px: list[tuple[int, int, int, int]]
    sraf_polygons_nm: list[list[tuple[float, float]]]


def run_ctm_sraf(
    source: str | Path | nopc.LayoutClip,
    *,
    optical: str | dict[str, Any] = "arf_193_immersion",
    pixel_nm: float = 6.0,
    ctm_iters: int = 12,
    coopt_iters: int = 25,
    d_opc_nm: float = 36.0,
    d_sraf_nm: float = 160.0,
    min_sraf_space_nm: float = 48.0,
    min_sraf_width_nm: float = 18.0,
    max_sraf_length_nm: float = 84.0,
    min_ctm: float = 0.20,
) -> CtmSrafOutput:
    """Run CTM-SRAF seed generation, rectangular evolution, and main+SRAF co-optimization."""
    clip = nopc.load_layout(source) if isinstance(source, (str, Path)) else source
    model = nopc.OpticalModel(clip.roi_tuple(), pixel_nm=pixel_nm, halo_nm=140.0, params=optical)
    target = (model.rasterize(clip.target_polygons) >= 0.5).astype(np.float64)

    # [yu2023ctmsraf] §III-A, Eqs. 3-5: Relaxed CTM via smooth sigmoid (theta_P = 1.5) + [kingma2014adam].
    p = nopc.ops.inverse_sigmoid_mask(target, steepness=1.5, eps=0.15)
    opt = nopc.ops.AdamOptimizer(lr=0.45)
    ctm = target.copy()
    for _ in range(ctm_iters):
        ctm, dm_dp = nopc.ops.sigmoid_mask(p, steepness=1.5)
        lg = model.litho_loss_and_grad(
            ctm, target, resist_steepness=30.0, nominal_weight=1.0, corner_weight=0.5, pvb_weight=0.6
        )
        p = np.clip(p - opt.step(lg.grad_mask * dm_dp), -4.0, 4.0)
    ctm, _ = nopc.ops.sigmoid_mask(p, steepness=1.5)

    # [yu2023ctmsraf] §III-B: Legal SRAF band R_sraf = R_eff \ R_opc.
    min_space_px = max(2, int(round(d_opc_nm / pixel_nm)))
    max_dist_px = max(min_space_px + 3, int(round(d_sraf_nm / pixel_nm)))
    sraf_space_px = max(2, int(round(min_sraf_space_nm / pixel_nm)))
    min_w_px = max(2, int(round(min_sraf_width_nm / pixel_nm)))
    max_l_px = max(min_w_px + 2, int(round(max_sraf_length_nm / pixel_nm)))

    safe = nopc.ops.sraf_safe_region(target, min_space_px=min_space_px, max_distance_px=max_dist_px)
    # [yu2023ctmsraf] §III-C, Alg. 1, Eqs. 6-12 & Thm. 3: conflict-free 0-1 IQP seed selection.
    seeds_rc, _ = nopc.ops.select_sraf_seeds(
        ctm, safe, min_space_px=float(sraf_space_px), seed_size_px=3, min_ctm=min_ctm
    )
    # [yu2023ctmsraf] §III-D, Eqs. 13-15: 4-probe rectangular SRAF shape evolution.
    _, raw_boxes = nopc.ops.evolve_sraf_boxes(
        ctm,
        seeds_rc,
        safe,
        threshold_ratio=0.70,
        min_width_px=min_w_px,
        max_length_px=max_l_px,
        min_space_px=sraf_space_px,
    )
    # [yu2023ctmsraf] §III-D: worst-case overdose corner non-printability verification.
    sraf_mask, legal_boxes = nopc.ops.filter_printable_srafs(model, target, raw_boxes, corner_idx=1)
    sraf_polys = model.boxes_to_polygons(legal_boxes)

    # [yu2023ctmsraf] §IV & [yu2023gpulevelset]: Co-optimize main pattern + legal SRAFs via GPU-LevelSet.
    combined_init = np.maximum(target, sraf_mask)
    res = run_gpu_levelset(
        clip,
        optical=optical,
        iterations=coopt_iters,
        pixel_nm=pixel_nm,
        pvb_weight=0.6,
        initial_mask=combined_init,
    )
    # Attach CTM-SRAF citation metadata directly on the returned RunResult
    res.solver_metadata = nopc.SolverMetadata(
        id=res.solver_metadata.id,
        display_name="CTM-SRAF + LevelSet Co-Opt (Yu et al., TCAD 2023)",
        category="sraf_ilt",
        summary_en="CTM-based IQP seed selection, probe SRAF evolution, and level-set co-optimization.",
        summary_zh="基于连续透射掩膜（CTM）的约束感知 SRAF 生成与水平集协同优化。",
        formulation="max w^T z - 0.5*lambda*z^T H z + probe SRAF evolution + LevelSet co-opt",
        citations=[CTM_SRAF_CITATION, *res.solver_metadata.citations],
        is_builtin=False,
    )
    return CtmSrafOutput(
        result=res,
        ctm=ctm,
        sraf_mask=sraf_mask,
        sraf_boxes_px=legal_boxes,
        sraf_polygons_nm=sraf_polys,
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
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    out = run_ctm_sraf(args.layout, optical=args.preset, pixel_nm=args.pixel_nm)
    res = out.result
    mb, ma = res.metrics_before, res.metrics_after
    cplx = res.mask_complexity()
    print(f"Solver:   {res.solver_metadata.display_name}")
    print(f"SRAFs:    {len(out.sraf_boxes_px)} non-printing legal Manhattan SRAF rectangles")
    print(f"L2:       {mb['l2_error_pixels']:.0f} -> {ma['l2_error_pixels']:.0f} px")
    print(f"PVBand:   {mb['pvband_nm2']:.0f} -> {ma['pvband_nm2']:.0f} nm^2")
    print(f"Mean EPE: {mb['mean_abs_epe_nm']:.2f} -> {ma['mean_abs_epe_nm']:.2f} nm")
    print(f"Mask:     Islands={cplx['island_count']} | MSA={cplx['min_shape_area_nm2']:.0f} nm^2 | #Shots={cplx['shot_count']}")
    print(f"Runtime:  {res.total_runtime_ms:.1f} ms")
    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        res.save_opc_review_layout(args.output_dir / "ctm_sraf_review.oas")
        res.save_report_markdown(args.output_dir / "ctm_sraf_report.md")


if __name__ == "__main__":
    main()
