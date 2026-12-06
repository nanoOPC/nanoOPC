#!/usr/bin/env python3
"""Reproduce DiffOPC: Differentiable Edge-based OPC (Chen et al., ICCAD 2024).

Reference
---------
[chen2024diffopc] G. Chen, H. Yang, H. M. Ren, B. Yu, and D. Z. Pan,
"Differentiable Edge-based OPC," Proc. 43rd IEEE/ACM International Conference on
Computer-Aided Design (ICCAD), pp. 1-9, 2024.
DOI: 10.1145/3676536.3676764 · arXiv: https://arxiv.org/abs/2408.08969

Citation keys also used: [kingma2014adam] (Adam optimizer), [hopkins1953] & [pati1994socs]
(Hopkins/SOCS partially coherent imaging & analytical adjoint).

Equation & Algorithm Traceability
---------------------------------
- [chen2024diffopc] Alg. 1     -> midpoint-anchored fragmentation (`fragmentation="diff_opc"`)
- [chen2024diffopc] Eqs. 6-9   -> multi-corner L2 + PVBand differentiable lithographic loss
- [chen2024diffopc] Eqs. 12-17 -> differentiable normal-strip EPE loss
- [chen2024diffopc] Alg. 4, Eq. 10 -> mask-to-edge gradient projection (`EdgeIteration.segment_gradient`)
- [chen2024diffopc] §2.2       -> Manhattan VSB shot count metric (`RunResult.mask_complexity()["shot_count"]`)
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import nanoopc as nopc
import numpy as np

DIFFOPC_CITATION = nopc.PaperCitation(
    key="chen2024diffopc",
    authors="G. Chen, H. Yang, H. M. Ren, B. Yu, and D. Z. Pan",
    title="Differentiable Edge-based OPC",
    venue="Proc. 43rd IEEE/ACM International Conference on Computer-Aided Design (ICCAD)",
    year=2024,
    pages="1-9",
    doi="10.1145/3676536.3676764",
    url="https://arxiv.org/abs/2408.08969",
    bibtex=(
        "@inproceedings{chen2024diffopc,\n"
        "  author = {Chen, Guojin and Yang, Haoyu and Ren, Haoxing Mark and Yu, Bei and Pan, David Z.},\n"
        "  title = {Differentiable Edge-based OPC},\n"
        "  booktitle = {Proc. 43rd IEEE/ACM ICCAD},\n"
        "  pages = {1--9},\n"
        "  year = {2024},\n"
        "  doi = {10.1145/3676536.3676764},\n"
        "  url = {https://arxiv.org/abs/2408.08969}\n"
        "}"
    ),
    role="Differentiable edge-based OPC algorithm reproduction",
)


def run_diffopc(
    source: str | Path | nopc.LayoutClip,
    *,
    optical: str | dict[str, Any] = "arf_193_immersion",
    iterations: int = 35,
    pixel_nm: float = 6.0,
    max_segment_nm: float = 60.0,
    lr_nm: float = 3.0,
    pvb_weight: float = 0.9,
    epe_weight: float = 40.0,
    samples_per_segment: int = 3,
    enforce_mrc: bool = True,
) -> nopc.RunResult:
    """Run DiffOPC-style differentiable edge-based OPC on a layout."""
    # [kingma2014adam] Bias-corrected Adam over 1D segment bias vector (DiffOPC §III-C).
    opt = nopc.ops.AdamOptimizer(lr=lr_nm)

    def diffopc_step(state: nopc.EdgeIteration) -> np.ndarray:
        # [chen2024diffopc] Eqs. 6-9 (L2 + PVB), Eqs. 12-17 (differentiable EPE strip loss),
        # and Alg. 4 / Eq. 10 (exact SOCS mask-to-edge gradient projection at shifted midpoints).
        seg_grad = state.segment_gradient(
            nominal_weight=1.0,
            pvb_weight=pvb_weight,
            epe_weight=epe_weight,
            epe_band_px=2,
            epe_steepness=35.0,
            resist_steepness=35.0,
            samples_per_segment=samples_per_segment,
        )
        # [chen2024diffopc] §III-C & [kingma2014adam]: descent step on segment displacements.
        return -opt.step(seg_grad)

    return nopc.run_opc(
        source,
        diffopc_step,
        iterations=iterations,
        optical=optical,
        solver_config={
            "pixel_nm": pixel_nm,
            "max_step_nm": 8.0,
            "max_total_shift_nm": 36.0,
            "segmentation": {
                # [chen2024diffopc] Alg. 1: midpoint-anchored corner-preserving fragmentation.
                "fragmentation": "diff_opc",
                "max_segment_len_nm": max_segment_nm,
            },
        },
        objective=lambda m: m["l2_error_pixels"] + 0.5 * m["pvband_pixels"] + 4.0 * m["mean_abs_epe_nm"],
        stop_on_tolerance=False,
        enforce_mrc=enforce_mrc,
        name="DiffOPC (Chen et al., ICCAD 2024)",
        citations=[DIFFOPC_CITATION],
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
    parser.add_argument("--iterations", type=int, default=25)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    res = run_diffopc(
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
    print(f"Mean EPE: {mb['mean_abs_epe_nm']:.2f} -> {ma['mean_abs_epe_nm']:.2f} nm (viol: {ma['epe_violations']}/{ma['total_meps']})")
    print(f"Mask:     MRC={res.mrc_report['passed']} | #Shots={cplx['shot_count']} | MSA={cplx['min_shape_area_nm2']:.0f} nm^2")
    print(f"Runtime:  {res.total_runtime_ms:.1f} ms")
    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        res.save_opc_review_layout(args.output_dir / "diffopc_review.oas")
        res.save_report_markdown(args.output_dir / "diffopc_report.md")


if __name__ == "__main__":
    main()
