#!/usr/bin/env python3
"""Reproduce GPU-Enabled Level-Set ILT with SACG & Momentum (Yu et al., DATE 2021 / TCAD 2023).

References
----------
[yu2023gpulevelset] Z. Yu, G. Chen, Y. Ma, and B. Yu,
"A GPU-Enabled Level-Set Method for Mask Optimization,"
IEEE Transactions on Computer-Aided Design of Integrated Circuits and Systems (TCAD),
vol. 42, no. 2, pp. 594-605, Feb. 2023.
DOI: 10.1109/TCAD.2022.3175939 · PDF: https://www.cse.cuhk.edu.hk/~byu/papers/J80-TCAD2023-LevelSet.pdf

[yu2021gpulevelset] Z. Yu, G. Chen, Y. Ma, and B. Yu,
"A GPU-enabled Level Set Method for Mask Optimization,"
Proc. Design, Automation and Test in Europe Conference & Exhibition (DATE),
pp. 1835-1838, Feb. 2021.
DOI: 10.23919/DATE51398.2021.9474212 · PDF: https://www.cse.cuhk.edu.hk/~byu/papers/C115-DATE2021-LevelSet.pdf

Citation keys also used: [shen2009levelset] (SDF reinitialization & curvature flow),
[felzenszwalb2012edt] (exact linear-time 2D Euclidean distance transform).

Equation & Algorithm Traceability
---------------------------------
- [yu2023gpulevelset] Eq. 5, [felzenszwalb2012edt] -> exact 2D SDF initialization (`ops.signed_distance_field`)
- [yu2023gpulevelset] Eq. 6       -> exact binary zero-level-set mask `M = 1[phi >= 0]`
- [yu2023gpulevelset] Eqs. 7, 12-13 -> process-variation-aware corner fidelity objective
- [yu2023gpulevelset] Eq. 10      -> level-set velocity `g_i = G_i(M) * |grad(phi_i)|` (`ops.gradient_magnitude`)
- [yu2023gpulevelset] Eqs. 15-20, Alg. 1 -> SACG (PRP-FR hybrid) + momentum + CFL step (`ops.SACGOptimizer`)
- [yu2023gpulevelset] §III-E      -> irregular warm-start block max filter (`ops.block_max_filter`)
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import nanoopc as nopc
import numpy as np

GPU_LEVELSET_CITATIONS = [
    nopc.PaperCitation(
        key="yu2023gpulevelset",
        authors="Z. Yu, G. Chen, Y. Ma, and B. Yu",
        title="A GPU-Enabled Level-Set Method for Mask Optimization",
        venue="IEEE Transactions on Computer-Aided Design of Integrated Circuits and Systems (TCAD), vol. 42, no. 2",
        year=2023,
        pages="594-605",
        doi="10.1109/TCAD.2022.3175939",
        url="https://www.cse.cuhk.edu.hk/~byu/papers/J80-TCAD2023-LevelSet.pdf",
        bibtex=(
            "@article{yu2023gpulevelset,\n"
            "  author = {Yu, Ziyang and Chen, Guojin and Ma, Yuzhe and Yu, Bei},\n"
            "  title = {A GPU-Enabled Level-Set Method for Mask Optimization},\n"
            "  journal = {IEEE Transactions on Computer-Aided Design of Integrated Circuits and Systems},\n"
            "  volume = {42},\n"
            "  number = {2},\n"
            "  pages = {594--605},\n"
            "  year = {2023},\n"
            "  doi = {10.1109/TCAD.2022.3175939}\n"
            "}"
        ),
        role="SACG + momentum level-set ILT journal version",
    ),
    nopc.PaperCitation(
        key="yu2021gpulevelset",
        authors="Z. Yu, G. Chen, Y. Ma, and B. Yu",
        title="A GPU-enabled Level Set Method for Mask Optimization",
        venue="Proc. Design, Automation and Test in Europe Conference & Exhibition (DATE)",
        year=2021,
        pages="1835-1838",
        doi="10.23919/DATE51398.2021.9474212",
        url="https://www.cse.cuhk.edu.hk/~byu/papers/C115-DATE2021-LevelSet.pdf",
        bibtex=(
            "@inproceedings{yu2021gpulevelset,\n"
            "  author = {Yu, Ziyang and Chen, Guojin and Ma, Yuzhe and Yu, Bei},\n"
            "  title = {A GPU-enabled Level Set Method for Mask Optimization},\n"
            "  booktitle = {Proc. DATE},\n"
            "  pages = {1835--1838},\n"
            "  year = {2021},\n"
            "  doi = {10.23919/DATE51398.2021.9474212}\n"
            "}"
        ),
        role="Original conference formulation",
    ),
]


def run_gpu_levelset(
    source: str | Path | nopc.LayoutClip,
    *,
    optical: str | dict[str, Any] = "arf_193_immersion",
    iterations: int = 35,
    pixel_nm: float = 6.0,
    pvb_weight: float = 0.5,
    cfl_step: float = 0.9,
    momentum: float = 0.25,
    reinit_interval: int = 5,
    curvature_weight: float = 0.02,
    resist_steepness: float = 35.0,
    initial_mask: Any = None,
    prefilter_factor: int = 1,
) -> nopc.RunResult:
    """Run GPU-Enabled Level-Set ILT with SACG + momentum (Yu et al., TCAD 2023)."""
    opt = nopc.ops.SACGOptimizer(momentum=momentum, cfl_step=cfl_step)
    phi: np.ndarray | None = None

    def levelset_step(state: nopc.PixelIteration) -> np.ndarray:
        nonlocal phi
        if phi is None:
            seed = state.mask
            if prefilter_factor > 1:
                # [yu2023gpulevelset] §III-E: block max filter suppresses irregular initial speckles.
                seed = nopc.ops.block_max_filter(seed, factor=prefilter_factor)
            # [yu2023gpulevelset] Eq. 5 & [felzenszwalb2012edt]: exact Rust 2D EDT signed distance field.
            phi = nopc.ops.signed_distance_field(seed)

        # [yu2023gpulevelset] Eq. 6: exact binary zero-level-set mask M = 1[phi >= 0].
        mask_bin = (phi >= 0.0).astype(np.float64)
        # [yu2023gpulevelset] Eqs. 7, 12-13: nominal + outer/inner corner fidelity & SOCS adjoint.
        lg = state.model.litho_loss_and_grad(
            mask_bin,
            state.target,
            resist_steepness=resist_steepness,
            nominal_weight=1.0,
            corner_weight=pvb_weight,
            pvb_weight=0.25 * pvb_weight,
        )
        # [yu2023gpulevelset] Eq. 10: level-set gradient field G(M) * |grad(phi)| + [shen2009levelset] curvature flow.
        grad_mag = nopc.ops.gradient_magnitude(phi)
        levelset_grad = lg.grad_mask * grad_mag
        if curvature_weight > 0.0:
            levelset_grad = levelset_grad - curvature_weight * nopc.ops.mean_curvature_flow(phi)

        # [yu2023gpulevelset] Eqs. 15-20, Alg. 1: SACG PRP-FR + momentum + CFL-normalized update.
        progress = state.iteration / max(iterations, 1)
        step_cfl = cfl_step * (1.0 - 0.35 * progress)
        phi = np.clip(phi - opt.step(levelset_grad, cfl_step=step_cfl), -25.0, 25.0)
        if reinit_interval > 0 and (state.iteration + 1) % reinit_interval == 0:
            # [shen2009levelset]: Godunov upwind PDE reinitialization restoring |grad(phi)| = 1.
            phi = nopc.ops.reinitialize_sdf(phi, steps=3)

        # Smooth sigmoid projection for contour extraction while preserving exact 0.5 zero-level-set.
        return 1.0 / (1.0 + np.exp(-np.clip(phi / 0.6, -30.0, 30.0)))

    return nopc.run_ilt(
        source,
        levelset_step,
        iterations=iterations,
        optical=optical,
        initial_mask=initial_mask,
        solver_config={"pixel_nm": pixel_nm, "resist_steepness": resist_steepness},
        objective=lambda m: m["l2_error_pixels"] + 0.35 * m["pvband_pixels"],
        name="GPU-LevelSet SACG (Yu et al., TCAD 2023)",
        citations=GPU_LEVELSET_CITATIONS,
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

    res = run_gpu_levelset(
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
    print(f"Mask:     Islands={cplx['island_count']} | MSA={cplx['min_shape_area_nm2']:.0f} nm^2 | #Shots={cplx['shot_count']}")
    print(f"Runtime:  {res.total_runtime_ms:.1f} ms")
    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        res.save_opc_review_layout(args.output_dir / "gpu_levelset_review.oas")
        res.save_report_markdown(args.output_dir / "gpu_levelset_report.md")


if __name__ == "__main__":
    main()
