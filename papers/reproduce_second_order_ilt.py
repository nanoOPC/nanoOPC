#!/usr/bin/env python3
"""Reproduce Scalable Second-Order Optimizer for ILT (Zheng, Yu, Yu & Wong, DATE 2026).

Reference
---------
[zheng2026ilt2ndopt] S. Zheng, Z. Yu, B. Yu, and M. Wong,
"Scalable Second-Order Optimizer for Full-Chip Inverse Lithography Techniques,"
Proc. Design, Automation & Test in Europe Conference (DATE), pp. 1-7, Apr. 2026.
DOI: 10.23919/DATE69613.2026.11539366 · PDF: https://www.cse.cuhk.edu.hk/~byu/papers/C328-DATE2026-ILT2ndOpt.pdf

Citation keys also used: [gao2014mosaic] (PVBand objective), [poonawala2007ilt] (TV smoothness).

Equation & Algorithm Traceability
---------------------------------
- [zheng2026ilt2ndopt] Eqs. 10-11, Alg. 1 -> Hutchinson Rademacher diagonal-Hessian estimator refreshed every S_H steps
- [zheng2026ilt2ndopt] Eqs. 13-14         -> bias-corrected EMAs of gradient m_hat and diagonal Hessian H_hat
- [zheng2026ilt2ndopt] Eq. 16             -> SRAF-balanced gradient modulation `x_{t+1} = x_t - gamma * sign(H_hat^{-1} m_hat)`
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import nanoopc as nopc
import numpy as np

SECOND_ORDER_ILT_CITATION = nopc.PaperCitation(
    key="zheng2026ilt2ndopt",
    authors="S. Zheng, Z. Yu, B. Yu, and M. Wong",
    title="Scalable Second-Order Optimizer for Full-Chip Inverse Lithography Techniques",
    venue="Proc. Design, Automation & Test in Europe Conference (DATE)",
    year=2026,
    pages="1-7",
    doi="10.23919/DATE69613.2026.11539366",
    url="https://www.cse.cuhk.edu.hk/~byu/papers/C328-DATE2026-ILT2ndOpt.pdf",
    bibtex=(
        "@inproceedings{zheng2026ilt2ndopt,\n"
        "  author = {Zheng, Su and Yu, Ziyang and Yu, Bei and Wong, Martin},\n"
        "  title = {Scalable Second-Order Optimizer for Full-Chip Inverse Lithography Techniques},\n"
        "  booktitle = {Proc. DATE},\n"
        "  pages = {1--7},\n"
        "  year = {2026},\n"
        "  doi = {10.23919/DATE69613.2026.11539366}\n"
        "}"
    ),
    role="Hutchinson diagonal-Hessian second-order ILT optimizer reproduction",
)


def run_second_order_ilt(
    source: str | Path | nopc.LayoutClip,
    *,
    optical: str | dict[str, Any] = "arf_193_immersion",
    iterations: int = 28,
    pixel_nm: float = 6.0,
    lr: float = 0.08,
    hessian_interval: int = 8,
    mask_steepness: float = 6.0,
    resist_steepness: float = 35.0,
    pvb_weight: float = 1.0,
    tv_weight: float = 0.02,
    modulation: str = "sign",
) -> nopc.RunResult:
    """Run Hutchinson diagonal-Hessian second-order ILT (Zheng et al., DATE 2026)."""
    opt = nopc.ops.HutchinsonSecondOrderOptimizer(
        lr=lr,
        beta1=0.9,
        beta2=0.99,
        hessian_interval=hessian_interval,
        num_probes=1,
        fd_eps=1e-3,
        damping=1e-3,
        modulation="sign" if modulation == "sign" else "clip",
        seed=0,
    )
    latent: np.ndarray | None = None

    def second_order_step(state: nopc.PixelIteration) -> np.ndarray:
        nonlocal latent
        if latent is None:
            # [zheng2026ilt2ndopt] Alg. 1 line 1: initialize latent parameter from target (shifted sigmoid offset=0.5).
            latent = state.target.copy()

        def grad_wrt_latent(x: np.ndarray) -> np.ndarray:
            mc, dm_dx = nopc.ops.sigmoid_mask(x, steepness=mask_steepness, offset=0.5)
            # [gao2014mosaic] & [zheng2026ilt2ndopt] §II: multi-corner L2 + PVBand loss & exact SOCS adjoint.
            lg = state.model.litho_loss_and_grad(
                mc,
                state.target,
                resist_steepness=resist_steepness,
                nominal_weight=1.0,
                pvb_weight=pvb_weight,
            )
            g_m = lg.grad_mask
            if tv_weight > 0.0:
                # [poonawala2007ilt]: isotropic TV smoothness regularization.
                _, g_tv = nopc.ops.tv_loss_and_grad(mc)
                g_m = g_m + tv_weight * g_tv
            return g_m * dm_dx

        grad = grad_wrt_latent(latent)
        progress = state.iteration / max(iterations, 1)
        step_lr = lr * (1.0 - 0.5 * progress)
        # [zheng2026ilt2ndopt] Eqs. 10-16 & Alg. 1: Hutchinson diagonal-Hessian EMA + sign/clip modulation.
        delta = opt.step(grad, params=latent, grad_fn=grad_wrt_latent, lr=step_lr)
        latent = np.clip(latent - delta, -2.5, 3.5)
        next_mc, _ = nopc.ops.sigmoid_mask(latent, steepness=mask_steepness, offset=0.5)
        return next_mc

    return nopc.run_ilt(
        source,
        second_order_step,
        iterations=iterations,
        optical=optical,
        solver_config={"pixel_nm": pixel_nm, "resist_steepness": resist_steepness},
        objective=lambda m: m["l2_error_pixels"] + 0.5 * m["pvband_pixels"],
        name="2nd-Order Hutchinson ILT (Zheng et al., DATE 2026)",
        citations=[SECOND_ORDER_ILT_CITATION],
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
    parser.add_argument("--iterations", type=int, default=28)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    res = run_second_order_ilt(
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
    print(f"Mask:     Islands={cplx['island_count']} | MSA={cplx['min_shape_area_nm2']:.0f} nm^2 | #Shots={cplx['shot_count']}")
    print(f"Runtime:  {res.total_runtime_ms:.1f} ms")
    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        res.save_opc_review_layout(args.output_dir / "second_order_ilt_review.oas")
        res.save_report_markdown(args.output_dir / "second_order_ilt_report.md")


if __name__ == "__main__":
    main()
