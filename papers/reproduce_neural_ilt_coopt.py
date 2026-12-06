#!/usr/bin/env python3
"""Reproduce Neural-ILT Printability & Complexity Co-Optimization + GAN-OPC Warm-Start Refinement.

References
----------
[jiang2020neuralilt] B. Jiang, L. Liu, Y. Ma, H. Zhang, B. Yu, and E. F. Y. Young,
"Neural-ILT: Migrating ILT to Neural Networks for Mask Printability and
Complexity Co-optimization," Proc. 39th IEEE/ACM ICCAD, pp. 1-9, Nov. 2020.
DOI: 10.1145/3400302.3415704 · PDF: https://www.cse.cuhk.edu.hk/~byu/papers/C103-ICCAD2020-Neural-ILT.pdf

[jiang2022neuralilt2] B. Jiang, L. Liu, Y. Ma, B. Yu, and E. F. Y. Young,
"Neural-ILT 2.0: Migrating ILT to Domain-Specific and Multitask-Enabled
Neural Network," IEEE TCAD, vol. 41, no. 8, pp. 2671-2684, Aug. 2022.
DOI: 10.1109/TCAD.2021.3109556 · PDF: https://www.cse.cuhk.edu.hk/~byu/papers/J67-TCAD2022-Neural-ILT.pdf

[yang2020ganopc] H. Yang, S. Li, Z. Deng, Y. Ma, B. Yu, and E. F. Y. Young,
"GAN-OPC: Mask Optimization With Lithography-Guided Generative Adversarial
Nets," IEEE TCAD, vol. 39, no. 10, pp. 2822-2834, Oct. 2020.
DOI: 10.1109/TCAD.2019.2939329 (Conference: [yang2018ganopc], DAC 2018, pp. 1-6,
DOI: 10.1109/DAC.2018.8465816).

Equation & Algorithm Traceability
---------------------------------
- [jiang2022neuralilt2] Eqs. 4, 8, 10 -> `L_refine = alpha * ||Z_nom - Z_t||_4^4 + beta * ||Z_in - Z_out||_2^2`
- [yang2020ganopc] §III               -> warm-start quasi-mask + ILT refinement (`initial_mask=...`)
- [kingma2014adam]                    -> Adam refinement optimizer (`ops.AdamOptimizer`)
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import nanoopc as nopc
import numpy as np

NEURAL_ILT_GAN_OPC_CITATIONS = [
    nopc.PaperCitation(
        key="jiang2020neuralilt",
        authors="B. Jiang, L. Liu, Y. Ma, H. Zhang, B. Yu, and E. F. Y. Young",
        title="Neural-ILT: Migrating ILT to Neural Networks for Mask Printability and Complexity Co-optimization",
        venue="Proc. 39th IEEE/ACM International Conference on Computer-Aided Design (ICCAD)",
        year=2020,
        pages="1-9",
        doi="10.1145/3400302.3415704",
        url="https://www.cse.cuhk.edu.hk/~byu/papers/C103-ICCAD2020-Neural-ILT.pdf",
        bibtex=(
            "@inproceedings{jiang2020neuralilt,\n"
            "  author = {Jiang, Bentian and Liu, Lixin and Ma, Yuzhe and Zhang, Hang and Yu, Bei and Young, Evangeline F. Y.},\n"
            "  title = {Neural-ILT: Migrating ILT to Neural Networks for Mask Printability and Complexity Co-optimization},\n"
            "  booktitle = {Proc. 39th IEEE/ACM ICCAD},\n"
            "  pages = {1--9},\n"
            "  year = {2020},\n"
            "  doi = {10.1145/3400302.3415704}\n"
            "}"
        ),
        role="Neural-ILT printability + complexity co-optimization objective",
    ),
    nopc.PaperCitation(
        key="jiang2022neuralilt2",
        authors="B. Jiang, L. Liu, Y. Ma, B. Yu, and E. F. Y. Young",
        title="Neural-ILT 2.0: Migrating ILT to Domain-Specific and Multitask-Enabled Neural Network",
        venue="IEEE Transactions on Computer-Aided Design of Integrated Circuits and Systems (TCAD), vol. 41, no. 8",
        year=2022,
        pages="2671-2684",
        doi="10.1109/TCAD.2021.3109556",
        url="https://www.cse.cuhk.edu.hk/~byu/papers/J67-TCAD2022-Neural-ILT.pdf",
        bibtex=(
            "@article{jiang2022neuralilt2,\n"
            "  author = {Jiang, Bentian and Liu, Lixin and Ma, Yuzhe and Yu, Bei and Young, Evangeline F. Y.},\n"
            "  title = {Neural-ILT 2.0: Migrating ILT to Domain-Specific and Multitask-Enabled Neural Network},\n"
            "  journal = {IEEE Transactions on Computer-Aided Design of Integrated Circuits and Systems},\n"
            "  volume = {41},\n"
            "  number = {8},\n"
            "  pages = {2671--2684},\n"
            "  year = {2022},\n"
            "  doi = {10.1109/TCAD.2021.3109556}\n"
            "}"
        ),
        role="Journal extension detailing Eq. 10 printability/complexity layers",
    ),
    nopc.PaperCitation(
        key="yang2020ganopc",
        authors="H. Yang, S. Li, Z. Deng, Y. Ma, B. Yu, and E. F. Y. Young",
        title="GAN-OPC: Mask Optimization With Lithography-Guided Generative Adversarial Nets",
        venue="IEEE Transactions on Computer-Aided Design of Integrated Circuits and Systems (TCAD), vol. 39, no. 10",
        year=2020,
        pages="2822-2834",
        doi="10.1109/TCAD.2019.2939329",
        url="https://www.cse.cuhk.edu.hk/~byu/papers/J47-TCAD2020-GAN-OPC.pdf",
        bibtex=(
            "@article{yang2020ganopc,\n"
            "  author = {Yang, Haoyu and Li, Shuhe and Deng, Zihao and Ma, Yuzhe and Yu, Bei and Young, Evangeline F. Y.},\n"
            "  title = {GAN-OPC: Mask Optimization With Lithography-Guided Generative Adversarial Nets},\n"
            "  journal = {IEEE Transactions on Computer-Aided Design of Integrated Circuits and Systems},\n"
            "  volume = {39},\n"
            "  number = {10},\n"
            "  pages = {2822--2834},\n"
            "  year = {2020},\n"
            "  doi = {10.1109/TCAD.2019.2939329}\n"
            "}"
        ),
        role="Warm-start quasi-mask + ILT refinement paradigm",
    ),
]


def run_neural_ilt_coopt(
    source: str | Path | nopc.LayoutClip,
    *,
    optical: str | dict[str, Any] = "arf_193_immersion",
    iterations: int = 25,
    pixel_nm: float = 6.0,
    alpha: float = 1.0,
    beta: float = 0.8,
    tv_weight: float = 0.03,
    mask_steepness: float = 4.0,
    resist_steepness: float = 50.0,
    lr: float = 0.22,
    warm_start: bool = True,
    initial_mask: Any = None,
) -> nopc.RunResult:
    """Run Neural-ILT Eq. 10 printability/complexity co-optimization with optional warm start."""
    clip = nopc.load_layout(source) if isinstance(source, (str, Path)) else source
    init_source = initial_mask
    warm_ms = 0.0
    if init_source is None and warm_start:
        # [yang2020ganopc] §III: fast quasi-mask warm start (rule-OPC here, or any U-Net/GAN mask via initial_mask).
        pre = nopc.run_solver(clip, solver="rule_opc", optical=optical, solver_config={"pixel_nm": pixel_nm})
        init_source = pre
        warm_ms = pre.total_runtime_ms

    opt = nopc.ops.AdamOptimizer(lr=lr)
    latent: np.ndarray | None = None

    def coopt_step(state: nopc.PixelIteration) -> np.ndarray:
        nonlocal latent
        if latent is None:
            # [jiang2022neuralilt2] §III: invert warm-start mask into continuous sigmoid latent field.
            latent = nopc.ops.inverse_sigmoid_mask(state.mask, steepness=mask_steepness, eps=0.12)

        mc, dm_dl = nopc.ops.sigmoid_mask(latent, steepness=mask_steepness)
        # [jiang2022neuralilt2] Eqs. 4, 8, 10: alpha * ||Z_nom - Z_t||_4^4 + beta * ||Z_in - Z_out||_2^2.
        lg = state.model.litho_loss_and_grad(
            mc,
            state.target,
            resist_steepness=resist_steepness,
            nominal_weight=alpha,
            pvb_weight=beta,
            power=4.0,
        )
        grad_m = lg.grad_mask
        if tv_weight > 0.0:
            # [poonawala2007ilt]: optional TV smoothing to suppress isolated mask speckles.
            _, g_tv = nopc.ops.tv_loss_and_grad(mc)
            grad_m = grad_m + tv_weight * g_tv

        # [kingma2014adam]: bias-corrected Adam refinement step.
        latent = np.clip(latent - opt.step(grad_m * dm_dl), -4.0, 4.0)
        next_mc, _ = nopc.ops.sigmoid_mask(latent, steepness=mask_steepness)
        return next_mc

    res = nopc.run_ilt(
        clip,
        coopt_step,
        iterations=iterations,
        optical=optical,
        initial_mask=init_source,
        solver_config={"pixel_nm": pixel_nm, "resist_steepness": resist_steepness},
        objective=lambda m: m["l2_error_pixels"] + 0.5 * m["pvband_pixels"],
        name="Neural-ILT Co-Opt + WarmStart (Jiang et al. TCAD'22 / Yang et al. TCAD'20)",
        citations=NEURAL_ILT_GAN_OPC_CITATIONS,
    )
    res.total_runtime_ms += warm_ms
    return res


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

    res = run_neural_ilt_coopt(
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
        res.save_opc_review_layout(args.output_dir / "neural_ilt_coopt_review.oas")
        res.save_report_markdown(args.output_dir / "neural_ilt_coopt_report.md")


if __name__ == "__main__":
    main()
