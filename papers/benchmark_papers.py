#!/usr/bin/env python3
"""Benchmark all eight reproduced OPC/ILT papers against built-in Rust solvers."""

from __future__ import annotations

import argparse
from pathlib import Path

import nanoopc as nopc
from reproduce_a2ilt import run_a2ilt
from reproduce_ctm_sraf import run_ctm_sraf
from reproduce_curvyilt import run_curvyilt
from reproduce_diffopc import run_diffopc
from reproduce_gpu_levelset import run_gpu_levelset
from reproduce_multilevel_ilt import run_multilevel_ilt
from reproduce_neural_ilt_coopt import run_neural_ilt_coopt
from reproduce_second_order_ilt import run_second_order_ilt


def _run_suite(
    label_header: str,
    clip: nopc.LayoutClip,
    optical: str | dict[str, object],
    pixel_nm: float,
    solver_extra: dict[str, object] | None = None,
) -> None:
    print(f"\n=== {label_header} ===")
    header = (
        f"{'Method':<34} | {'L2 (px)':>11} | {'PVB (nm2)':>10} | "
        f"{'EPE (nm)':>8} | {'EPEV':>6} | {'MSA (nm2)':>9} | {'#Shots':>6} | {'Time':>7}"
    )
    print(header)
    print("-" * len(header))

    cfg_base = {"pixel_nm": pixel_nm, **(solver_extra or {})}
    runs: list[tuple[str, nopc.RunResult]] = [
        ("builtin: mbopc_intensity", nopc.run_solver(clip, solver="mbopc_intensity", optical=optical, solver_config=cfg_base)),
        ("builtin: ilt_mosaic", nopc.run_solver(clip, solver="ilt_mosaic", optical=optical, solver_config=cfg_base)),
        ("builtin: ilt_levelset", nopc.run_solver(clip, solver="ilt_levelset", optical=optical, solver_config=cfg_base)),
        ("paper: DiffOPC (ICCAD'24)", run_diffopc(clip, optical=optical, pixel_nm=pixel_nm)),
        ("paper: CurvyILT (ISPD'25)", run_curvyilt(clip, optical=optical, pixel_nm=pixel_nm)),
        ("paper: A2-ILT (DAC'22)", run_a2ilt(clip, optical=optical, pixel_nm=pixel_nm)),
        (
            "paper: Multi-Level ILT (DAC'23)",
            run_multilevel_ilt(clip, optical=optical, fine_pixel_nm=pixel_nm, coarse_pixel_nm=2.0 * pixel_nm),
        ),
        ("paper: GPU-LevelSet (TCAD'23)", run_gpu_levelset(clip, optical=optical, pixel_nm=pixel_nm)),
        ("paper: CTM-SRAF (TCAD'23)", run_ctm_sraf(clip, optical=optical, pixel_nm=pixel_nm).result),
        ("paper: 2nd-Order ILT (DATE'26)", run_second_order_ilt(clip, optical=optical, pixel_nm=pixel_nm)),
        ("paper: Neural-ILT CoOpt (TCAD'22)", run_neural_ilt_coopt(clip, optical=optical, pixel_nm=pixel_nm)),
    ]

    for label, res in runs:
        mb, ma = res.metrics_before, res.metrics_after
        cplx = res.mask_complexity()
        l2_str = f"{mb['l2_error_pixels']:.0f}->{ma['l2_error_pixels']:.0f}"
        epev_str = f"{ma['epe_violations']}/{ma['total_meps']}"
        print(
            f"{label:<34} | {l2_str:>11} | {ma['pvband_nm2']:>10.0f} | "
            f"{ma['mean_abs_epe_nm']:>8.2f} | {epev_str:>6} | "
            f"{cplx['min_shape_area_nm2']:>9.0f} | {cplx['shot_count']:>6d} | {res.total_runtime_ms:>5.0f}ms"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--templates",
        nargs="+",
        default=None,
        help="Paired template IDs from nanoopc.list_templates() (e.g. iccad13_m1_193i via_array_193i_quasar)",
    )
    parser.add_argument(
        "--layouts",
        nargs="+",
        default=["l_corner.oas", "m1_benchmark.oas"],
        help="Canonical layout filenames under examples/layouts/canonical/ (used when --templates is omitted)",
    )
    parser.add_argument("--preset", default="arf_193_immersion")
    parser.add_argument("--pixel-nm", type=float, default=6.0)
    args = parser.parse_args()

    if args.templates:
        for tpl_id in args.templates:
            tpl = nopc.load_template(tpl_id)
            _run_suite(
                f"template:{tpl.id} ({tpl.node_label}, pixel={tpl.pixel_nm:g} nm)",
                tpl.load_clip(),
                tpl.optical_config(),
                tpl.pixel_nm,
                tpl.solver_config(),
            )
        return

    canonical_dir = Path(__file__).resolve().parents[1] / "examples" / "layouts" / "canonical"
    for name in args.layouts:
        path = canonical_dir / name
        clip = nopc.load_layout(path, layer="1/0")
        _run_suite(f"{name} ({args.preset}, pixel={args.pixel_nm:g} nm)", clip, args.preset, args.pixel_nm)


if __name__ == "__main__":
    main()
