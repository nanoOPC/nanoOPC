#!/usr/bin/env python3
"""Benchmark all 6 built-in paper-backed OPC & ILT solvers on canonical and SKY130 OASIS clips."""

from __future__ import annotations

from pathlib import Path

import nanoopc as nopc

SOLVERS = [
    "rule_opc",
    "mbopc_epe",
    "mbopc_intensity",
    "ilt_pixel",
    "ilt_mosaic",
    "ilt_levelset",
]


def run_benchmark(label: str, path: Path, layer: str, preset: str, pixel_nm: float, max_iters: int) -> None:
    clip = nopc.load_layout(path, layer=layer)
    print(f"\n### {label} (`{path.name}`, layer `{layer}`, preset `{preset}`, pixel `{pixel_nm} nm`)\n")
    print("| Solver | L2 Before (px) | L2 After (px) | PVBand After (nm²) | Mean |EPE| Before (nm) | Mean |EPE| After (nm) | Violations | Runtime (ms) |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for sid in SOLVERS:
        res = nopc.run_solver(
            clip,
            solver=sid,
            optical=preset,
            solver_config={"pixel_nm": pixel_nm, "max_iters": max_iters},
        )
        mb, ma = res.metrics_before, res.metrics_after
        print(
            f"| `{sid}` | {mb['l2_error_pixels']:.0f} | {ma['l2_error_pixels']:.0f} | "
            f"{ma['pvband_nm2']:.0f} | {mb['mean_abs_epe_nm']:.2f} | {ma['mean_abs_epe_nm']:.2f} | "
            f"{ma['epe_violations']}/{ma['total_meps']} | {res.total_runtime_ms:.1f} |"
        )


def main() -> None:
    root = Path(__file__).resolve().parents[1] / "layouts"
    run_benchmark("L-Corner", root / "canonical" / "l_corner.oas", "1/0", "arf_193_immersion", 6.0, 20)
    run_benchmark("M1 Benchmark Clip", root / "canonical" / "m1_benchmark.oas", "1/0", "arf_193_immersion", 8.0, 20)
    run_benchmark(
        "SKY130 Standard Cell Inverter",
        root / "sky130" / "sky130_fd_sc_hd__inv_1.oas",
        "67/20",
        "krf_248",
        16.0,
        16,
    )


if __name__ == "__main__":
    main()
