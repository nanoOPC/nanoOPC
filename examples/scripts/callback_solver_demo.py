#!/usr/bin/env python3
"""Write an OPC and an ILT update rule, then inspect their results in OASIS."""

from __future__ import annotations

import argparse
from pathlib import Path

import nanoopc as nopc
import numpy as np


def epe_feedback(state):
    # One outward displacement in nm for each edge segment.
    return -0.65 * state.segment_epe_nm


def pixel_descent(state):
    return np.clip(state.mask - 0.3 * state.gradient, 0, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("out/python_algorithms"))
    args = parser.parse_args()
    target = Path(__file__).resolve().parents[1] / "layouts" / "canonical" / "l_corner.oas"

    opc = nopc.run_opc(target, epe_feedback, iterations=10)
    ilt = nopc.run_ilt(target, pixel_descent, iterations=20)
    for label, result, metric, unit in (
        ("opc", opc, "mean_abs_epe_nm", "nm"),
        ("ilt", ilt, "l2_error_pixels", "px"),
    ):
        before, after = result.metrics_before[metric], result.metrics_after[metric]
        path, _ = result.save_opc_review_layout(args.output_dir / f"{label}_review.oas")
        result.save_report_markdown(args.output_dir / f"{label}_report.md")
        print(f"{label.upper()} {metric}: {before:.2f} -> {after:.2f} {unit}")
        print(f"Review layout: {path}")


if __name__ == "__main__":
    main()
