#!/usr/bin/env python3
"""Demonstrate a measured 10%-of-CD EPE limit on a stitched contact mask."""

from __future__ import annotations

import argparse
import json
from math import cos, sin, tau
from pathlib import Path
from typing import Any

import nanoopc as nopc
import numpy as np
from layouttk import Layout, PolygonBatch
from nanoopc.types import Polygon

CD_NM = 120
EPE_LIMIT_NM = 0.10 * CD_NM
BASELINE_MIN_NM = 0.20 * CD_NM
PITCH_NM = 228
VERIFY_PIXEL_NM = 2
VERIFY_SPACING_NM = 8
CELL = "CONTACT_EPE_DEMO"


def contact_polygons() -> list[Polygon]:
    """A 120 nm isolated contact and a 3 × 2 array, on a 1 nm DBU grid."""
    centers = [(0, 0)]
    centers.extend((340 + col * PITCH_NM, row * PITCH_NM) for col in range(3) for row in range(2))
    return [
        [
            (round(x + CD_NM / 2 * cos(i * tau / 24)), round(y + CD_NM / 2 * sin(i * tau / 24)))
            for i in range(24)
        ]
        for x, y in centers
    ]


def add_layer(layout: Layout, layer: tuple[int, int], name: str, polygons: list[Polygon]) -> None:
    number, datatype = layer
    layout.add_layer_name(name.replace(" ", "_"), (number, number), (datatype, datatype))
    PolygonBatch.from_numpy(*nopc.polygons_to_numpy(polygons)).add_to(layout, CELL, layer)


def marker(point: dict[str, Any]) -> Polygon:
    x, y = point["x_nm"], point["y_nm"]
    return [(x - 3, y), (x, y - 3), (x + 3, y), (x, y + 3)]


def in_seam(point: dict[str, Any], bounds: dict[str, float]) -> bool:
    return (
        bounds["min_x"] <= point["x_nm"] < bounds["max_x"]
        and bounds["min_y"] <= point["y_nm"] < bounds["max_y"]
    )


def run_demo(output_dir: Path) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    source_path = output_dir / "contact_target.oas"
    mask_path = output_dir / "contact_stitched.oas"
    review_path = output_dir / "contact_review.oas"

    target_layout = Layout(CELL, dbu_nm=1)
    target_layout.add_cell(CELL)
    contacts = contact_polygons()
    add_layer(target_layout, (1, 0), "Target contacts", contacts)
    target_layout.write(source_path)

    optical = nopc.optical_preset("arf_193_dry")
    tiled = nopc.run_tiled_solver(
        source_path, mask_path, solver="mbopc_intensity", optical=optical,
        solver_config={
            "pixel_nm": 4, "halo_nm": 260, "max_iters": 32, "epe_tolerance_nm": 3,
            "reference_cd_nm": CD_NM, "max_total_shift_nm": 60, "max_step_nm": 8,
            "min_space_nm": 30,
        },
        tiling={"tile_size_nm": 470, "overlap_nm": 200, "heal_nm": 32, "jobs": 2},
    )
    target_clip = nopc.load_layout(source_path)
    stitched = nopc.load_layout(mask_path).target_polygons

    # Verify the exported mask on a separate grid and denser, fixed target sites.
    verifier = nopc.OpticalModel(
        target_clip.roi_tuple(), pixel_nm=VERIFY_PIXEL_NM, halo_nm=280, params=optical,
    )
    segmentation, target = verifier.prepare_target(
        target_clip.target_polygons,
        {"max_segment_len_nm": 20, "corner_segment_len_nm": 20, "mep_spacing_nm": VERIFY_SPACING_NM},
        reference_cd_nm=CD_NM,
    )
    limits = {"reference_cd_nm": CD_NM, "epe_tolerance_nm": EPE_LIMIT_NM}
    before, before_sites, before_aerial = verifier.evaluate_mask(target, target, segmentation, **limits)
    corrected = np.asarray(verifier.rasterize(stitched) >= 0.5, dtype=np.float64)
    after, after_sites, after_aerial = verifier.evaluate_mask(corrected, target, segmentation, **limits)

    seams = tiled["tiling"]["seams"]
    repaired_seams = sum(seam["repaired"] for seam in seams)
    seam_sites = [m for m in after_sites if any(in_seam(m, s["bounds_nm"]) for s in seams)]
    missing_before = sum(m["printed_point_nm"] is None for m in before_sites)
    missing_after = sum(m["printed_point_nm"] is None for m in after_sites)
    max_after_corners = max(corner["max_abs_epe_nm"] for corner in after["corners"])
    passed = (
        before["mean_abs_epe_nm"] >= BASELINE_MIN_NM
        and missing_before == missing_after == 0
        and max_after_corners <= EPE_LIMIT_NM
        and bool(seam_sites)
        and repaired_seams > 0
    )

    review = Layout(CELL, dbu_nm=1)
    review.add_cell(CELL)
    threshold = optical["resist"]["threshold"]
    add_layer(review, (1, 0), "Stitched OPC mask", stitched)
    add_layer(review, (900, 0), "Nominal print before OPC", verifier.extract_contours(before_aerial, threshold))
    add_layer(review, (900, 1), "Nominal print after OPC", verifier.extract_contours(after_aerial, threshold))
    add_layer(review, (900, 2), "Original target", target_clip.target_polygons)
    add_layer(review, (900, 3), "Verification segmentation", [marker(m) for m in segmentation["segmentation_points"]])
    add_layer(review, (900, 4), "Fixed verification sites", [marker(m) for m in after_sites])
    review.write(review_path)

    report = {
        "passed": passed,
        "target_cd_nm": CD_NM,
        "target_contact_count": len(contacts),
        "array_pitch_nm": PITCH_NM,
        "baseline_min_mean_abs_epe_nm": BASELINE_MIN_NM,
        "epe_limit_nm": EPE_LIMIT_NM,
        "verification_grid": verifier.grid,
        "verification_site_spacing_nm": VERIFY_SPACING_NM,
        "repaired_seams": repaired_seams,
        "seam_site_count": len(seam_sites),
        "seam_site_max_abs_epe_nm": max((abs(m["signed_epe_nm"]) for m in seam_sites), default=None),
        "before": {**before, "missing_crossings": missing_before},
        "after": {**after, "missing_crossings": missing_after},
        "nominal_sites_before": before_sites,
        "nominal_sites_after": after_sites,
        "tiled_solve": tiled,
        "layouts": {"target": source_path.name, "mask": mask_path.name, "review": review_path.name},
    }
    (output_dir / "contact_epe.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("out/epe_demo"))
    args = parser.parse_args()
    report = run_demo(args.output_dir)
    before, after = report["before"], report["after"]
    for label, key in [("Mean", "mean_abs_epe_nm"), ("P95", "p95_abs_epe_nm"), ("Max", "max_abs_epe_nm")]:
        print(f"{label:<4} |EPE| {before[key]:6.2f} -> {after[key]:5.2f} nm")
    print(f"Limit {report['epe_limit_nm']:.2f} nm on CD {CD_NM} nm. Sites {after['total_meps']}.")
    print(f"Retained {report['repaired_seams']} seam repairs across {report['seam_site_count']} seam sites.")
    print(f"Report and OASIS layouts in {args.output_dir}")
    if not report["passed"]:
        raise SystemExit("EPE demo failed its acceptance checks.")


if __name__ == "__main__":
    main()
