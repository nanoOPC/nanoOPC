"""Domain operations shared by the CLI and MCP adapters."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from nanoopc.layout import LayoutClip
from nanoopc.models import OpticalModel
from nanoopc.solvers import run_solver

BUILTIN_SOLVER_IDS = (
    "rule_opc",
    "mbopc_epe",
    "mbopc_intensity",
    "ilt_pixel",
    "ilt_mosaic",
    "ilt_levelset",
)


FRAGMENTATION_CHOICES = ("corner_aware", "diff_opc")
MEP_PLACEMENT_CHOICES = ("uniform_per_fragment", "fragment_midpoint", "baseline_max_epe")


def segmentation_options(
    fragmentation: str | None = None,
    mep_placement: str | None = None,
    max_segment_nm: float | None = None,
) -> dict[str, Any]:
    return {
        key: value
        for key, value in {
            "fragmentation": fragmentation,
            "mep_placement": mep_placement,
            "max_segment_len_nm": max_segment_nm,
        }.items()
        if value is not None
    }


def inspect_target(
    clip: LayoutClip, *, preset: str, pixel_nm: float, segmentation: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Measure how the unoptimized target geometry prints."""
    model = OpticalModel(clip.roi_tuple(), pixel_nm=pixel_nm, params=preset)
    seg, target = model.prepare_target(clip.target_polygons, segmentation)
    metrics, meps, _ = model.evaluate_mask(target, target, seg)
    points = seg["segmentation_points"]
    layer, datatype = clip.target_layer
    data = {
        "top_cell": clip.top_cell,
        "layer": f"{layer}/{datatype}",
        "roi_nm": clip.roi_nm,
        "counts": {
            "polygons": len(clip.target_polygons),
            "segments": len(seg["segments"]),
            "segmentation_points": len(points),
            "model_evaluation_points": len(meps),
        },
        "metrics_unoptimized": metrics,
        "segmentation_points": points,
        "model_evaluation_points": meps,
    }
    if segmentation:
        data["segmentation_config"] = segmentation
    return data


def compare_solvers(
    clip: LayoutClip,
    solver_ids: Iterable[str],
    *,
    preset: str,
    pixel_nm: float,
    max_iters: int,
    segmentation: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Run each solver on the same clip and settings, retaining the requested order."""
    config: dict[str, Any] = {"pixel_nm": pixel_nm, "max_iters": max_iters}
    if segmentation:
        config["segmentation"] = segmentation
    rows = []
    for solver_id in solver_ids:
        result = run_solver(clip, solver=solver_id, optical=preset, solver_config=config)
        before, after = result.metrics_before, result.metrics_after
        rows.append(
            {
                "solver": solver_id,
                "display_name": result.solver_metadata.display_name,
                "l2_before_px": before["l2_error_pixels"],
                "l2_after_px": after["l2_error_pixels"],
                "pvband_before_nm2": before["pvband_nm2"],
                "pvband_after_nm2": after["pvband_nm2"],
                "mean_epe_before_nm": before["mean_abs_epe_nm"],
                "mean_epe_after_nm": after["mean_abs_epe_nm"],
                "epe_violations_after": after["epe_violations"],
                "runtime_ms": result.total_runtime_ms,
                "improved": result.improved,
            }
        )
    return rows
