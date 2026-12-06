from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

import numpy as np

from nanoopc import _core
from nanoopc.layout import LayoutClip
from nanoopc.models import OpticalModel, optical_preset
from nanoopc.types import FloatArray2D, PaperCitation, Polygon, RunResult, SolverMetadata

ProgressCallback = Callable[[dict[str, Any], int], bool | None]


def list_citations() -> list[PaperCitation]:
    return [PaperCitation.from_dict(d) for d in json.loads(_core.list_citations_json())]


def export_bibtex(keys: list[str] | None = None) -> str:
    return str(_core.export_bibtex_str(keys))


def default_solver_config(solver_id: str = "mbopc_epe") -> dict[str, Any]:
    if solver_id in _CUSTOM_SOLVERS:
        cfg = json.loads(_core.default_solver_config_json("ilt_pixel"))
        cfg["solver"] = solver_id
        return cfg
    return json.loads(_core.default_solver_config_json(solver_id))


def segment_polygons(
    polygons: list[Polygon], config: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Segment polygons geometrically. Use OpticalModel.prepare_target for baseline_max_epe."""
    return json.loads(
        _core.segment_polygons_json(polygons, json.dumps(config) if config is not None else None)
    )


def reconstruct_polygons(
    segmentation: dict[str, Any], shifts_nm: list[float], grid_snap_nm: float = 1.0
) -> list[Polygon]:
    return list(_core.reconstruct_polygons(json.dumps(segmentation), shifts_nm, float(grid_snap_nm)))


def check_mask_rules(
    polygons: list[Polygon],
    *,
    min_width_nm: float = 28.0,
    min_space_nm: float = 28.0,
    target_polygon_count: int | None = None,
) -> dict[str, Any]:
    """Run Rust integer-DBU Mask Rule Checking (min width, min space, topology) on mask polygons."""
    expected_count = len(polygons) if target_polygon_count is None else int(target_polygon_count)
    return json.loads(
        _core.check_mask_rules_json(
            polygons, float(min_width_nm), float(min_space_nm), expected_count
        )
    )


class BaseSolver(ABC):
    """Base class for user-defined Python OPC or ILT solvers.

    Register any subclass via `@nanoopc.register_solver("my_solver")` to make it available
    in the Python process that imports the decorated class.
    """

    solver_id: str = "custom_solver"
    display_name: str = "Custom Python Solver"
    category: str = "custom"
    summary_en: str = "User-defined Python computational lithography solver."
    summary_zh: str = "用户自定义 Python 计算光刻求解器。"
    formulation: str = "Custom Python optimization loop backed by Rust SOCS forward/adjoint."
    citations: list[PaperCitation] = []

    def metadata(self) -> SolverMetadata:
        return SolverMetadata(
            id=self.solver_id,
            display_name=self.display_name,
            category=self.category,
            summary_en=self.summary_en,
            summary_zh=self.summary_zh,
            formulation=self.formulation,
            citations=list(self.citations),
            is_builtin=False,
        )

    @abstractmethod
    def solve_mask(
        self,
        *,
        target_polygons: list[Polygon],
        target_binary: FloatArray2D,
        segmentation: dict[str, Any],
        model: OpticalModel,
        config: dict[str, Any],
        progress_cb: ProgressCallback | None = None,
    ) -> tuple[FloatArray2D, list[Polygon] | None, list[dict[str, Any]]]:
        """Return `(optimized_mask_continuous, optional_polygons, history_records)`."""


_CUSTOM_SOLVERS: dict[str, type[BaseSolver]] = {}


def register_solver(solver_id: str) -> Callable[[type[BaseSolver]], type[BaseSolver]]:
    """Class decorator registering a custom Python `BaseSolver` subclass."""

    def decorator(cls: type[BaseSolver]) -> type[BaseSolver]:
        cls.solver_id = solver_id
        _CUSTOM_SOLVERS[solver_id] = cls
        return cls

    return decorator


def list_solvers() -> list[SolverMetadata]:
    """List all built-in Rust paper-backed solvers plus any registered custom Python solvers."""
    builtins = [
        SolverMetadata.from_dict(d, is_builtin=True)
        for d in json.loads(_core.list_solvers_json())
    ]
    customs = [cls().metadata() for cls in _CUSTOM_SOLVERS.values()]
    return builtins + customs


def run_solver(
    source: LayoutClip | list[Polygon],
    *,
    solver: str = "mbopc_epe",
    optical: dict[str, Any] | str | None = None,
    solver_config: dict[str, Any] | None = None,
    roi: tuple[float, float, float, float] | None = None,
    progress_cb: ProgressCallback | None = None,
) -> RunResult:
    """Run any built-in Rust OPC/ILT solver or registered custom Python solver."""
    inputs = _SolverInput(source, roi)
    opt_dict = _resolve_optics(optical)
    cfg = default_solver_config(solver)
    cfg.update(solver_config or {})
    cfg["solver"] = solver

    if solver in _CUSTOM_SOLVERS:
        plugin = _CUSTOM_SOLVERS[solver]()

        def solve(problem: _PythonProblem, _baseline: _Evaluation) -> _PythonSolution:
            mask, polygons, history = plugin.solve_mask(
                target_polygons=deepcopy(inputs.polygons),
                target_binary=problem.target.copy(),
                segmentation=deepcopy(problem.segmentation),
                model=problem.model,
                config=cfg,
                progress_cb=progress_cb,
            )
            mask = np.asarray(mask, dtype=np.float64)
            if polygons is None:
                polygons = problem.model.extract_contours(mask, 0.5, float(cfg["simplify_tol_nm"]))
            return _PythonSolution(mask, polygons, history, max(0, len(history) - 1))

        return _run_python_solver(inputs, opt_dict, cfg, plugin.metadata, solve)

    def _wrapped_cb(rec_json: str, total: int) -> bool:
        if progress_cb is None:
            return True
        res = progress_cb(json.loads(rec_json), int(total))
        return True if res is None else bool(res)

    native = _core.run_solver_native(
        inputs.polygons,
        json.dumps(opt_dict),
        json.dumps(cfg),
        inputs.roi,
        _wrapped_cb if progress_cb is not None else None,
    )
    return RunResult.from_native(native, **inputs.layout_metadata)


def _resolve_optics(optical: dict[str, Any] | str | None) -> dict[str, Any]:
    if optical is None:
        return optical_preset("arf_193_immersion")
    if isinstance(optical, str):
        return optical_preset(optical)
    return dict(optical)


class _SolverInput:
    def __init__(
        self, source: LayoutClip | list[Polygon], roi: tuple[float, float, float, float] | None
    ) -> None:
        if isinstance(source, LayoutClip):
            self.polygons = source.target_polygons
            self.roi = roi or source.roi_tuple()
            self.dbu_nm = source.dbu_nm
            self.layout_metadata: dict[str, Any] = {
                "source_path": source.source_path,
                "top_cell": source.top_cell,
                "target_layer": source.target_layer,
                "dbu_nm": source.dbu_nm,
                "context_layers": source.context_layers,
            }
        else:
            self.polygons = source
            self.roi = roi
            self.dbu_nm = 1.0
            self.layout_metadata = {}


@dataclass
class _Evaluation:
    metrics: dict[str, Any]
    meps: list[dict[str, Any]]
    intensity: FloatArray2D


@dataclass
class _PythonProblem:
    model: OpticalModel
    segmentation: dict[str, Any]
    target: FloatArray2D
    config: dict[str, Any]
    dbu_nm: float

    @property
    def target_polygons(self) -> list[Polygon]:
        return [[(x, y) for x, y in polygon["points"]] for polygon in self.segmentation["polygons"]]

    def check_mask_rules(self, polygons: list[Polygon]) -> dict[str, Any]:
        return json.loads(_core.check_mask_rules_json(
            polygons, float(self.config["min_width_nm"]), float(self.config["min_space_nm"]),
            len(self.segmentation["polygons"]),
        ))

    def evaluate(self, binary_mask: FloatArray2D) -> _Evaluation:
        return _Evaluation(*self.model.evaluate_mask(
            binary_mask, self.target, self.segmentation,
            epe_tolerance_nm=float(self.config["epe_tolerance_nm"]),
            reference_cd_nm=float(self.config["reference_cd_nm"]),
        ))


@dataclass
class _PythonSolution:
    mask: FloatArray2D
    polygons: list[Polygon]
    history: list[dict[str, Any]]
    best_iteration: int
    stop_reason: str = "completed_custom_python_solver"
    evaluation: _Evaluation | None = None
    edge_biases_nm: list[float] | None = None
    initial_evaluation: _Evaluation | None = None
    mrc_report: dict[str, Any] | None = None


def _run_python_solver(
    inputs: _SolverInput,
    opt_dict: dict[str, Any],
    cfg: dict[str, Any],
    metadata: Callable[[], SolverMetadata],
    solve: Callable[[_PythonProblem, _Evaluation], _PythonSolution],
) -> RunResult:
    t0 = time.perf_counter()
    polygons = inputs.polygons
    if not any(len(polygon) for polygon in polygons):
        raise ValueError("The target layout has no polygons to optimize.")
    roi = inputs.roi
    if roi is None:
        xs, ys = zip(*(point for polygon in polygons for point in polygon), strict=True)
        roi = (min(xs), min(ys), max(xs), max(ys))
    model = OpticalModel(roi, pixel_nm=float(cfg["pixel_nm"]), halo_nm=float(cfg["halo_nm"]), params=opt_dict)
    seg, target_binary = model.prepare_target(
        polygons, cfg.get("segmentation"), reference_cd_nm=float(cfg["reference_cd_nm"])
    )
    problem = _PythonProblem(model, seg, target_binary, cfg, inputs.dbu_nm)
    baseline = problem.evaluate(target_binary)
    solution = solve(problem, baseline)
    baseline = solution.initial_evaluation or baseline
    th = model.nominal_threshold
    nom_before = model.extract_contours(baseline.intensity, th, 1.5)
    opt_cont, opt_polys = solution.mask, solution.polygons
    opt_bin = (opt_cont >= 0.5).astype(np.float64)
    final = solution.evaluation or problem.evaluate(opt_bin)
    if solution.edge_biases_nm is not None:
        for segment, bias in zip(seg["segments"], solution.edge_biases_nm, strict=True):
            segment["cumulative_shift_nm"] = bias
    metrics_before, metrics_after = baseline.metrics, final.metrics
    aerial_before, aerial_after = baseline.intensity, final.intensity
    corners_after = [aerial_after]
    n_corners = len(metrics_after["corners"])
    for ci in range(1, n_corners):
        corners_after.append(model.simulate(opt_bin, corner_idx=ci))
    nom_after = model.extract_contours(aerial_after, th, 1.5)
    outer_after = model.extract_contours(corners_after[1], th, 1.5) if len(corners_after) > 1 else nom_after
    inner_after = model.extract_contours(corners_after[2], th, 1.5) if len(corners_after) > 2 else nom_after

    improved = (
        metrics_after["mean_abs_epe_nm"] < metrics_before["mean_abs_epe_nm"]
        or metrics_after["l2_error_pixels"] < metrics_before["l2_error_pixels"]
    )
    return RunResult(
        solver_metadata=metadata(),
        optical_params=opt_dict,
        solver_config=cfg,
        grid=model.grid,
        roi_nm={"min_x": roi[0], "min_y": roi[1], "max_x": roi[2], "max_y": roi[3]},
        socs_summary=model.socs_summary(0),
        segmentation=seg,
        original_polygons=polygons,
        optimized_polygons=opt_polys,
        nominal_contour_before=nom_before,
        nominal_contour_after=nom_after,
        outer_contour_after=outer_after,
        inner_contour_after=inner_after,
        target_raster=target_binary,
        optimized_mask_continuous=opt_cont,
        optimized_mask_binary=opt_bin,
        aerial_before=aerial_before,
        aerial_after=aerial_after,
        aerial_corners_after=corners_after,
        meps_before=baseline.meps,
        meps_after=final.meps,
        metrics_before=metrics_before,
        metrics_after=metrics_after,
        mrc_report=solution.mrc_report or problem.check_mask_rules(opt_polys),
        history=solution.history,
        best_iteration=solution.best_iteration,
        total_runtime_ms=(time.perf_counter() - t0) * 1000.0,
        improved=improved,
        stop_reason=solution.stop_reason,
        **inputs.layout_metadata,
    )
