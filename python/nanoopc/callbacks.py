"""Write one update function for edge OPC or pixel ILT."""

from __future__ import annotations

import time
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from functools import cached_property
from operator import index
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from nanoopc.layout import LayoutClip, load_layout
from nanoopc.models import OpticalModel
from nanoopc.solvers import (
    ProgressCallback,
    _Evaluation,
    _PythonProblem,
    _PythonSolution,
    _resolve_optics,
    _run_python_solver,
    _SolverInput,
    default_solver_config,
    reconstruct_polygons,
)
from nanoopc.types import FloatArray2D, Polygon, RunResult, SolverMetadata

LayoutInput = str | Path | LayoutClip | list[Polygon]
Objective = Callable[[dict[str, Any]], float]
PolygonSnapshot = tuple[tuple[tuple[float, float], ...], ...]


def _read_only(array: NDArray) -> NDArray:
    view = array.view()
    view.setflags(write=False)
    return view


@dataclass(frozen=True)
class Segment:
    """One target edge fragment in layout coordinates with an outward unit normal."""

    id: int
    polygon_id: int
    start_nm: tuple[float, float]
    end_nm: tuple[float, float]
    normal: tuple[float, float]
    length_nm: float
    tag: str


@dataclass(frozen=True)
class _Iteration:
    iteration: int
    model: OpticalModel
    target: FloatArray2D
    mask: FloatArray2D
    metrics: dict[str, Any]


@dataclass(frozen=True)
class EdgeIteration(_Iteration):
    """Current OPC measurements, indexed by fixed target segment and evaluation site."""

    intensity: FloatArray2D
    segments: tuple[Segment, ...]
    bias_nm: NDArray[np.float64]
    meps: tuple[dict[str, Any], ...]
    target_polygons: PolygonSnapshot
    mask_polygons: PolygonSnapshot
    mrc_report: dict[str, Any]

    @cached_property
    def mep_has_crossing(self) -> NDArray[np.bool_]:
        """Which sites found a printed contour crossing along the target normal."""
        return _read_only(np.array(
            [site["printed_point_nm"] is not None for site in self.meps], dtype=np.bool_,
        ))

    @cached_property
    def mep_segment_ids(self) -> NDArray[np.intp]:
        return _read_only(np.array([site["segment_id"] for site in self.meps], dtype=np.intp))

    @cached_property
    def mep_intensity(self) -> NDArray[np.float64]:
        return _read_only(np.array([site["aerial_intensity"] for site in self.meps]))

    @cached_property
    def mep_threshold(self) -> NDArray[np.float64]:
        return _read_only(np.array([site["threshold"] for site in self.meps]))

    @cached_property
    def mep_slope(self) -> NDArray[np.float64]:
        """Signed normal intensity slope per nm at the fixed evaluation sites."""
        return _read_only(np.array([site["intensity_slope"] for site in self.meps]))

    @cached_property
    def mep_epe_nm(self) -> NDArray[np.float64]:
        return _read_only(np.array([site["signed_epe_nm"] for site in self.meps]))

    def segment_mean(self, values: ArrayLike) -> NDArray[np.float64]:
        """Average one scalar per measurement site into one value per segment."""
        shape = self.mep_segment_ids.shape
        data = _update_array(values, shape, "segment_mean requires one value per evaluation site")
        counts = np.bincount(self.mep_segment_ids, minlength=len(self.segments))
        totals = np.bincount(self.mep_segment_ids, weights=data, minlength=len(self.segments))
        return totals / np.maximum(counts, 1)

    @cached_property
    def segment_epe_nm(self) -> NDArray[np.float64]:
        """Mean signed EPE for each segment in nm."""
        return _read_only(self.segment_mean(self.mep_epe_nm))


@dataclass(frozen=True)
class PixelIteration(_Iteration):
    """Current ILT mask and lazily computed optical fields on the simulation grid."""

    _resist_steepness: float

    @cached_property
    def intensity(self) -> FloatArray2D:
        """Nominal aerial intensity of the continuous mask."""
        return _read_only(self.model.simulate(self.mask))

    @cached_property
    def _resist(self) -> tuple[FloatArray2D, FloatArray2D]:
        return self.model.resist_response(self.intensity, steepness=self._resist_steepness)

    @property
    def resist_image(self) -> FloatArray2D:
        return _read_only(self._resist[0])

    @property
    def resist_derivative(self) -> FloatArray2D:
        """Derivative of the differentiable print with respect to aerial intensity."""
        return _read_only(self._resist[1])

    @cached_property
    def gradient(self) -> FloatArray2D:
        """Mask gradient of half the summed squared nominal print error."""
        gradient = (self.resist_image - self.target) * self.resist_derivative
        return _read_only(self.model.adjoint(self.mask, gradient))


@dataclass
class _Candidate:
    mask: FloatArray2D
    polygons: list[Polygon] | None = None
    bias_nm: NDArray[np.float64] | None = None
    mrc_report: dict[str, Any] | None = None


@dataclass
class _Step:
    candidate: _Candidate
    scale: float | None = None
    stop_reason: str | None = None


def _update_array(value: ArrayLike, shape: tuple[int, ...], description: str) -> NDArray[np.float64]:
    try:
        # Own a snapshot even when the callback reuses its output buffer.
        data = np.array(value, dtype=np.float64, copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{description}, as a numeric array with shape {shape}.") from exc
    if data.shape != shape or not np.isfinite(data).all():
        raise ValueError(f"{description}, with finite values and shape {shape}.")
    return data


def run_opc(
    source: LayoutInput,
    update: Callable[[EdgeIteration], ArrayLike | None] | None = None,
    *,
    iterations: int | None = None,
    optical: str | dict[str, Any] | None = None,
    solver_config: dict[str, Any] | None = None,
    objective: Objective | None = None,
    keep_best: bool = True,
    progress_cb: ProgressCallback | None = None,
    initial_bias_nm: float | ArrayLike = 0.0,
    epe_tolerance_nm: float | None = None,
    stop_on_tolerance: bool = True,
    enforce_mrc: bool = True,
) -> RunResult:
    """Run model-based OPC on fixed target edges and MEPs.

    Return one outward displacement increment in nm per segment, or None to stop.
    Without an update function, use damped signed-EPE feedback. The SDK limits
    motion, rebuilds the mask, and backs off steps that fail mask rule checks.
    `initial_bias_nm` is a scalar or one offset per target segment. With the default
    stopping policy, all nominal MEPs must find a contour within `epe_tolerance_nm`.
    """
    options = dict(solver_config or {})
    if epe_tolerance_nm is not None:
        options["epe_tolerance_nm"] = epe_tolerance_nm
    options.update(stop_on_tolerance=stop_on_tolerance, enforce_mrc=enforce_mrc)
    def solve(problem: _PythonProblem, baseline: _Evaluation) -> _PythonSolution:
        segments = tuple(
            Segment(
                seg["id"], seg["polygon_id"], tuple(seg["start"]), tuple(seg["end"]),
                tuple(seg["outward_normal"]), seg["length_nm"], seg["tag"],
            )
            for seg in problem.segmentation["segments"]
        )
        cfg = problem.config
        limit = _nonnegative_number(cfg["max_total_shift_nm"], "max_total_shift_nm")
        max_step = _nonnegative_number(cfg["max_step_nm"], "max_step_nm")
        tolerance = _nonnegative_number(cfg["epe_tolerance_nm"], "epe_tolerance_nm")
        damping = _nonnegative_number(cfg["damping"], "damping")
        target = problem.target_polygons
        target_geometry = tuple(tuple(polygon) for polygon in target)

        def geometry_for(bias: NDArray[np.float64]) -> list[Polygon]:
            if not bias.any():
                return target
            return reconstruct_polygons(problem.segmentation, bias.tolist(), cfg["grid_snap_nm"])

        raw_bias = np.asarray(initial_bias_nm)
        if raw_bias.ndim == 0:
            raw_bias = np.full(len(segments), raw_bias.item())
        starting_bias = _update_array(raw_bias, (len(segments),), "initial_bias_nm must specify a bias per segment")
        if np.any(np.abs(starting_bias) > limit):
            raise ValueError("initial_bias_nm exceeds max_total_shift_nm.")
        cfg["initial_bias_nm"] = starting_bias.tolist()
        original = geometry_for(starting_bias)
        initial = _Candidate(
            problem.model.rasterize(original) if starting_bias.any() else problem.target,
            original, starting_bias, problem.check_mask_rules(original),
        )
        starting_evaluation = problem.evaluate(_binary(initial.mask)) if starting_bias.any() else baseline

        def advance(it: int, current: _Candidate, measured: _Evaluation) -> _Step | None:
            bias, polygons, mrc = current.bias_nm, current.polygons, current.mrc_report
            assert bias is not None and polygons is not None and mrc is not None
            state = EdgeIteration(
                iteration=it, model=problem.model, target=_read_only(problem.target),
                mask=_read_only(current.mask), metrics=deepcopy(measured.metrics),
                intensity=_read_only(measured.intensity), segments=segments,
                bias_nm=_read_only(bias), meps=tuple(deepcopy(measured.meps)),
                target_polygons=target_geometry,
                mask_polygons=tuple(tuple(polygon) for polygon in polygons),
                mrc_report=dict(mrc),
            )
            delta = update(state) if update is not None else damping * _epe_feedback(state)
            if delta is None:
                return None
            requested = _update_array(
                delta, bias.shape, "OPC update must return one bias increment in nm per segment",
            )
            proposed = np.clip(bias + np.clip(requested, -max_step, max_step), -limit, limit)
            if np.array_equal(proposed, bias):
                return _Step(current, scale=0.0)
            for scale in (1.0, 0.5, 0.25, 0.125):
                trial_bias = bias + scale * (proposed - bias)
                try:
                    trial_polygons = geometry_for(trial_bias)
                except ValueError:
                    continue
                if not trial_polygons:
                    continue
                trial_mrc = problem.check_mask_rules(trial_polygons)
                if not enforce_mrc or trial_mrc["passed"]:
                    return _Step(
                        _Candidate(
                            problem.model.rasterize(trial_polygons),
                            trial_polygons, trial_bias, trial_mrc,
                        ),
                        scale=scale,
                    )
            return _Step(current, scale=0.0, stop_reason="no_legal_edge_move")

        def converged(candidate: _Candidate, measured: _Evaluation) -> bool:
            assert candidate.mrc_report is not None
            return (
                stop_on_tolerance
                and (not enforce_mrc or candidate.mrc_report["passed"])
                and bool(measured.meps)
                and measured.metrics["max_abs_epe_nm"] <= tolerance
                and all(site["printed_point_nm"] is not None for site in measured.meps)
            )

        score = objective if objective is not None else lambda metrics: metrics["mean_abs_epe_nm"]
        return _iterate(
            problem, starting_evaluation, initial, advance, score, keep_best, progress_cb,
            converged=converged, enforce_mrc=enforce_mrc,
        )

    feedback = _epe_feedback if update is None else update
    return _run_callback(source, feedback, "mbopc_epe", solve, iterations, optical, options)


def _nonnegative_number(value: Any, name: str) -> float:
    number = float(value)
    if not np.isfinite(number) or number < 0:
        raise ValueError(f"{name} must be finite and nonnegative.")
    return number


def _epe_feedback(state: EdgeIteration) -> NDArray[np.float64]:
    return -state.segment_epe_nm


def _binary(mask: FloatArray2D) -> FloatArray2D:
    return (mask >= 0.5).astype(np.float64)


def run_ilt(
    source: LayoutInput,
    update: Callable[[PixelIteration], ArrayLike | None],
    *,
    iterations: int | None = None,
    optical: str | dict[str, Any] | None = None,
    solver_config: dict[str, Any] | None = None,
    objective: Objective | None = None,
    keep_best: bool = True,
    progress_cb: ProgressCallback | None = None,
) -> RunResult:
    """Run pixel ILT. Return the next mask in [0, 1] or None to stop.

    The starting mask is the rasterized target. By default, the run returns the
    iterate with minimum nominal binary pattern error, including baseline.
    """
    def solve(problem: _PythonProblem, baseline: _Evaluation) -> _PythonSolution:
        initial = _Candidate(problem.target, problem.target_polygons)

        def advance(it: int, current: _Candidate, measured: _Evaluation) -> _Step | None:
            state = PixelIteration(
                it, problem.model, _read_only(problem.target), _read_only(current.mask),
                deepcopy(measured.metrics), problem.config["resist_steepness"],
            )
            proposed = update(state)
            if proposed is None:
                return None
            mask = _update_array(proposed, problem.model.shape, "ILT update must return the next pixel mask")
            if np.any((mask < 0) | (mask > 1)):
                raise ValueError("ILT mask values must lie in [0, 1]. Use np.clip(mask, 0, 1).")
            return _Step(_Candidate(mask))

        score = objective if objective is not None else lambda metrics: metrics["l2_error_pixels"]
        return _iterate(problem, baseline, initial, advance, score, keep_best, progress_cb)

    return _run_callback(source, update, "ilt_pixel", solve, iterations, optical, solver_config)


def _run_callback(
    source: LayoutInput,
    update: Callable,
    defaults: str,
    solve: Callable[[_PythonProblem, _Evaluation], _PythonSolution],
    iterations: int | None,
    optical: str | dict[str, Any] | None,
    solver_config: dict[str, Any] | None,
) -> RunResult:
    if not callable(update):
        raise TypeError("Pass an update function that accepts one iteration state.")
    clip = load_layout(source) if isinstance(source, (str, Path)) else source
    inputs = _SolverInput(clip, None)
    cfg = default_solver_config(defaults)
    cfg.update(solver_config or {})
    count = cfg["max_iters"] if iterations is None else iterations
    try:
        total = index(count)
    except TypeError as exc:
        raise ValueError("iterations must be a nonnegative integer.") from exc
    if isinstance(count, bool) or total < 0:
        raise ValueError("iterations must be a nonnegative integer.")
    cfg["max_iters"] = total
    edge = defaults == "mbopc_epe"
    if edge and isinstance(clip, LayoutClip) and "grid_snap_nm" not in (solver_config or {}):
        cfg["grid_snap_nm"] = clip.dbu_nm
    kind = "OPC" if edge else "ILT"
    cfg["solver"] = "python_opc" if edge else "python_ilt"
    name = getattr(update, "__name__", type(update).__name__)
    metadata = SolverMetadata(
        id=cfg["solver"], display_name=name,
        category="edge_mbopc" if edge else "pixel_ilt",
        summary_en=f"Python {kind} update callback.", summary_zh=f"Python {kind} 更新函数。",
        formulation=name, citations=[], is_builtin=False,
    )
    return _run_python_solver(inputs, _resolve_optics(optical), cfg, lambda: metadata, solve)


def _iterate(
    problem: _PythonProblem,
    baseline: _Evaluation,
    initial: _Candidate,
    advance: Callable[[int, _Candidate, _Evaluation], _Step | None],
    objective: Objective,
    keep_best: bool,
    progress_cb: ProgressCallback | None,
    *,
    converged: Callable[[_Candidate, _Evaluation], bool] | None = None,
    enforce_mrc: bool = False,
) -> _PythonSolution:
    def score(measured: _Evaluation) -> float:
        value = float(objective(deepcopy(measured.metrics)))
        if not np.isfinite(value):
            raise ValueError("objective must return a finite score.")
        return value

    total = problem.config["max_iters"]
    current = selected = initial
    measured = selected_evaluation = baseline
    best = score(baseline)
    selected_iteration = 0
    history: list[dict[str, Any]] = []
    stop_reason = "reached_max_iters"
    for iteration in range(total + 1):
        started = time.perf_counter()
        step = _Step(current)
        if iteration:
            proposed = advance(iteration - 1, current, measured)
            if proposed is None:
                stop_reason = "stopped_by_update"
                break
            step = proposed
            if step.candidate is not current:
                current = step.candidate
                measured = problem.evaluate(_binary(current.mask))
        value = score(measured) if iteration else best
        reached_goal = step.stop_reason is None and converged is not None and converged(current, measured)
        first_legal_mask = (
            enforce_mrc
            and current.mrc_report is not None and current.mrc_report["passed"]
            and selected.mrc_report is not None and not selected.mrc_report["passed"]
        )
        accepted = iteration == 0 or (
            step.stop_reason is None and (reached_goal or first_legal_mask or not keep_best or value < best)
        )
        if accepted:
            selected, selected_evaluation = current, measured
            selected_iteration, best = iteration, value
        record = {
            **measured.metrics,
            "iteration": iteration, "objective": value, "accepted": accepted,
            "elapsed_ms": (time.perf_counter() - started) * 1000,
            "note": "initial baseline" if iteration == 0 else step.stop_reason or "",
        }
        if current.mrc_report is not None:
            record["mrc_passed"] = current.mrc_report["passed"]
            record["step_scale"] = step.scale
        history.append(record)
        if progress_cb is not None:
            response = progress_cb(deepcopy(record), total)
            if response is not None and not response:
                stop_reason = "cancelled"
                break
        if step.stop_reason is not None:
            stop_reason = step.stop_reason
            break
        if reached_goal:
            stop_reason = "converged_within_epe_tolerance"
            break

    polygons = selected.polygons
    if polygons is None:
        polygons = problem.model.mask_polygons(_binary(selected.mask), dbu_nm=problem.dbu_nm)
    return _PythonSolution(
        mask=selected.mask, polygons=polygons, history=history, best_iteration=selected_iteration,
        stop_reason=stop_reason, evaluation=selected_evaluation,
        edge_biases_nm=selected.bias_nm.tolist() if selected.bias_nm is not None else None,
        initial_evaluation=baseline, mrc_report=selected.mrc_report,
    )
