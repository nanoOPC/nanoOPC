from pathlib import Path

import nanoopc as nopc
import numpy as np
import pytest


def test_opc_callback_moves_edges_and_exports_measured_solution(tmp_path: Path) -> None:
    source = nopc.create_canonical_layout("l_corner", tmp_path / "target.oas")
    calls = []
    progress = []

    def update(state: nopc.EdgeIteration):
        calls.append(state.iteration)
        assert not state.bias_nm.flags.writeable
        assert state.intensity.shape == state.model.shape
        assert len(state.segments) == len(state.bias_nm)
        assert state.segments[0].length_nm > 0
        assert state.mep_intensity.shape == state.mep_threshold.shape == state.mep_slope.shape
        assert state.mep_has_crossing.shape == state.mep_intensity.shape
        np.testing.assert_allclose(state.segment_epe_nm, state.segment_mean(state.mep_epe_nm))
        if state.iteration == 0:
            assert not state.bias_nm.any()
        return np.clip(-0.65 * state.segment_epe_nm, -10, 10)

    def record(row, total):
        assert total == 10
        progress.append(row["iteration"])

    result = nopc.run_opc(source, update, iterations=10, progress_cb=record)
    assert calls == list(range(10))
    assert progress == list(range(11))
    assert result.metrics_after["mean_abs_epe_nm"] < result.metrics_before["mean_abs_epe_nm"] / 2
    assert any(segment["cumulative_shift_nm"] for segment in result.segments)
    assert result.mrc_report["passed"]
    assert [m["id"] for m in result.meps_before] == [m["id"] for m in result.meps_after]
    output, layers = result.save_opc_review_layout(tmp_path / "review.oas")
    assert nopc.load_layout(output, layer=layers["optimized_mask"]).target_polygons
    assert nopc.load_layout(output, layer=layers["contour_after"]).target_polygons


def test_ilt_callback_optimizes_with_resist_and_adjoint(tmp_path: Path) -> None:
    source = nopc.create_canonical_layout("l_corner", tmp_path / "target.oas")
    clip = nopc.load_layout(source)

    def update(state: nopc.PixelIteration):
        image, derivative = state.model.resist_response(state.intensity)
        np.testing.assert_array_equal(state.resist_image, image)
        np.testing.assert_array_equal(state.resist_derivative, derivative)
        return np.clip(state.mask - 0.3 * state.gradient, 0, 1)

    result = nopc.run_ilt(clip, update, iterations=20)
    assert result.best_iteration > 0
    assert result.metrics_after["l2_error_pixels"] < result.metrics_before["l2_error_pixels"] * 0.6
    result.save_mask_layout(tmp_path / "ilt.oas")
    assert nopc.load_layout(tmp_path / "ilt.oas").target_polygons


def test_callback_stops_and_pixel_export_preserves_hole(tmp_path: Path) -> None:
    target = [[(0.0, 0.0), (160.0, 0.0), (160.0, 160.0), (0.0, 160.0)]]

    def ring(state):
        if state.iteration == 1:
            return None
        mask = state.mask.copy()
        y, x = np.argwhere(mask >= 0.5).mean(axis=0).astype(int)
        mask[y - 3:y + 4, x - 3:x + 4] = 0
        return mask

    result = nopc.run_ilt(target, ring, keep_best=False)
    assert result.stop_reason == "stopped_by_update"
    assert result.best_iteration == 1
    result.save_mask_layout(tmp_path / "ring.oas")
    saved = nopc.load_layout(tmp_path / "ring.oas")
    model = nopc.OpticalModel((0, 0, 160, 160))
    raster = model.rasterize(saved.target_polygons) >= 0.5
    changed = result.target_raster > result.optimized_mask_binary
    assert changed.any()
    assert not raster[changed].any()

    cancelled = nopc.run_opc(target, pytest.fail, progress_cb=lambda *_: False)
    assert cancelled.stop_reason == "cancelled"
    assert cancelled.best_iteration == 0
    assert len(cancelled.history) == 1


def test_callbacks_validate_outputs_and_keep_best() -> None:
    target = [[(0.0, 0.0), (120.0, 0.0), (120.0, 120.0), (0.0, 120.0)]]
    with pytest.raises(ValueError, match="one bias increment in nm per segment"):
        nopc.run_opc(target, lambda state: [0.0], iterations=1)
    with pytest.raises(ValueError, match="must lie in"):
        nopc.run_ilt(target, lambda state: state.mask + 1, iterations=1)
    with pytest.raises(ValueError, match="finite"):
        nopc.run_opc(target, lambda state: state.bias_nm + np.nan, iterations=1)

    result = nopc.run_ilt(
        target, lambda state: np.zeros_like(state.mask), iterations=1,
        objective=lambda metrics: 0,
    )
    assert not result.history[1]["accepted"]
    assert result.best_iteration == 0
    np.testing.assert_array_equal(result.optimized_mask_binary, result.target_raster)


def test_opc_limits_motion_and_retries_only_legal_geometry() -> None:
    target = [[(0.0, 0.0), (180.0, 0.0), (180.0, 60.0), (0.0, 60.0)]]

    def shrink(state: nopc.EdgeIteration):
        assert state.mrc_report["passed"]
        return np.full(len(state.segments), -100.0)

    settings = {
        "iterations": 1, "optical": "gaussian", "keep_best": False, "stop_on_tolerance": False,
    }
    shrunk = nopc.run_opc(target, shrink, solver_config={"min_width_nm": 50}, **settings)
    assert shrunk.history[1]["step_scale"] == 0.5
    assert shrunk.mrc_report["passed"]
    assert {segment["cumulative_shift_nm"] for segment in shrunk.segments} == {-5.0}

    blocked = nopc.run_opc(target, shrink, solver_config={"min_width_nm": 60}, **settings)
    assert blocked.stop_reason == "no_legal_edge_move"
    assert not blocked.history[1]["accepted"]
    assert blocked.best_iteration == 0
    np.testing.assert_array_equal(blocked.optimized_mask_binary, blocked.target_raster)


def test_opc_prebias_preserves_target_sites_and_stops_when_in_tolerance() -> None:
    target = [[(0.0, 0.0), (180.0, 0.0), (180.0, 60.0), (0.0, 60.0)]]

    def inspect(state: nopc.EdgeIteration):
        assert state.target_polygons != state.mask_polygons
        assert np.all(state.bias_nm == 6)
        return None

    initial = nopc.run_opc(
        target, inspect, optical="gaussian", initial_bias_nm=6,
        epe_tolerance_nm=12, stop_on_tolerance=False,
    )
    assert initial.stop_reason == "stopped_by_update"
    assert initial.metrics_before == initial.metrics_after
    assert not np.array_equal(initial.optimized_mask_binary, initial.target_raster)
    assert [(m["x_nm"], m["y_nm"]) for m in initial.meps_before] == [
        (m["x_nm"], m["y_nm"]) for m in initial.meps_after
    ]

    converged = nopc.run_opc(
        target, pytest.fail, optical="gaussian", initial_bias_nm=6, epe_tolerance_nm=12,
    )
    assert converged.stop_reason == "converged_within_epe_tolerance"
    assert converged.metrics_before == initial.metrics_before
    assert converged.best_iteration == 0


def test_opc_missing_contour_does_not_count_as_convergence() -> None:
    target = [[(0.0, 0.0), (24.0, 0.0), (24.0, 24.0), (0.0, 24.0)]]
    optical = nopc.optical_preset("gaussian")
    optical["resist"]["threshold"] = 0.99
    result = nopc.run_opc(
        target, optical=optical, iterations=0, enforce_mrc=False, epe_tolerance_nm=120,
    )
    assert result.metrics_before["max_abs_epe_nm"] < 120
    assert all(m["printed_point_nm"] is None for m in result.meps_before)
    assert result.stop_reason == "reached_max_iters"
