from __future__ import annotations

import sys
from pathlib import Path

import nanoopc as nopc
import numpy as np
import pytest

PAPERS_DIR = Path(__file__).resolve().parents[2] / "papers"
if str(PAPERS_DIR) not in sys.path:
    sys.path.insert(0, str(PAPERS_DIR))

from reproduce_a2ilt import run_a2ilt  # noqa: E402
from reproduce_ctm_sraf import run_ctm_sraf  # noqa: E402
from reproduce_curvyilt import run_curvyilt  # noqa: E402
from reproduce_diffopc import run_diffopc  # noqa: E402
from reproduce_gpu_levelset import run_gpu_levelset  # noqa: E402
from reproduce_multilevel_ilt import run_multilevel_ilt  # noqa: E402
from reproduce_neural_ilt_coopt import run_neural_ilt_coopt  # noqa: E402
from reproduce_second_order_ilt import run_second_order_ilt  # noqa: E402


def _fd_grad_check(fn, x: np.ndarray, grad: np.ndarray, *, eps: float = 1e-6, rtol: float = 1e-4) -> None:
    """Verify an analytical gradient against directional central finite differences."""
    rng = np.random.default_rng(42)
    for _ in range(5):
        direction = rng.standard_normal(x.shape)
        direction /= np.linalg.norm(direction)
        fd = (fn(x + eps * direction) - fn(x - eps * direction)) / (2.0 * eps)
        analytic = float(np.sum(grad * direction))
        assert np.isclose(analytic, fd, rtol=rtol, atol=1e-6), f"analytic={analytic} vs fd={fd}"


def test_regularizer_and_filter_vjps_match_finite_differences() -> None:
    rng = np.random.default_rng(7)
    x = rng.uniform(0.1, 0.9, size=(16, 18))
    w = rng.standard_normal(x.shape)

    # Sigmoid mask + inverse roundtrip
    m, dm = nopc.ops.sigmoid_mask(x, steepness=6.0, offset=0.5)
    _fd_grad_check(lambda z: float(np.sum(w * nopc.ops.sigmoid_mask(z, steepness=6.0, offset=0.5)[0])), x, w * dm)
    rec = nopc.ops.inverse_sigmoid_mask(m, steepness=6.0, offset=0.5, eps=1e-6)
    np.testing.assert_allclose(rec, x, atol=1e-8)

    # Box filter VJP (zero & edge padding)
    for mode in ("zero", "edge"):
        vjp = nopc.ops.box_filter_vjp(w, kernel_size=5, pad_mode=mode)
        _fd_grad_check(lambda z, m=mode: float(np.sum(w * nopc.ops.box_filter(z, kernel_size=5, pad_mode=m))), x, vjp)

    # TV, binarization, Fourier high-frequency, curvature regularizers
    for reg_fn in (
        nopc.ops.tv_loss_and_grad,
        nopc.ops.binarization_loss_and_grad,
        lambda z: nopc.ops.high_freq_loss_and_grad(z, cutoff_ratio=0.35),
        nopc.ops.curvature_loss_and_grad,
    ):
        _, g = reg_fn(x)
        _fd_grad_check(lambda z, f=reg_fn: f(z)[0], x, g)


def test_differentiable_morphological_operators_and_cdr() -> None:
    # Distinct values avoid tie subgradient ambiguity in finite differences.
    rng = np.random.default_rng(123)
    x = rng.uniform(0.0, 1.0, size=(14, 14))
    w = rng.standard_normal(x.shape)

    # Exact duality: erode(x, k) == -dilate(-x, k)
    k = nopc.ops.disc_kernel(2)
    np.testing.assert_allclose(nopc.ops.erode(x, k), -nopc.ops.dilate(-x, k))

    for op in (
        lambda z: nopc.ops.dilate(z, 1, return_vjp=True),
        lambda z: nopc.ops.erode(z, 1, return_vjp=True),
        lambda z: nopc.ops.opening(z, 1, return_vjp=True),
        lambda z: nopc.ops.closing(z, 1, return_vjp=True),
        lambda z: nopc.ops.curvilinear_morph_filter(z, radius_px=1),
    ):
        out, vjp = op(x)
        assert out.shape == x.shape
        assert float(np.min(out)) >= float(np.min(x)) - 1e-12
        assert float(np.max(out)) <= float(np.max(x)) + 1e-12
        _fd_grad_check(lambda z, f=op: float(np.sum(w * f(z)[0])), x, vjp(w), eps=1e-7)

    # CDR rounds sharp corners of a Manhattan L-shape while preserving interior/exterior
    square = np.zeros((24, 24), dtype=np.float64)
    square[6:18, 6:18] = 1.0
    retargeted = nopc.ops.curvilinear_retarget(square, radius_px=2)
    assert retargeted[6, 6] == 0.0  # convex corner rounded
    assert retargeted[11, 11] == 1.0  # interior preserved
    assert retargeted[6, 11] == 1.0  # straight edge midpoint (CD) preserved


def test_litho_loss_and_grad_multicorner_lp_and_attention_finite_diff() -> None:
    target_poly = [[(0.0, 0.0), (140.0, 0.0), (140.0, 140.0), (0.0, 140.0)]]
    model = nopc.OpticalModel((0.0, 0.0, 140.0, 140.0), pixel_nm=10.0, halo_nm=100.0, params="arf_193_immersion")
    assert model.num_corners == 3
    target = (model.rasterize(target_poly) >= 0.5).astype(np.float64)
    rng = np.random.default_rng(9)
    mask = np.clip(0.5 * target + rng.uniform(0.1, 0.4, size=model.shape), 0.05, 0.95)
    attn = nopc.ops.spatial_attention_map(target, erode_radius_px=1, dilate_radii_px=(1, 2))

    # L2 + PVB + corner fidelity
    lg2 = model.litho_loss_and_grad(
        mask, target, resist_steepness=25.0, nominal_weight=1.0, pvb_weight=0.8, corner_weight=0.3, power=2.0
    )
    assert lg2.outer_resist is not None and lg2.inner_resist is not None
    _fd_grad_check(
        lambda m: model.litho_loss_and_grad(
            m, target, resist_steepness=25.0, nominal_weight=1.0, pvb_weight=0.8, corner_weight=0.3, power=2.0
        ).loss,
        mask,
        lg2.grad_mask,
        eps=1e-5,
        rtol=1e-3,
    )

    # L4 + spatial attention (A2-ILT formulation)
    lg4 = model.litho_loss_and_grad(
        mask, target, resist_steepness=25.0, nominal_weight=0.8, corner_weight=0.2, power=4.0, spatial_weight=attn
    )
    _fd_grad_check(
        lambda m: model.litho_loss_and_grad(
            m, target, resist_steepness=25.0, nominal_weight=0.8, corner_weight=0.2, power=4.0, spatial_weight=attn
        ).loss,
        mask,
        lg4.grad_mask,
        eps=1e-5,
        rtol=1e-3,
    )


def test_world_coordinates_sampling_and_physical_resampling() -> None:
    roi = (0.0, 0.0, 200.0, 200.0)
    coarse = nopc.OpticalModel(roi, pixel_nm=16.0, halo_nm=120.0, params="gaussian")
    fine = nopc.OpticalModel(roi, pixel_nm=8.0, halo_nm=120.0, params="gaussian")

    # Create a linear ramp f(x, y) = 0.01*x + 0.02*y on coarse pixel centers
    ny, nx = coarse.shape
    ox, oy, px = coarse.grid["origin_x_nm"], coarse.grid["origin_y_nm"], coarse.grid["pixel_nm"]
    xs = ox + (np.arange(nx) + 0.5) * px
    ys = oy + (np.arange(ny) + 0.5) * px
    xx, yy = np.meshgrid(xs, ys)
    ramp_coarse = 0.01 * xx + 0.02 * yy

    # Sample at interior physical points: bilinear interpolation of a linear ramp is exact!
    pts = np.array([[50.0, 75.0], [120.5, 140.25], [10.0, 190.0]])
    sampled = coarse.sample_field(ramp_coarse, pts)
    np.testing.assert_allclose(sampled, 0.01 * pts[:, 0] + 0.02 * pts[:, 1], atol=1e-10)
    assert np.isclose(coarse.sample_field(ramp_coarse, (50.0, 75.0)), 0.01 * 50.0 + 0.02 * 75.0)

    # Resample onto fine grid in physical nm coordinates
    resampled = fine.resample_field(ramp_coarse, coarse)
    fny, fnx = fine.shape
    fox, foy, fpx = fine.grid["origin_x_nm"], fine.grid["origin_y_nm"], fine.grid["pixel_nm"]
    fxs = fox + (np.arange(fnx) + 0.5) * fpx
    fys = foy + (np.arange(fny) + 0.5) * fpx
    fxx, fyy = np.meshgrid(fxs, fys)
    inside = (fxx >= xs[1]) & (fxx <= xs[-2]) & (fyy >= ys[1]) & (fyy <= ys[-2])
    np.testing.assert_allclose(resampled[inside], (0.01 * fxx + 0.02 * fyy)[inside], atol=1e-10)


def test_mask_complexity_exact_msa_msd_shots_and_sdf() -> None:
    # Two rectangles: 4x5 (20 px) and 3x3 (9 px) separated by dx=5 px, dy=0 -> MSD = 5*px
    mask = np.zeros((20, 24), dtype=np.float64)
    mask[4:8, 2:7] = 1.0  # cols 2..6 (width 5), rows 4..7 (height 4) -> 20 px
    mask[5:8, 12:15] = 1.0  # cols 12..14 (width 3), rows 5..7 (height 3) -> 9 px
    # Closest pixels: (row=5, col=6) and (row=5, col=12) -> Euclidean distance = 6.0 pixels
    cplx = nopc.ops.mask_complexity(mask, pixel_nm=5.0)
    assert cplx["island_count"] == 2
    assert cplx["min_shape_area_nm2"] == pytest.approx(9 * 25.0)
    assert cplx["min_shape_distance_nm"] == pytest.approx(6.0 * 5.0)
    assert cplx["shot_count"] == 2
    assert cplx["area_nm2"] == pytest.approx(29 * 25.0)

    # Signed distance field sign & reinitialization stability
    sdf = nopc.ops.signed_distance_field(mask)
    assert np.all(sdf[mask >= 0.5] > 0.0)
    assert np.all(sdf[mask < 0.5] < 0.0)
    reinit = nopc.ops.reinitialize_sdf(sdf, steps=3)
    assert reinit.shape == sdf.shape
    curv = nopc.ops.mean_curvature_flow(reinit)
    assert np.isfinite(curv).all()


def test_public_check_mask_rules_and_warmstart_run_ilt(tmp_path: Path) -> None:
    square = [[(0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0)]]
    assert nopc.check_mask_rules(square, min_width_nm=28.0, min_space_nm=28.0)["passed"]
    assert not nopc.check_mask_rules(square, min_width_nm=120.0, min_space_nm=28.0)["passed"]

    # Warm-started run_ilt via prior RunResult keeps metrics_before anchored to target
    source = nopc.create_canonical_layout("l_corner", tmp_path / "l_corner.oas")
    coarse = nopc.run_ilt(
        source,
        lambda s: np.clip(s.mask - 0.3 * s.gradient, 0.0, 1.0),
        iterations=5,
        optical="gaussian",
        solver_config={"pixel_nm": 12.0},
    )
    fine = nopc.run_ilt(
        source,
        lambda s: np.clip(s.mask - 0.3 * s.litho_gradient(pvb_weight=0.2).grad_mask, 0.0, 1.0),
        iterations=5,
        optical="gaussian",
        initial_mask=coarse,
        solver_config={"pixel_nm": 6.0},
        name="WarmStartTest",
    )
    assert fine.solver_metadata.display_name == "WarmStartTest"
    assert fine.metrics_after["l2_error_pixels"] < fine.metrics_before["l2_error_pixels"]
    assert fine.mask_complexity()["island_count"] >= 1


def test_four_reproduced_papers_improve_l_corner(tmp_path: Path) -> None:
    source = nopc.create_canonical_layout("l_corner", tmp_path / "l_corner.oas")
    clip = nopc.load_layout(source)

    res_diffopc = run_diffopc(clip, iterations=20, pixel_nm=8.0)
    assert res_diffopc.improved
    assert res_diffopc.mrc_report["passed"]
    assert res_diffopc.metrics_after["l2_error_pixels"] < res_diffopc.metrics_before["l2_error_pixels"] * 0.7
    assert res_diffopc.solver_metadata.citations[0].key == "chen2024diffopc"

    res_curvy = run_curvyilt(clip, iterations=18, pixel_nm=8.0)
    assert res_curvy.improved
    assert res_curvy.metrics_after["l2_error_pixels"] < res_curvy.metrics_before["l2_error_pixels"] * 0.5
    assert res_curvy.metrics_after["pvband_nm2"] < res_curvy.metrics_before["pvband_nm2"] * 0.5
    assert res_curvy.mask_complexity()["min_shape_area_nm2"] > 64.0

    res_a2 = run_a2ilt(clip, iterations=18, pixel_nm=8.0)
    assert res_a2.improved
    assert res_a2.metrics_after["l2_error_pixels"] < res_a2.metrics_before["l2_error_pixels"] * 0.3

    res_ml = run_multilevel_ilt(clip, coarse_pixel_nm=14.0, fine_pixel_nm=8.0, coarse_iters=10, fine_iters=12)
    assert res_ml.improved
    assert res_ml.metrics_after["l2_error_pixels"] < res_ml.metrics_before["l2_error_pixels"] * 0.4
    assert res_ml.metrics_after["mean_abs_epe_nm"] < res_ml.metrics_before["mean_abs_epe_nm"] * 0.6


def test_cached_adjoint_parity_grid_roundtrip_and_boxes_to_polygons() -> None:
    roi = (0.0, 0.0, 160.0, 160.0)
    m = nopc.OpticalModel(roi, pixel_nm=8.0, halo_nm=100.0, params="arf_193_immersion")
    rng = np.random.default_rng(17)
    mask = rng.uniform(0.0, 1.0, size=m.shape)
    grad_i = rng.standard_normal(m.shape)

    for ci in range(m.num_corners):
        a_ref = m.simulate(mask, corner_idx=ci)
        g_ref = m.adjoint(mask, grad_i, corner_idx=ci)
        a_cached, vjp = m.forward_with_vjp(mask, corner_idx=ci)
        g_cached = vjp(grad_i)
        np.testing.assert_allclose(a_cached, a_ref, rtol=1e-13, atol=1e-14)
        np.testing.assert_allclose(g_cached, g_ref, rtol=1e-13, atol=1e-14)

    # Cross-simulator ForwardCache mismatch raises ValueError cleanly
    other = nopc.OpticalModel(roi, pixel_nm=12.0, halo_nm=100.0, params="arf_193_immersion")
    _, cache = m._sim.forward_cached(mask, 0)
    with pytest.raises(ValueError, match="does not match"):
        other._sim.adjoint_cached(cache, np.zeros(other.shape))

    # world_to_grid <-> grid_to_world exact inverse
    pts_nm = np.array([[12.5, 45.25], [150.0, 88.75]])
    rc = m.world_to_grid(pts_nm)
    np.testing.assert_allclose(m.grid_to_world(rc), pts_nm, atol=1e-12)
    np.testing.assert_allclose(m.grid_to_world(m.world_to_grid((33.0, 77.0))), (33.0, 77.0), atol=1e-12)

    # boxes_to_polygons -> rasterize reproduces exact pixel box
    boxes = [(10, 14, 12, 18)]
    polys = m.boxes_to_polygons(boxes)
    raster = m.rasterize(polys, supersample=2) >= 0.5
    expected = np.zeros(m.shape, dtype=bool)
    expected[10:14, 12:18] = True
    np.testing.assert_array_equal(raster, expected)


def test_sacg_hutchinson_and_ctm_sraf_primitives() -> None:
    # 1. SACGOptimizer respects CFL normalization and converges on convex quadratic
    sacg = nopc.ops.SACGOptimizer(momentum=0.2, cfl_step=0.5)
    x = np.array([3.0, -2.0, 1.5])
    for i in range(30):
        cfl = 0.25 * (1.0 - 0.8 * i / 30.0)
        step = sacg.step(2.0 * x, cfl_step=cfl)
        assert float(np.max(np.abs(step))) <= cfl + 1e-12
        x = x - step
    assert float(np.linalg.norm(x)) < 0.15

    # 2. gradient_magnitude and block_max_filter
    ramp = np.arange(10, dtype=np.float64)[None, :] * 3.0 + np.arange(8, dtype=np.float64)[:, None] * 4.0
    gmag = nopc.ops.gradient_magnitude(ramp)
    np.testing.assert_allclose(gmag[1:-1, 1:-1], 5.0, atol=1e-12)
    speckle = np.zeros((8, 8), dtype=np.float64)
    speckle[1, 1] = 1.0
    blocked = nopc.ops.block_max_filter(speckle, factor=2)
    assert np.all(blocked[0:2, 0:2] == 1.0) and float(np.sum(blocked)) == 4.0

    # 3. HutchinsonSecondOrderOptimizer estimates diagonal Hessian accurately and descends
    diag_true = np.array([2.0, 8.0, 0.5, 4.0])
    opt = nopc.ops.HutchinsonSecondOrderOptimizer(
        lr=0.35, beta1=0.5, hessian_interval=1, num_probes=32, modulation="clip", clip_value=2.0, seed=42
    )
    z = np.array([2.0, -1.5, 3.0, -2.5])
    for _ in range(25):
        z = z - opt.step(diag_true * z, params=z, grad_fn=lambda v: diag_true * v)
    assert opt.hessian_diag is not None
    np.testing.assert_allclose(opt.hessian_diag, diag_true, rtol=0.15)
    assert float(np.linalg.norm(z)) < 0.05

    # 4. CTM-SRAF safe region, conflict-free IQP seed selection, and probe evolution
    target = np.zeros((40, 40), dtype=np.float64)
    target[15:25, 15:25] = 1.0
    safe = nopc.ops.sraf_safe_region(target, min_space_px=3, max_distance_px=10)
    assert not safe[target >= 0.5].any()
    ctm = np.zeros_like(target)
    # Place competing close peaks (within conflict radius 5) and separated peaks
    for r, c, v in ((9, 18, 0.9), (9, 20, 0.8), (30, 20, 0.85), (20, 9, 0.75)):
        ctm[r - 1 : r + 2, c - 1 : c + 2] = np.maximum(ctm[r - 1 : r + 2, c - 1 : c + 2], 0.5 * v)
        ctm[r, c] = v
    seeds_rc, weights = nopc.ops.select_sraf_seeds(ctm, safe, min_space_px=5.0, seed_size_px=3, min_ctm=0.3)
    assert len(seeds_rc) == 3
    assert len(weights) == 3
    # Verify hard pairwise distance constraint
    for i in range(len(seeds_rc)):
        for j in range(i + 1, len(seeds_rc)):
            dist = float(np.hypot(*(seeds_rc[i] - seeds_rc[j])))
            assert dist >= 5.0 - 1e-9
    sraf_mask, boxes = nopc.ops.evolve_sraf_boxes(
        ctm, seeds_rc, safe, threshold_ratio=0.45, min_width_px=2, max_length_px=6, min_space_px=2
    )
    assert len(boxes) >= 2
    assert not (sraf_mask >= 0.5)[~safe].any()


def test_four_haoyu_yang_bei_yu_papers_improve_l_corner(tmp_path: Path) -> None:
    source = nopc.create_canonical_layout("l_corner", tmp_path / "l_corner.oas")
    clip = nopc.load_layout(source)

    res_ls = run_gpu_levelset(clip, iterations=20, pixel_nm=8.0)
    assert res_ls.improved
    assert res_ls.metrics_after["l2_error_pixels"] < res_ls.metrics_before["l2_error_pixels"] * 0.5
    assert res_ls.solver_metadata.citations[0].doi == "10.1109/TCAD.2022.3175939"

    sraf_out = run_ctm_sraf(clip, pixel_nm=8.0, ctm_iters=8, coopt_iters=15)
    assert sraf_out.result.improved
    assert sraf_out.result.metrics_after["l2_error_pixels"] < sraf_out.result.metrics_before["l2_error_pixels"] * 0.5
    assert sraf_out.result.solver_metadata.citations[0].doi == "10.1109/TCAD.2023.3239559"

    res_2nd = run_second_order_ilt(clip, iterations=20, pixel_nm=8.0)
    assert res_2nd.improved
    assert res_2nd.metrics_after["l2_error_pixels"] < res_2nd.metrics_before["l2_error_pixels"] * 0.4
    assert res_2nd.solver_metadata.citations[0].doi == "10.23919/DATE69613.2026.11539366"

    res_nilt = run_neural_ilt_coopt(clip, iterations=18, pixel_nm=8.0)
    assert res_nilt.improved
    assert res_nilt.metrics_after["l2_error_pixels"] < res_nilt.metrics_before["l2_error_pixels"] * 0.5
    assert res_nilt.solver_metadata.citations[0].doi == "10.1145/3400302.3415704"
