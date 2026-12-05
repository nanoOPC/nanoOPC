from __future__ import annotations

from pathlib import Path
from typing import Any

import nanoopc as nopc
import numpy as np
import pytest
from layouttk import Layer, Layout, PolygonBatch


def test_oasis_roundtrip_and_layouttk_interop(tmp_path: Path) -> None:
    oas_path = tmp_path / "sram.oas"
    nopc.create_canonical_layout("sram_clip", oas_path, layer=(1, 0))

    inv = nopc.inspect_layout(oas_path)
    assert inv["format"] == "oasis"
    assert abs(inv["dbu_nm"] - 1.0) < 1e-9
    assert any(lyr["number"] == 1 and lyr["datatype"] == 0 for lyr in inv["layers"])

    clip = nopc.load_layout(oas_path, layer=(1, 0), include_context=True)
    assert len(clip.target_polygons) == 3
    assert "100/0" in clip.context_layers

    # Round-trip to layouttk.Layout and back via from_layouttk
    ly = clip.to_layouttk("SRAM_TEST")
    assert isinstance(ly, Layout)
    restored = nopc.from_layouttk(ly, top_cell="SRAM_TEST", layer=Layer(1, 0))
    assert len(restored.target_polygons) == 3

    # Verify PolygonBatch NumPy exchange
    verts, indptr = nopc.polygons_to_numpy(clip.target_polygons, dbu_nm=1.0)
    batch = PolygonBatch.from_numpy(verts, indptr)
    v2, i2 = batch.to_numpy()
    assert v2.shape == verts.shape
    assert np.array_equal(i2, indptr)


def test_sky130_oasis_and_gds_load() -> None:
    sky_oas = Path("examples/layouts/sky130/sky130_fd_sc_hd__inv_1.oas")
    sky_gds = Path("examples/layouts/sky130/sky130_fd_sc_hd__inv_1.gds")
    assert sky_oas.exists() and sky_gds.exists()

    clip_oas = nopc.load_layout(sky_oas, layer="67/20")
    clip_gds = nopc.load_layout(sky_gds, layer="67/20")
    assert len(clip_oas.target_polygons) == len(clip_gds.target_polygons)
    assert len(clip_oas.target_polygons) > 0


def test_optical_model_adjoint_and_socs_abbe_parity() -> None:
    roi = (0.0, 0.0, 180.0, 180.0)
    poly = [[(40.0, 40.0), (140.0, 40.0), (140.0, 140.0), (40.0, 140.0)]]

    p_abbe = nopc.optical_preset("arf_193_immersion")
    p_abbe["model_kind"] = "abbe"
    p_abbe["source_grid_half_samples"] = 3

    p_socs = dict(p_abbe)
    p_socs["model_kind"] = "hopkins_socs"
    p_socs["num_socs_kernels"] = 64

    m_abbe = nopc.OpticalModel(roi, pixel_nm=8.0, halo_nm=80.0, params=p_abbe)
    m_socs = nopc.OpticalModel(roi, pixel_nm=8.0, halo_nm=80.0, params=p_socs)

    mask = m_socs.rasterize(poly, supersample=2)
    a_abbe = m_abbe.simulate(mask, corner_idx=0)
    a_socs = m_socs.simulate(mask, corner_idx=0)
    assert np.max(np.abs(a_abbe - a_socs)) < 1e-8

    # Finite-difference check on Rust analytical adjoint exposed via Python
    w = np.sin(np.arange(mask.size, dtype=np.float64)).reshape(mask.shape)
    grad = m_socs.adjoint(mask, w, corner_idx=0)
    eps = 1e-6
    r, c = mask.shape[0] // 2, mask.shape[1] // 2
    m_p = mask.copy()
    m_m = mask.copy()
    m_p[r, c] += eps
    m_m[r, c] -= eps
    fd = (np.sum(m_socs.simulate(m_p) * w) - np.sum(m_socs.simulate(m_m) * w)) / (2.0 * eps)
    assert abs(grad[r, c] - fd) < 1e-6


@pytest.mark.parametrize(
    "solver_id",
    ["rule_opc", "mbopc_epe", "mbopc_intensity", "ilt_pixel", "ilt_mosaic", "ilt_levelset"],
)
def test_all_six_published_solvers_improve_and_export_oasis(tmp_path: Path, solver_id: str) -> None:
    oas_in = tmp_path / f"{solver_id}_in.oas"
    nopc.create_canonical_layout("l_corner", oas_in)
    clip = nopc.load_layout(oas_in, layer=(1, 0))

    res = nopc.run_solver(
        clip,
        solver=solver_id,
        optical="arf_193_immersion",
        solver_config={"pixel_nm": 8.0, "max_iters": 16},
    )
    assert res.improved, f"{solver_id} did not improve metrics"
    assert len(res.solver_metadata.citations) >= 1
    assert all(c.doi or c.key == "cobb1998thesis" for c in res.solver_metadata.citations)
    assert len(res.segmentation_points) >= 6
    assert len(res.meps_after) >= 6
    assert len(res.optimized_polygons) >= 1

    cmp_oas = res.save_comparison_layout(tmp_path / f"{solver_id}_compare.oas")
    rep_oas = res.save_replacement_layout(tmp_path / f"{solver_id}_full.oas")
    md_path = res.save_report_markdown(tmp_path / f"{solver_id}_report.md")
    assert cmp_oas.exists() and rep_oas.exists() and md_path.exists()

    cmp_inv = nopc.inspect_layout(cmp_oas)
    layers = {(lyr["number"], lyr["datatype"]) for lyr in cmp_inv["layers"]}
    assert {(1, 0), (2, 0), (10, 0), (20, 0), (21, 0)}.issubset(layers)


def test_custom_python_solver_plugin(tmp_path: Path) -> None:
    @nopc.register_solver("test_py_gradient_ilt")
    class PyGradientILT(nopc.BaseSolver):
        display_name = "Test Custom Python Gradient ILT"
        summary_en = "Minimal 15-line custom Python ILT solver using Rust SOCS adjoint."
        formulation = "M <- clip(M - lr * dL/dM, 0, 1)"

        def solve_mask(
            self,
            *,
            target_polygons: list[Any],
            target_binary: np.ndarray,
            segmentation: dict[str, Any],
            model: nopc.OpticalModel,
            config: dict[str, Any],
            progress_cb: Any = None,
        ) -> tuple[np.ndarray, list[Any] | None, list[dict[str, Any]]]:
            mask = target_binary.copy()
            th = float(model.params["resist"]["threshold"])
            history = []
            for it in range(1, 13):
                aerial = model.simulate(mask)
                z = 1.0 / (1.0 + np.exp(-np.clip(25.0 * (aerial - th), -30.0, 30.0)))
                dz = 25.0 * z * (1.0 - z)
                grad = model.adjoint(mask, (z - target_binary) * dz)
                mask = np.clip(mask - 0.35 * grad, 0.0, 1.0)
                l2 = float(np.sum(((aerial >= th).astype(float) - target_binary) ** 2))
                history.append({"iteration": it, "l2_error_pixels": l2, "mean_abs_epe_nm": 0.0})
            target_binary.fill(0)
            segmentation["mep_sites"].clear()
            return mask, None, history

    assert any(s.id == "test_py_gradient_ilt" for s in nopc.list_solvers())
    oas_in = tmp_path / "custom.oas"
    nopc.create_canonical_layout("l_corner", oas_in)
    clip = nopc.load_layout(oas_in)
    res = nopc.run_solver(clip, solver="test_py_gradient_ilt", solver_config={"pixel_nm": 8.0})
    assert not res.solver_metadata.is_builtin
    assert res.improved
    assert res.metrics_after["l2_error_pixels"] < res.metrics_before["l2_error_pixels"]
    assert np.any(res.target_raster)
    site_ids = [point["id"] for point in res.meps_before]
    assert site_ids and site_ids == [point["id"] for point in res.meps_after]
