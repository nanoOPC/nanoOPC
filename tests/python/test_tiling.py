from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner
from layouttk import Layout
from nanoopc import create_canonical_layout, load_layout, run_tiled_solver
from nanoopc.cli import main


@pytest.mark.parametrize("suffix", [".oas", ".gds"])
def test_tiled_cli_stitches_target_and_preserves_non_target_hierarchy(
    tmp_path: Path, suffix: str,
) -> None:
    source = tmp_path / f"target{suffix}"
    output = tmp_path / f"corrected{suffix}"
    layout = Layout("TEST", dbu_nm=0.5)
    for cell in ("ROOT", "CHILD", "UNRELATED"):
        layout.add_cell(cell)
    layout.add_polygon("CHILD", (1, 0), [(0, 0), (420, 0), (420, 120), (0, 120)])
    layout.add_polygon("CHILD", (100, 0), [(0, 0), (30, 0), (30, 30), (0, 30)])
    layout.add_text("CHILD", (1, 0), (4, 4), "source label")
    layout.add_reference("ROOT", "CHILD", (0, 0), columns=2, column_step=(500, 0))
    layout.write(source)
    source_bytes = source.read_bytes()

    result = CliRunner().invoke(main, [
        "solve", "tiled", str(source), str(output), "--top-cell", "ROOT",
        "--preset", "gaussian_teaching", "--tile-nm", "180", "--overlap-nm", "32",
        "--heal-nm", "24", "--pixel-nm", "8", "--max-iters", "0", "--jobs", "2", "--json",
    ])
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)["data"]
    assert report == json.loads(output.with_suffix(".tiling.json").read_text(encoding="utf-8"))
    assert report["top_cell"] == "ROOT"
    assert report["citations"][0]["key"] == "liao2022distributedopc"
    assert report["tiling"]["jobs"] == 2
    assert report["tiling"]["solved_tiles"] > 1
    assert report["tiling"]["seams"]
    for seam in report["tiling"]["seams"]:
        assert seam["after"]["band_error_pixels"] <= seam["before"]["band_error_pixels"]
        assert seam["after"]["guard_error_pixels"] <= seam["before"]["guard_error_pixels"]

    original = Layout.read(source)
    stitched = Layout.read(output)
    assert stitched.dbu_nm == pytest.approx(original.dbu_nm)
    assert stitched.top_cells == ["ROOT"]
    assert set(stitched.cell_names) == {"ROOT", "CHILD"}
    assert stitched.elements("CHILD") == [
        elem for elem in original.elements("CHILD") if elem["layer"] == (100, 0)
        or elem["kind"] == "text"
    ]
    root = stitched.elements("ROOT")
    assert [elem for elem in root if elem["kind"] == "reference"] == original.elements("ROOT")
    expected = {
        frozenset({(x, 0), (x + 420, 0), (x + 420, 120), (x, 120)}) for x in (0, 500)
    }
    assert {frozenset(elem["points"]) for elem in root if elem["kind"] == "polygon"} == expected
    assert source.read_bytes() == source_bytes

    serial_output = tmp_path / f"serial{suffix}"
    serial = run_tiled_solver(
        source, serial_output, top_cell="ROOT", optical="gaussian_teaching",
        solver_config={"pixel_nm": 8, "max_iters": 0},
        tiling={"tile_size_nm": 180, "overlap_nm": 32, "heal_nm": 24, "jobs": 1},
    )
    assert Layout.read(serial_output).elements("ROOT") == root
    assert serial["tiling"]["seams"] == report["tiling"]["seams"]


def test_tiled_solver_keeps_verified_seam_repairs(tmp_path: Path) -> None:
    source = tmp_path / "lines.oas"
    create_canonical_layout("iso_dense_lines", source)
    report = run_tiled_solver(
        source, tmp_path / "corrected.oas",
        solver_config={"pixel_nm": 8, "max_iters": 4},
        tiling={"tile_size_nm": 312, "overlap_nm": 72, "heal_nm": 48, "jobs": 2},
    )["tiling"]

    repaired = [seam for seam in report["seams"] if seam["repaired"]]
    assert repaired
    assert not report["repairs_reverted"]
    for seam in report["seams"]:
        assert seam["after"]["band_error_pixels"] <= seam["before"]["band_error_pixels"]
        assert seam["after"]["guard_error_pixels"] <= seam["before"]["guard_error_pixels"]
    assert any(
        seam["after"]["band_error_pixels"] < seam["before"]["band_error_pixels"]
        for seam in repaired
    )


def test_tiled_contact_demo_meets_ten_percent_cd(tmp_path: Path) -> None:
    demo = Path(__file__).resolve().parents[2] / "examples" / "scripts" / "tiled_epe_demo.py"
    result = subprocess.run(
        [sys.executable, str(demo), "--output-dir", str(tmp_path)],
        capture_output=True, encoding="cp1252", check=False,
        env={**os.environ, "PYTHONIOENCODING": "cp1252"},
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads((tmp_path / "contact_epe.json").read_text(encoding="utf-8"))
    cd = report["target_cd_nm"]
    limit = 0.10 * cd
    before, after = report["before"], report["after"]
    assert report["passed"]
    assert before["mean_abs_epe_nm"] >= 0.20 * cd
    assert max(corner["max_abs_epe_nm"] for corner in after["corners"]) <= limit
    assert after["epe_violations"] == 0
    assert before["missing_crossings"] == after["missing_crossings"] == 0
    assert report["tiled_solve"]["tiling"]["solved_tiles"] > 1
    assert report["seam_site_count"] > 0
    assert report["repaired_seams"] > 0
    assert report["seam_site_max_abs_epe_nm"] <= limit

    coordinates = [
        [(m["x_nm"], m["y_nm"], m["normal"]) for m in report[key]]
        for key in ("nominal_sites_before", "nominal_sites_after")
    ]
    assert len(coordinates[0]) == len(set((x, y) for x, y, _ in coordinates[0])) == 336
    assert coordinates[0] == coordinates[1]

    target = load_layout(tmp_path / report["layouts"]["target"]).target_polygons
    mask = load_layout(tmp_path / report["layouts"]["mask"]).target_polygons
    assert len(target) == len(mask) == 7
    for polygon in target:
        xs, ys = zip(*polygon, strict=True)
        assert max(xs) - min(xs) == max(ys) - min(ys) == cd

    review = Layout.read(tmp_path / report["layouts"]["review"])
    assert set(review.layers_in(review.top_cells[0])) == {(1, 0), *((900, d) for d in range(5))}
