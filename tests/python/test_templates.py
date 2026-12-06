from __future__ import annotations

import json
from pathlib import Path

import nanoopc as nopc
import numpy as np
import pytest
from click.testing import CliRunner
from nanoopc.cli import main as cli_main
from nanoopc.mcp_server import handle_jsonrpc_message


def test_all_builtin_templates_are_physically_calibrated_and_loadable() -> None:
    templates = nopc.list_templates()
    ids = {t.id for t in templates}
    assert {
        "iccad13_m1_193i",
        "via_array_193i_quasar",
        "canonical_l_corner_193i",
        "canonical_m1_193i",
        "canonical_sram_193i",
        "iso_dense_193dry_dipole",
        "sky130_inv1_li1_krf248",
        "sky130_inv1_poly_krf248",
    }.issubset(ids)

    for tpl in templates:
        assert 0.25 <= tpl.k1 <= 0.75, f"{tpl.id} k1={tpl.k1} outside optical OPC regime"
        clip = tpl.load_clip()
        assert clip.target_polygons, f"{tpl.id} produced no target polygons"
        # optical_config returns an isolated deep copy
        cfg1 = tpl.optical_config()
        cfg1["na"] = 0.01
        assert tpl.optical_config()["na"] != 0.01


def test_template_baseline_run_export_and_custom_registration(tmp_path: Path) -> None:
    tpl = nopc.load_template("via_array_193i_quasar")
    base = tpl.evaluate_baseline()
    assert base["counts"]["polygons"] == 7
    assert base["counts"]["meps_with_crossing"] > base["counts"]["meps"] * 0.7
    assert base["metrics_unoptimized"]["l2_error_pixels"] > 100

    # Direct solver, OPC callback, and ILT callback execution on paired template
    res_solver = tpl.run_solver("mbopc_intensity", solver_overrides={"max_iters": 8})
    assert res_solver.improved
    assert res_solver.metrics_after["mean_abs_epe_nm"] < res_solver.metrics_before["mean_abs_epe_nm"] * 0.5

    res_opc = tpl.run_opc(lambda s: -0.6 * s.segment_epe_nm, iterations=5)
    assert res_opc.improved

    res_ilt = tpl.run_ilt(
        lambda s: np.clip(s.mask - 0.3 * s.litho_gradient(pvb_weight=0.5).grad_mask, 0.0, 1.0),
        iterations=8,
    )
    assert res_ilt.improved

    # Bundle export writes reopenable OASIS + JSON recipe
    bundle = tpl.export_bundle(tmp_path / "via_bundle", fmt="oas")
    assert bundle["layout"].is_file()
    assert bundle["recipe"].is_file()
    reloaded = nopc.load_layout(bundle["layout"], layer=tpl.layer)
    assert len(reloaded.target_polygons) == 7
    recipe = json.loads(bundle["recipe"].read_text(encoding="utf-8"))
    assert recipe["id"] == "via_array_193i_quasar"
    assert recipe["k1"] == pytest.approx(tpl.k1, abs=1e-3)

    # Custom template registration + duplicate protection
    custom = nopc.BenchmarkTemplate(
        id="test_custom_bar_193i",
        display_name="Custom Test Bar",
        node_label="Test (193i)",
        summary_en="Unit test paired template.",
        summary_zh="单元测试模板。",
        optical_params=nopc.optical_preset("gaussian"),
        pixel_nm=8.0,
        halo_nm=100.0,
        reference_cd_nm=80.0,
        epe_tolerance_nm=4.0,
        polygons=(((0.0, 0.0), (80.0, 0.0), (80.0, 200.0), (0.0, 200.0)),),
    )
    nopc.register_template(custom, overwrite=True)
    assert nopc.load_template("test_custom_bar_193i").id == "test_custom_bar_193i"
    with pytest.raises(ValueError, match="already exists"):
        nopc.register_template(custom)
    with pytest.raises(KeyError, match="Unknown template"):
        nopc.load_template("nonexistent_template_xyz")


def test_template_cli_and_mcp_interfaces(tmp_path: Path) -> None:
    runner = CliRunner()

    res_list = runner.invoke(cli_main, ["template", "list", "--json"])
    assert res_list.exit_code == 0, res_list.output
    listed = json.loads(res_list.output)["data"]["templates"]
    assert any(t["id"] == "iccad13_m1_193i" for t in listed)

    res_inspect = runner.invoke(cli_main, ["template", "inspect", "iccad13_m1_193i", "--json"])
    assert res_inspect.exit_code == 0, res_inspect.output
    inspected = json.loads(res_inspect.output)["data"]
    assert inspected["template"]["id"] == "iccad13_m1_193i"
    assert inspected["baseline"]["counts"]["polygons"] == 5

    res_export = runner.invoke(
        cli_main, ["template", "export", "iccad13_m1_193i", str(tmp_path / "exp"), "--json"]
    )
    assert res_export.exit_code == 0, res_export.output
    exp_data = json.loads(res_export.output)["data"]
    assert Path(exp_data["layout"]).is_file()
    assert Path(exp_data["recipe"]).is_file()

    res_run = runner.invoke(
        cli_main,
        ["template", "run", "canonical_l_corner_193i", "--solver", "mbopc_intensity", "--max-iters", "6", "--json"],
    )
    assert res_run.exit_code == 0, res_run.output
    run_data = json.loads(res_run.output)["data"]
    assert run_data["improved"] is True
    assert run_data["mask_complexity"]["shot_count"] >= 1

    # MCP tools and resource
    r_tools = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    assert r_tools is not None
    tool_names = {t["name"] for t in r_tools["result"]["tools"]}
    assert {"list_templates", "inspect_template", "run_template"}.issubset(tool_names)

    r_mcp_list = handle_jsonrpc_message(
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "list_templates", "arguments": {}}}
    )
    assert r_mcp_list is not None and not r_mcp_list["result"]["isError"]
    mcp_payload = json.loads(r_mcp_list["result"]["content"][0]["text"])
    assert any(t["id"] == "via_array_193i_quasar" for t in mcp_payload["templates"])

    r_mcp_run = handle_jsonrpc_message(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "run_template",
                "arguments": {"template_id": "canonical_l_corner_193i", "solver": "mbopc_intensity", "max_iters": 6},
            },
        }
    )
    assert r_mcp_run is not None and not r_mcp_run["result"]["isError"]
    mcp_run_payload = json.loads(r_mcp_run["result"]["content"][0]["text"])
    assert mcp_run_payload["improved"] is True

    r_res = handle_jsonrpc_message(
        {"jsonrpc": "2.0", "id": 4, "method": "resources/read", "params": {"uri": "nanoopc://templates"}}
    )
    assert r_res is not None
    res_templates = json.loads(r_res["result"]["contents"][0]["text"])
    assert len(res_templates) >= 8
