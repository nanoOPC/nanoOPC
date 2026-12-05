from __future__ import annotations

import json
from pathlib import Path

from click.testing import CliRunner
from nanoopc import inspect_layout
from nanoopc.cli import _split_repl_command
from nanoopc.cli import main as cli_main
from nanoopc.mcp_server import handle_jsonrpc_message


def test_cli_describe_layout_segment_solve_and_citations(tmp_path: Path) -> None:
    runner = CliRunner()

    # 1. Self-discovery
    r = runner.invoke(cli_main, ["describe", "--json"])
    assert r.exit_code == 0
    desc = json.loads(r.output)
    assert desc["status"] == "ok"
    assert "solve run" in desc["data"]["commands"]

    # 2. Create & inspect OASIS
    oas_path = tmp_path / "clip.oas"
    r = runner.invoke(cli_main, ["layout", "create", "l_corner", str(oas_path), "--json"])
    assert r.exit_code == 0
    assert oas_path.exists()

    r = runner.invoke(cli_main, ["layout", "inspect", str(oas_path), "--json"])
    assert r.exit_code == 0
    inv = json.loads(r.output)["data"]
    assert inv["format"] == "oasis"

    # 3. Inspect segmentation points & MEPs
    r = runner.invoke(cli_main, ["segment", "inspect", str(oas_path), "--pixel-nm", "8", "--json"])
    assert r.exit_code == 0
    seg_data = json.loads(r.output)["data"]
    assert seg_data["counts"]["segmentation_points"] >= 6
    assert seg_data["counts"]["model_evaluation_points"] >= 6

    # 4. Run solver with OASIS export
    out_dir = tmp_path / "out"
    r = runner.invoke(
        cli_main,
        [
            "solve",
            "run",
            str(oas_path),
            "--solver",
            "mbopc_intensity",
            "--pixel-nm",
            "8",
            "--max-iters",
            "12",
            "--output-dir",
            str(out_dir),
            "--base-name",
            "demo",
            "--embed-printed-contours",
            "--format",
            "oas",
            "--json",
        ],
    )
    assert r.exit_code == 0
    payload = json.loads(r.output)["data"]
    assert payload["improved"] is True
    assert Path(payload["exports"]["comparison_layout"]).exists()
    full_layout = inspect_layout(payload["exports"]["full_layout"])
    layer_ids = {f"{layer['number']}/{layer['datatype']}" for layer in full_layout["layers"]}
    assert {"1/0", "100/0", "900/0", "900/1", "900/2", "900/3", "900/4"} == layer_ids
    assert payload["embedded_contour_layers"] == {"before": "900/0", "after": "900/1"}
    published_summary = json.loads(Path(payload["exports"]["summary_json"]).read_text())
    assert published_summary["embedded_contour_layers"] == payload["embedded_contour_layers"]
    assert payload["opc_review_layers"] == {
        "original_target": "900/2",
        "original_sraf": [],
        "original_srif": [],
        "optimized_mask": "1/0",
        "segmentation_points": "900/3",
        "model_evaluation_points": "900/4",
        "contour_before": "900/0",
        "contour_after": "900/1",
    }
    assert published_summary["opc_review_layers"] == payload["opc_review_layers"]
    contour_path = Path(payload["exports"]["printed_contour_layout"])
    assert contour_path.name == "demo_printed_contours.oas"
    contour_layout = inspect_layout(contour_path)
    assert {(layer["number"], layer["datatype"]) for layer in contour_layout["layers"]} == {
        (1, 0), (9, 0), (10, 0)
    }

    # 5. Citations & BibTeX
    r = runner.invoke(
        cli_main, ["citations", "bibtex", "--keys", "gao2014mosaic,bahnas2006adaptive_sites", "--json"]
    )
    assert r.exit_code == 0
    bibtex = json.loads(r.output)["data"]["bibtex"]
    assert "@inproceedings{gao2014mosaic" in bibtex
    assert "@inproceedings{bahnas2006adaptive_sites" in bibtex


def test_repl_path_tokenization_matches_platform_conventions() -> None:
    assert _split_repl_command(r"load C:\clips\input.oas 1/0", windows=True) == [
        "load", r"C:\clips\input.oas", "1/0"
    ]
    assert _split_repl_command(r'export "\\server\shared layouts\result.oas"', windows=True) == [
        "export", r"\\server\shared layouts\result.oas"
    ]
    assert _split_repl_command(r"load shared\ layouts/input.oas", windows=False) == [
        "load", "shared layouts/input.oas"
    ]


def test_cli_repl_and_batch(tmp_path: Path) -> None:
    runner = CliRunner()
    oas_path = tmp_path / "repl.oas"
    export_path = tmp_path / "repl_compare.oas"
    runner.invoke(cli_main, ["layout", "create", "l_corner", str(oas_path)])

    # Stateful REPL with undo & export
    repl_script = "\n".join(
        [
            f"load {oas_path} 1/0",
            "solver mbopc_intensity",
            "set pixel_nm 8",
            "set max_iters 10",
            "run",
            f"export {export_path}",
            "undo",
            "state",
            "quit",
        ]
    ) + "\n"
    r = runner.invoke(cli_main, ["repl", "--json"], input=repl_script)
    assert r.exit_code == 0
    assert export_path.exists(), r.output

    # JSONL batch execution
    batch_file = tmp_path / "jobs.jsonl"
    batch_file.write_text(
        "\n".join(
            [
                json.dumps({"id": "j1", "op": "inspect_layout", "path": str(oas_path)}),
                json.dumps(
                    {
                        "id": "j2",
                        "op": "run_solver",
                        "path": str(oas_path),
                        "solver": "ilt_mosaic",
                        "solver_config": {"pixel_nm": 8.0, "max_iters": 10},
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    r = runner.invoke(cli_main, ["batch", str(batch_file)])
    assert r.exit_code == 0
    lines = [json.loads(line) for line in r.output.strip().splitlines()]
    assert len(lines) == 2
    assert lines[0]["id"] == "j1" and lines[0]["status"] == "ok"
    assert lines[1]["id"] == "j2" and lines[1]["data"]["improved"] is True


def test_research_strategies_use_the_same_sites_for_inspection_and_opc(tmp_path: Path) -> None:
    runner = CliRunner()
    oas_path = str(tmp_path / "research.oas")
    created = runner.invoke(cli_main, ["layout", "create", "l_corner", oas_path])
    assert created.exit_code == 0, created.output

    shared = [oas_path, "--fragmentation", "diff_opc", "--max-segment-nm", "80", "--pixel-nm", "8", "--json"]
    midpoint = runner.invoke(cli_main, ["segment", "inspect", *shared, "--mep-placement", "fragment_midpoint"])
    assert midpoint.exit_code == 0, midpoint.output
    midpoint_data = json.loads(midpoint.output)["data"]

    baseline_flags = [*shared, "--mep-placement", "baseline_max_epe"]
    solved = runner.invoke(
        cli_main, ["solve", "run", *baseline_flags, "--solver", "mbopc_intensity", "--max-iters", "4", "--include-meps"]
    )
    assert solved.exit_code == 0, solved.output
    result = json.loads(solved.output)["data"]
    assert result["solver_config"]["segmentation"]["fragmentation"] == "diff_opc"
    assert result["solver_config"]["segmentation"]["mep_placement"] == "baseline_max_epe"

    rpc = handle_jsonrpc_message(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "inspect_segmentation_and_meps",
                "arguments": {
                    "path": oas_path,
                    "fragmentation": "diff_opc",
                    "max_segment_nm": 80,
                    "mep_placement": "baseline_max_epe",
                    "pixel_nm": 8,
                },
            },
        }
    )
    assert rpc is not None and not rpc["result"]["isError"]
    baseline_data = json.loads(rpc["result"]["content"][0]["text"])
    assert midpoint_data["segmentation_points"] == baseline_data["segmentation_points"]
    assert baseline_data["segmentation_points"] == result["segmentation"]["segmentation_points"]
    assert midpoint_data["counts"]["segments"] == len(result["meps_before"])

    def locations(points: list[dict]) -> list[tuple]:
        return [(p["id"], p["segment_id"], p["x_nm"], p["y_nm"]) for p in points]

    sites = locations(baseline_data["model_evaluation_points"])
    assert sites == locations(result["meps_before"]) == locations(result["meps_after"])
    assert sites != locations(midpoint_data["model_evaluation_points"])
    for selected, center in zip(result["meps_before"], midpoint_data["model_evaluation_points"], strict=True):
        assert abs(selected["signed_epe_nm"]) >= abs(center["signed_epe_nm"])


def test_mcp_jsonrpc_protocol(tmp_path: Path) -> None:
    init = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init is not None
    assert init["result"]["serverInfo"]["name"] == "nanoopc-mcp"

    tools = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    assert tools is not None
    tool_names = {t["name"] for t in tools["result"]["tools"]}
    assert {"inspect_layout", "inspect_segmentation_and_meps", "run_opc_ilt", "compare_solvers"}.issubset(tool_names)

    oas_path = tmp_path / "mcp_clip.oas"
    create_resp = handle_jsonrpc_message(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "create_canonical_layout",
                "arguments": {"pattern": "l_corner", "output_path": str(oas_path)},
            },
        }
    )
    assert create_resp is not None and not create_resp["result"]["isError"]

    contour_path = tmp_path / "mcp_printed_contours.gds"
    full_path = tmp_path / "mcp_full_with_contours.gds"
    run_resp = handle_jsonrpc_message(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "run_opc_ilt",
                "arguments": {
                    "path": str(oas_path),
                    "solver": "mbopc_epe",
                    "pixel_nm": 8.0,
                    "max_iters": 12,
                    "include_meps": True,
                    "export_printed_contours_path": str(contour_path),
                    "export_replacement_path": str(full_path),
                    "embed_printed_contours": True,
                    "srif_layers": ["100/0"],
                },
            },
        }
    )
    assert run_resp is not None and not run_resp["result"]["isError"]
    result_data = json.loads(run_resp["result"]["content"][0]["text"])
    assert result_data["improved"] is True
    assert len(result_data["meps_after"]) >= 6
    assert result_data["export_printed_contours_path"] == str(contour_path)
    assert inspect_layout(contour_path)["format"] == "gds"
    assert result_data["export_replacement_path"] == str(full_path)
    assert result_data["embedded_contour_layers"] == {"before": "900/0", "after": "900/1"}
    assert result_data["opc_review_layers"]["original_srif"] == ["100/0"]
    assert result_data["opc_review_layers"]["model_evaluation_points"] == "900/4"
    assert {(layer["number"], layer["datatype"]) for layer in inspect_layout(full_path)["layers"]} >= {
        (1, 0), (900, 0), (900, 1)
    }

    res_bib = handle_jsonrpc_message(
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "resources/read",
            "params": {"uri": "nanoopc://citations.bib"},
        }
    )
    assert res_bib is not None
    assert "@article{hopkins1953" in res_bib["result"]["contents"][0]["text"]


def test_cli_and_mcp_share_metrology_and_solver_comparison(tmp_path: Path) -> None:
    runner = CliRunner()
    path = str(tmp_path / "shared.oas")
    assert runner.invoke(cli_main, ["layout", "create", "l_corner", path]).exit_code == 0

    def mcp_call(name: str, **arguments):
        reply = handle_jsonrpc_message(
            {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
             "params": {"name": name, "arguments": {"path": path, **arguments}}}
        )
        assert reply is not None and not reply["result"]["isError"], reply
        return json.loads(reply["result"]["content"][0]["text"])

    cli_inspect = runner.invoke(cli_main, ["segment", "inspect", path, "--json"])
    assert cli_inspect.exit_code == 0, cli_inspect.output
    mcp_inspect = mcp_call("inspect_segmentation_and_meps")
    cli_data = json.loads(cli_inspect.output)["data"]
    assert set(cli_data) - set(mcp_inspect) == {"roi_nm", "counts"}
    assert {key: cli_data[key] for key in mcp_inspect} == mcp_inspect

    solver_ids = ["mbopc_epe", "rule_opc", "mbopc_epe"]
    cli_comparison = runner.invoke(
        cli_main, ["solve", "compare", path, "--solvers", ",".join(solver_ids), "--max-iters", "2", "--json"]
    )
    assert cli_comparison.exit_code == 0, cli_comparison.output
    cli_rows = json.loads(cli_comparison.output)["data"]["results"]
    mcp_rows = mcp_call("compare_solvers", solvers=solver_ids, max_iters=2)["results"]
    assert [row["solver"] for row in mcp_rows] == solver_ids
    assert len(cli_rows) == len(mcp_rows)
    for cli_row, mcp_row in zip(cli_rows, mcp_rows, strict=True):
        assert set(cli_row) - set(mcp_row) == {"display_name", "pvband_before_nm2", "mean_epe_before_nm"}
        mcp_row.pop("runtime_ms")
        assert {key: cli_row[key] for key in mcp_row} == mcp_row
