from __future__ import annotations

import json
import shlex
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import click

import nanoopc as nopc
from nanoopc._workflows import (
    BUILTIN_SOLVER_IDS,
    FRAGMENTATION_CHOICES,
    MEP_PLACEMENT_CHOICES,
    compare_solvers,
    inspect_target,
    segmentation_options,
)

SCHEMA_VERSION = 1


def _segmentation_flags(command: Callable[..., None]) -> Callable[..., None]:
    command = click.option(
        "--max-segment-nm", type=click.FloatRange(min=5.0),
        help="Main-fragment limit or DiffOPC pitch in nm. The solver default is 60 nm.",
    )(command)
    command = click.option(
        "--mep-placement", type=click.Choice(MEP_PLACEMENT_CHOICES),
        help="How to place model evaluation points. Default: uniform_per_fragment.",
    )(command)
    return click.option(
        "--fragmentation", type=click.Choice(FRAGMENTATION_CHOICES),
        help="How to split target edges. Default: corner_aware.",
    )(command)


def _parse_roi(roi_str: str | None) -> tuple[float, float, float, float] | None:
    if not roi_str:
        return None
    parts = [float(x.strip()) for x in roi_str.split(",")]
    if len(parts) != 4:
        raise click.BadParameter("ROI must be 'min_x,min_y,max_x,max_y' in nm")
    return (parts[0], parts[1], parts[2], parts[3])


def _emit(command: str, data: Any, as_json: bool, text_lines: list[str] | None = None) -> None:
    if as_json:
        envelope = {
            "schema_version": SCHEMA_VERSION,
            "status": "ok",
            "command": command,
            "data": data,
        }
        click.echo(json.dumps(envelope, ensure_ascii=False, indent=2))
    elif text_lines is not None:
        for line in text_lines:
            click.echo(line)
    else:
        click.echo(json.dumps(data, ensure_ascii=False, indent=2))


def _emit_error(command: str, err: Exception, as_json: bool) -> None:
    if as_json:
        click.echo(
            json.dumps(
                {
                    "schema_version": SCHEMA_VERSION,
                    "status": "error",
                    "command": command,
                    "error": {"type": type(err).__name__, "message": str(err)},
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        click.echo(f"Error [{command}]: {err}", err=True)
    sys.exit(1)


def _command_catalog() -> dict[str, Any]:
    segmentation_flags = ["--fragmentation", "--mep-placement", "--max-segment-nm"]
    return {
        "schema_version": SCHEMA_VERSION,
        "name": "nanoopc",
        "version": nopc.__version__,
        "description": "Agent-native computational lithography (OPC & ILT) CLI with JSON envelopes, REPL, batch mode, and MCP server.",
        "commands": {
            "describe": {
                "summary": "Output machine-readable CLI schema for AI agent self-discovery.",
                "args": ["[command]"],
                "options": ["--json"],
            },
            "layout inspect": {
                "summary": "Inspect an OASIS (.oas) or GDSII (.gds) file for cells, layers, DBU, and bounds.",
                "args": ["INPUT_PATH"],
                "options": ["--json"],
            },
            "layout create": {
                "summary": "Generate a canonical OASIS/GDSII teaching or benchmark pattern.",
                "args": ["PATTERN", "OUTPUT_PATH"],
                "options": ["--layer 1/0", "--json"],
                "patterns": ["iso_dense_lines", "l_corner", "t_junction", "sram_clip", "contact_array", "m1_benchmark"],
            },
            "segment inspect": {
                "summary": "Compute edge segments, segmentation points, and initial model evaluation points (MEPs).",
                "args": ["INPUT_PATH"],
                "options": ["--top-cell", "--layer 1/0", "--roi min_x,min_y,max_x,max_y", "--preset arf_193_immersion", "--pixel-nm 6.0", *segmentation_flags, "--json"],
            },
            "solve list": {
                "summary": "List all available built-in Rust and custom Python OPC/ILT solvers with formal citations.",
                "options": ["--json"],
            },
            "template list": {
                "summary": "List paired lithography model + layout benchmark templates with k1 factors and calibrated recipes.",
                "options": ["--json"],
            },
            "template inspect": {
                "summary": "Inspect a paired template's optical/resist recipe and unoptimized baseline printability.",
                "args": ["TEMPLATE_ID"],
                "options": ["--json"],
            },
            "template export": {
                "summary": "Export a paired template's OASIS/GDSII layout and calibrated JSON recipe bundle.",
                "args": ["TEMPLATE_ID", "OUTPUT_DIR"],
                "options": ["--format oas|gds", "--json"],
            },
            "template run": {
                "summary": "Run an OPC/ILT solver directly on a paired (optical model + layout) benchmark template.",
                "args": ["TEMPLATE_ID"],
                "options": ["--solver ilt_mosaic", "--max-iters", "--output-dir", "--json"],
            },
            "solve run": {
                "summary": "Run an OPC or ILT solver and optionally export layouts, printed contours, and metrology reports.",
                "args": ["INPUT_PATH"],
                "options": [
                    "--solver mbopc_epe|mbopc_intensity|rule_opc|ilt_pixel|ilt_mosaic|ilt_levelset",
                    "--preset arf_193_immersion|arf_193_dry|krf_248|gaussian",
                    "--top-cell",
                    "--layer 1/0",
                    "--roi min_x,min_y,max_x,max_y",
                    "--pixel-nm 6.0",
                    "--max-iters 20",
                    *segmentation_flags,
                    "--output-dir DIR",
                    "--base-name NAME",
                    "--format oas|gds",
                    "--embed-opc-review",
                    "--embed-printed-contours",
                    "--sraf-layer LAYER/DATATYPE",
                    "--srif-layer LAYER/DATATYPE",
                    "--include-meps",
                    "--json",
                ],
            },
            "solve tiled": {
                "summary": "Run overlapping layout tiles in parallel, repair seams, and export a stitched mask.",
                "args": ["INPUT_PATH", "OUTPUT_PATH"],
                "options": [
                    "--solver", "--preset", "--top-cell", "--layer", "--pixel-nm",
                    "--max-iters", "--tile-nm", "--overlap-nm", "--heal-nm", "--jobs",
                    *segmentation_flags, "--json",
                ],
            },
            "solve compare": {
                "summary": "Run and quantitatively compare multiple OPC/ILT solvers on the same OASIS/GDSII clip.",
                "args": ["INPUT_PATH"],
                "options": ["--solvers rule_opc,mbopc_epe,mbopc_intensity,ilt_pixel,ilt_mosaic,ilt_levelset", "--preset", "--layer", "--pixel-nm", "--max-iters", *segmentation_flags, "--json"],
            },
            "citations list": {
                "summary": "List peer-reviewed references with verified DOIs and IEEE citations.",
                "options": ["--json"],
            },
            "citations bibtex": {
                "summary": "Export BibTeX entries for all or selected citation keys.",
                "options": ["--keys key1,key2", "--output FILE", "--json"],
            },
            "batch": {
                "summary": "Execute a JSONL stream of agent requests (one JSON response per line).",
                "args": ["JSONL_PATH (or '-' for stdin)"],
            },
            "repl": {
                "summary": "Launch a stateful interactive REPL session (CLI-Anything pattern) with undo/history.",
                "options": ["--json"],
            },
            "mcp": {
                "summary": "Start the Model Context Protocol (MCP) JSON-RPC 2.0 stdio server.",
            },
            "web": {
                "summary": "Open a local OASIS/GDSII layout reviewer with a nanometre ruler.",
                "args": ["[LAYOUT_PATH]"],
                "options": ["--port PORT", "--no-open"],
            },
        },
    }


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(version=nopc.__version__, prog_name="nanoopc")
def main() -> None:
    """nanoOPC — High-performance computational lithography (OPC & ILT) platform."""


@main.command("describe")
@click.argument("target", required=False)
@click.option("--json", "as_json", is_flag=True, help="Output structured JSON schema.")
def cmd_describe(target: str | None, as_json: bool) -> None:
    """Machine-readable CLI self-discovery for AI agents."""
    cat = _command_catalog()
    if target:
        matched = {k: v for k, v in cat["commands"].items() if target in k}
        payload = {"query": target, "commands": matched}
    else:
        payload = cat
    _emit("describe", payload, as_json or True)


@main.group("layout")
def grp_layout() -> None:
    """Inspect and generate OASIS / GDSII layouts via layouttk."""


@grp_layout.command("inspect")
@click.argument("path", type=click.Path(exists=True, dir_okay=False))
@click.option("--json", "as_json", is_flag=True)
def cmd_layout_inspect(path: str, as_json: bool) -> None:
    try:
        inv = nopc.inspect_layout(path)
        layer_list = ", ".join(f"{lyr['number']}/{lyr['datatype']}" for lyr in inv["layers"])
        lines = [
            f"File: {inv['path']} ({inv['format']}, DBU={inv['dbu_nm']} nm)",
            f"Top cells: {', '.join(inv['top_cells'])}",
            f"Layers: {layer_list}",
        ]
        _emit("layout inspect", inv, as_json, lines)
    except Exception as exc:
        _emit_error("layout inspect", exc, as_json)


@grp_layout.command("create")
@click.argument("pattern")
@click.argument("output_path", type=click.Path(dir_okay=False))
@click.option("--layer", default="1/0", show_default=True)
@click.option("--json", "as_json", is_flag=True)
def cmd_layout_create(pattern: str, output_path: str, layer: str, as_json: bool) -> None:
    try:
        out = nopc.create_canonical_layout(pattern, output_path, layer=layer)
        inv = nopc.inspect_layout(out)
        _emit(
            "layout create",
            {"pattern": pattern, "file": str(out), "inventory": inv},
            as_json,
            [f"Created canonical pattern '{pattern}' -> {out} ({inv['format']})"],
        )
    except Exception as exc:
        _emit_error("layout create", exc, as_json)


@main.group("segment")
def grp_segment() -> None:
    """Inspect polygon edge segmentation points and model evaluation points (MEPs)."""


@grp_segment.command("inspect")
@click.argument("path", type=click.Path(exists=True, dir_okay=False))
@click.option("--top-cell", default=None)
@click.option("--layer", default="1/0", show_default=True)
@click.option("--roi", default=None, help="min_x,min_y,max_x,max_y in nm")
@click.option("--preset", default="arf_193_immersion", show_default=True)
@click.option("--pixel-nm", default=6.0, type=float, show_default=True)
@_segmentation_flags
@click.option("--json", "as_json", is_flag=True)
def cmd_segment_inspect(
    path: str,
    top_cell: str | None,
    layer: str,
    roi: str | None,
    preset: str,
    pixel_nm: float,
    fragmentation: str | None,
    mep_placement: str | None,
    max_segment_nm: float | None,
    as_json: bool,
) -> None:
    try:
        clip = nopc.load_layout(path, top_cell=top_cell, layer=layer, roi=_parse_roi(roi))
        data = inspect_target(
            clip, preset=preset, pixel_nm=pixel_nm,
            segmentation=segmentation_options(fragmentation, mep_placement, max_segment_nm),
        )
        counts = data["counts"]
        metrics = data["metrics_unoptimized"]
        lines = [
            f"Cell '{data['top_cell']}' layer {data['layer']}",
            f"Polygons: {counts['polygons']}, Segments: {counts['segments']}, "
            f"Segmentation Points: {counts['segmentation_points']}, MEPs: {counts['model_evaluation_points']}",
            f"Unoptimized: Mean |EPE|={metrics['mean_abs_epe_nm']:.2f} nm, "
            f"Max |EPE|={metrics['max_abs_epe_nm']:.2f} nm, L2={metrics['l2_error_pixels']:.0f} px",
        ]
        _emit("segment inspect", data, as_json, lines)
    except Exception as exc:
        _emit_error("segment inspect", exc, as_json)


@main.group("template")
def grp_template() -> None:
    """List, inspect, export, and run paired (lithography model + layout) benchmark templates."""


@grp_template.command("list")
@click.option("--json", "as_json", is_flag=True)
def cmd_template_list(as_json: bool) -> None:
    templates = [t.to_dict() for t in nopc.list_templates()]
    lines = [
        f"{t['id']:<26} k1={t['k1']:.2f} | {t['node_label']:<36} | {t['display_name']}"
        for t in templates
    ]
    _emit("template list", {"templates": templates}, as_json, lines)


@grp_template.command("inspect")
@click.argument("template_id")
@click.option("--json", "as_json", is_flag=True)
def cmd_template_inspect(template_id: str, as_json: bool) -> None:
    try:
        tpl = nopc.load_template(template_id)
        baseline = tpl.evaluate_baseline()
        payload = {"template": tpl.to_dict(), "baseline": baseline}
        m = baseline["metrics_unoptimized"]
        c = baseline["counts"]
        lines = [
            f"{tpl.id}: {tpl.display_name} ({tpl.node_label})",
            f"Layer {baseline['layer']} | k1={tpl.k1:.3f} | pixel={tpl.pixel_nm:g} nm | "
            f"Polygons={c['polygons']} | MEPs={c['meps']} (crossings={c['meps_with_crossing']})",
            f"Unoptimized: L2={m['l2_error_pixels']:.0f} px | PVBand={m['pvband_nm2']:.0f} nm^2 | "
            f"Mean |EPE|={m['mean_abs_epe_nm']:.2f} nm (viol={m['epe_violations']}/{m['total_meps']})",
        ]
        _emit("template inspect", payload, as_json, lines)
    except Exception as exc:
        _emit_error("template inspect", exc, as_json)


@grp_template.command("export")
@click.argument("template_id")
@click.argument("output_dir", type=click.Path(file_okay=False))
@click.option("--format", "fmt", default="oas", type=click.Choice(["oas", "gds"]), show_default=True)
@click.option("--json", "as_json", is_flag=True)
def cmd_template_export(template_id: str, output_dir: str, fmt: str, as_json: bool) -> None:
    try:
        tpl = nopc.load_template(template_id)
        files = tpl.export_bundle(output_dir, fmt=fmt)
        data = {
            "template_id": tpl.id,
            "layout": str(files["layout"]),
            "recipe": str(files["recipe"]),
        }
        lines = [
            f"Exported template '{tpl.id}':",
            f"  Layout: {files['layout']}",
            f"  Recipe: {files['recipe']}",
        ]
        _emit("template export", data, as_json, lines)
    except Exception as exc:
        _emit_error("template export", exc, as_json)


@grp_template.command("run")
@click.argument("template_id")
@click.option("--solver", default="ilt_mosaic", show_default=True)
@click.option("--max-iters", default=None, type=int)
@click.option("--output-dir", default=None, type=click.Path(file_okay=False))
@click.option("--json", "as_json", is_flag=True)
def cmd_template_run(
    template_id: str,
    solver: str,
    max_iters: int | None,
    output_dir: str | None,
    as_json: bool,
) -> None:
    try:
        tpl = nopc.load_template(template_id)
        overrides = {"max_iters": max_iters} if max_iters is not None else None
        res = tpl.run_solver(solver=solver, solver_overrides=overrides)
        payload = res.summary_dict()
        payload["template_id"] = tpl.id
        payload["k1"] = round(tpl.k1, 4)
        payload["mask_complexity"] = res.mask_complexity()
        if output_dir is not None:
            out_path = Path(output_dir)
            out_path.mkdir(parents=True, exist_ok=True)
            review_path, _ = res.save_opc_review_layout(out_path / f"{tpl.id}_{solver}_review.oas")
            report_path = res.save_report_markdown(out_path / f"{tpl.id}_{solver}_report.md")
            payload["exports"] = {"review_layout": str(review_path), "report": str(report_path)}
        mb, ma = res.metrics_before, res.metrics_after
        cplx = payload["mask_complexity"]
        lines = [
            f"Template '{tpl.id}' ({tpl.node_label}) | Solver '{solver}'",
            f"L2: {mb['l2_error_pixels']:.0f} -> {ma['l2_error_pixels']:.0f} px | "
            f"PVBand: {mb['pvband_nm2']:.0f} -> {ma['pvband_nm2']:.0f} nm^2 | "
            f"Mean |EPE|: {mb['mean_abs_epe_nm']:.2f} -> {ma['mean_abs_epe_nm']:.2f} nm",
            f"Mask: MSA={cplx['min_shape_area_nm2']:.0f} nm^2 | #Shots={cplx['shot_count']} | "
            f"Runtime={res.total_runtime_ms:.1f} ms",
        ]
        _emit("template run", payload, as_json, lines)
    except Exception as exc:
        _emit_error("template run", exc, as_json)


@main.group("solve")
def grp_solve() -> None:
    """Run, list, and compare published-paper OPC and ILT solvers."""


@grp_solve.command("list")
@click.option("--json", "as_json", is_flag=True)
def cmd_solve_list(as_json: bool) -> None:
    solvers = [s.to_dict() for s in nopc.list_solvers()]
    lines = [f"{s['id']:<18} [{s['category']}] {s['display_name']}" for s in solvers]
    _emit("solve list", {"solvers": solvers}, as_json, lines)


@grp_solve.command("run")
@click.argument("path", type=click.Path(exists=True, dir_okay=False))
@click.option("--solver", default="mbopc_epe", show_default=True)
@click.option("--preset", default="arf_193_immersion", show_default=True)
@click.option("--top-cell", default=None)
@click.option("--layer", default="1/0", show_default=True)
@click.option("--roi", default=None, help="min_x,min_y,max_x,max_y in nm")
@click.option("--pixel-nm", default=6.0, type=float, show_default=True)
@click.option("--max-iters", default=20, type=int, show_default=True)
@click.option(
    "--output-dir", default=None, type=click.Path(file_okay=False),
    help="Export layouts, printed contours, and metrology report.",
)
@click.option("--base-name", default="nanoopc_result", show_default=True)
@click.option("--format", "fmt", default="oas", type=click.Choice(["oas", "gds"]), show_default=True)
@click.option(
    "--embed-printed-contours", "--embed-opc-review", is_flag=True,
    help="Add original geometry, markers and contours to the full layout in --output-dir.",
)
@click.option("--sraf-layer", "sraf_layers", multiple=True, help="Label a source polygon layer as original SRAF.")
@click.option("--srif-layer", "srif_layers", multiple=True, help="Label a source polygon layer as original SRIF.")
@click.option("--include-meps", is_flag=True, help="Include full MEP & segmentation arrays in JSON output.")
@_segmentation_flags
@click.option("--json", "as_json", is_flag=True)
def cmd_solve_run(
    path: str,
    solver: str,
    preset: str,
    top_cell: str | None,
    layer: str,
    roi: str | None,
    pixel_nm: float,
    max_iters: int,
    output_dir: str | None,
    base_name: str,
    fmt: str,
    embed_printed_contours: bool,
    sraf_layers: tuple[str, ...],
    srif_layers: tuple[str, ...],
    include_meps: bool,
    fragmentation: str | None,
    mep_placement: str | None,
    max_segment_nm: float | None,
    as_json: bool,
) -> None:
    try:
        export_review = embed_printed_contours or bool(sraf_layers or srif_layers)
        if export_review and not output_dir:
            raise click.BadParameter("requires --output-dir", param_hint="--embed-opc-review")
        clip = nopc.load_layout(path, top_cell=top_cell, layer=layer, roi=_parse_roi(roi))
        solver_config: dict[str, Any] = {"pixel_nm": pixel_nm, "max_iters": max_iters}
        segmentation = segmentation_options(fragmentation, mep_placement, max_segment_nm)
        if segmentation:
            solver_config["segmentation"] = segmentation
        res = nopc.run_solver(
            clip,
            solver=solver,
            optical=preset,
            solver_config=solver_config,
        )
        exports: dict[str, str] = {}
        embedded_layers: dict[str, str] = {}
        review_layers: dict[str, Any] = {}
        if output_dir:
            out_dir = Path(output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            full_path = out_dir / f"{base_name}_full.{fmt}"
            if export_review:
                full_p, review_layers = res.save_opc_review_layout(
                    full_path, sraf_layers=sraf_layers, srif_layers=srif_layers
                )
                embedded_layers = {
                    "before": review_layers["contour_before"], "after": review_layers["contour_after"]
                }
            else:
                full_p = res.save_replacement_layout(full_path)
            cmp_p = res.save_comparison_layout(out_dir / f"{base_name}_compare.{fmt}")
            contour_p = res.save_printed_contour_layout(out_dir / f"{base_name}_printed_contours.{fmt}")
            md_p = res.save_report_markdown(out_dir / f"{base_name}_report.md")
            json_p = out_dir / f"{base_name}_summary.json"
            summary = res.summary_dict(include_meps=True, include_segmentation=True)
            if embedded_layers:
                summary["embedded_contour_layers"] = embedded_layers
                summary["opc_review_layers"] = review_layers
            json_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            exports = {
                "full_layout": str(full_p),
                "comparison_layout": str(cmp_p),
                "printed_contour_layout": str(contour_p),
                "report_markdown": str(md_p),
                "summary_json": str(json_p),
            }

        data = res.summary_dict(include_meps=include_meps, include_segmentation=include_meps)
        if exports:
            data["exports"] = exports
        if embedded_layers:
            data["embedded_contour_layers"] = embedded_layers
            data["opc_review_layers"] = review_layers
        mb, ma = res.metrics_before, res.metrics_after
        lines = [
            f"Solver: {res.solver_metadata.display_name} ({res.solver_metadata.id})",
            f"L2 Error: {mb['l2_error_pixels']:.0f} -> {ma['l2_error_pixels']:.0f} px",
            f"PVBand:   {mb['pvband_nm2']:.0f} -> {ma['pvband_nm2']:.0f} nm^2",
            f"Mean EPE: {mb['mean_abs_epe_nm']:.2f} -> {ma['mean_abs_epe_nm']:.2f} nm "
            f"(violations {mb['epe_violations']} -> {ma['epe_violations']})",
            f"Runtime:  {res.total_runtime_ms:.1f} ms | Stop: {res.stop_reason}",
        ]
        if exports:
            lines.append(f"Exported: {exports['comparison_layout']}")
            lines.append(f"Printed contours: {exports['printed_contour_layout']}")
        if embedded_layers:
            lines.append(
                f"Full layout: {exports['full_layout']} "
                f"(original target {review_layers['original_target']}, "
                f"mask {review_layers['optimized_mask']}, "
                f"printed before {embedded_layers['before']}, after {embedded_layers['after']})"
            )
        _emit("solve run", data, as_json, lines)
    except Exception as exc:
        _emit_error("solve run", exc, as_json)


@grp_solve.command("tiled")
@click.argument("path", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.argument("output", type=click.Path(dir_okay=False, path_type=Path))
@click.option("--solver", default="mbopc_epe", type=click.Choice(BUILTIN_SOLVER_IDS), show_default=True)
@click.option("--preset", default="arf_193_immersion", show_default=True)
@click.option("--top-cell", default=None)
@click.option("--layer", default="1/0", show_default=True)
@click.option("--pixel-nm", default=6.0, type=float, show_default=True)
@click.option("--max-iters", default=20, type=click.IntRange(min=0), show_default=True)
@click.option("--tile-nm", default=2000.0, type=float, show_default=True, help="Maximum tile core size in nm.")
@click.option("--overlap-nm", default=200.0, type=float, show_default=True, help="Layout context on each side of a core.")
@click.option("--heal-nm", default=48.0, type=float, show_default=True, help="Repair half-width in nm. Zero disables repair.")
@click.option("--jobs", type=click.IntRange(min=1), help="Shared CPU worker budget.")
@_segmentation_flags
@click.option("--json", "as_json", is_flag=True)
def cmd_solve_tiled(
    path: Path, output: Path, solver: str, preset: str, top_cell: str | None, layer: str,
    pixel_nm: float, max_iters: int, tile_nm: float, overlap_nm: float, heal_nm: float,
    jobs: int | None, fragmentation: str | None, mep_placement: str | None,
    max_segment_nm: float | None, as_json: bool,
) -> None:
    """Solve one full layout cell as overlapping tiles and write the stitched mask."""
    try:
        seam_report = output.with_suffix(".tiling.json")
        if seam_report.resolve() == path.resolve():
            raise ValueError("The seam report would overwrite the source layout")
        config: dict[str, Any] = {"pixel_nm": pixel_nm, "max_iters": max_iters}
        if segmentation := segmentation_options(fragmentation, mep_placement, max_segment_nm):
            config["segmentation"] = segmentation
        result = nopc.run_tiled_solver(
            path, output, top_cell=top_cell, layer=layer, solver=solver, optical=preset,
            solver_config=config,
            tiling={"tile_size_nm": tile_nm, "overlap_nm": overlap_nm, "heal_nm": heal_nm, "jobs": jobs},
        )
        result["report_path"] = str(seam_report.resolve())
        seam_report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        tiling_report = result["tiling"]
        repaired = sum(seam["repaired"] for seam in tiling_report["seams"])
        _emit("solve tiled", result, as_json, [
            f"Corrected mask: {result['output_path']}",
            f"Tiles solved: {tiling_report['solved_tiles']}/{tiling_report['tile_count']}",
            f"Seam regions repaired: {repaired}/{len(tiling_report['seams'])}",
            f"Seam report: {result['report_path']}",
        ])
    except Exception as exc:
        _emit_error("solve tiled", exc, as_json)


@grp_solve.command("compare")
@click.argument("path", type=click.Path(exists=True, dir_okay=False))
@click.option(
    "--solvers",
    default=",".join(BUILTIN_SOLVER_IDS),
    show_default=True,
)
@click.option("--preset", default="arf_193_immersion", show_default=True)
@click.option("--top-cell", default=None)
@click.option("--layer", default="1/0", show_default=True)
@click.option("--pixel-nm", default=8.0, type=float, show_default=True)
@click.option("--max-iters", default=16, type=int, show_default=True)
@_segmentation_flags
@click.option("--json", "as_json", is_flag=True)
def cmd_solve_compare(
    path: str,
    solvers: str,
    preset: str,
    top_cell: str | None,
    layer: str,
    pixel_nm: float,
    max_iters: int,
    fragmentation: str | None,
    mep_placement: str | None,
    max_segment_nm: float | None,
    as_json: bool,
) -> None:
    try:
        clip = nopc.load_layout(path, top_cell=top_cell, layer=layer)
        solver_ids = [s.strip() for s in solvers.split(",") if s.strip()]
        segmentation = segmentation_options(fragmentation, mep_placement, max_segment_nm)
        rows = compare_solvers(
            clip, solver_ids, preset=preset, pixel_nm=pixel_nm, max_iters=max_iters,
            segmentation=segmentation,
        )
        lines = [
            f"{'Solver':<18} {'L2_before':>9} {'L2_after':>9} {'PVB_after':>10} {'EPE_after':>10} {'Time(ms)':>9}"
        ]
        for row in rows:
            lines.append(
                f"{row['solver']:<18} {row['l2_before_px']:>9.0f} {row['l2_after_px']:>9.0f} "
                f"{row['pvband_after_nm2']:>10.0f} {row['mean_epe_after_nm']:>9.2f}nm "
                f"{row['runtime_ms']:>9.1f}"
            )
            row["runtime_ms"] = round(row["runtime_ms"], 2)
        data = {"layout": path, "preset": preset, "results": rows}
        if segmentation:
            data["segmentation_config"] = segmentation
        _emit("solve compare", data, as_json, lines)
    except Exception as exc:
        _emit_error("solve compare", exc, as_json)


@main.group("citations")
def grp_citations() -> None:
    """List formal IEEE citations and export BibTeX bibliography."""


@grp_citations.command("list")
@click.option("--json", "as_json", is_flag=True)
def cmd_citations_list(as_json: bool) -> None:
    cites = [c.to_dict() for c in nopc.list_citations()]
    lines = [f"[{c['key']}] {c['ieee']}" for c in cites]
    _emit("citations list", {"citations": cites}, as_json, lines)


@grp_citations.command("bibtex")
@click.option("--keys", default=None, help="Comma-separated citation keys")
@click.option("--output", default=None, type=click.Path(dir_okay=False))
@click.option("--json", "as_json", is_flag=True)
def cmd_citations_bibtex(keys: str | None, output: str | None, as_json: bool) -> None:
    key_list = [k.strip() for k in keys.split(",") if k.strip()] if keys else None
    bib = nopc.export_bibtex(key_list)
    if output:
        Path(output).write_text(bib + "\n", encoding="utf-8")
    _emit("citations bibtex", {"bibtex": bib, "output": output}, as_json, [bib])


def _dispatch_batch_request(req: dict[str, Any]) -> dict[str, Any]:
    req_id = req.get("id")
    op = str(req.get("op", ""))
    try:
        if op == "inspect_layout":
            data = nopc.inspect_layout(req["path"])
        elif op == "create_canonical":
            out = nopc.create_canonical_layout(
                req["pattern"], req["output_path"], layer=req.get("layer", "1/0")
            )
            data = {"file": str(out)}
        elif op == "list_solvers":
            data = {"solvers": [s.to_dict() for s in nopc.list_solvers()]}
        elif op == "run_solver":
            clip = nopc.load_layout(
                req["path"],
                top_cell=req.get("top_cell"),
                layer=req.get("layer", "1/0"),
                roi=tuple(req["roi"]) if req.get("roi") else None,
            )
            res = nopc.run_solver(
                clip,
                solver=req.get("solver", "mbopc_epe"),
                optical=req.get("optical", "arf_193_immersion"),
                solver_config=req.get("solver_config"),
            )
            data = res.summary_dict(
                include_meps=bool(req.get("include_meps", False)),
                include_segmentation=bool(req.get("include_segmentation", False)),
            )
            if req.get("export_compare"):
                p = res.save_comparison_layout(req["export_compare"])
                data["export_compare"] = str(p)
        else:
            raise ValueError(f"unsupported batch op: {op!r}")
        return {"schema_version": SCHEMA_VERSION, "id": req_id, "status": "ok", "data": data}
    except Exception as exc:
        return {
            "schema_version": SCHEMA_VERSION,
            "id": req_id,
            "status": "error",
            "error": {"type": type(exc).__name__, "message": str(exc)},
        }


@main.command("batch")
@click.argument("jsonl_path")
def cmd_batch(jsonl_path: str) -> None:
    """Execute a JSONL stream of agent requests (pass '-' for stdin)."""
    if jsonl_path == "-":
        for line in sys.stdin:
            stripped = line.strip()
            if stripped:
                click.echo(json.dumps(_dispatch_batch_request(json.loads(stripped)), ensure_ascii=False))
        return
    with open(jsonl_path, encoding="utf-8") as stream:
        for line in stream:
            stripped = line.strip()
            if stripped:
                click.echo(json.dumps(_dispatch_batch_request(json.loads(stripped)), ensure_ascii=False))


def _split_repl_command(line: str, *, windows: bool) -> list[str]:
    lexer = shlex.shlex(line, posix=True)
    lexer.whitespace_split = True
    lexer.commenters = ""
    if windows:
        lexer.escape = ""  # Keep Windows path separators while still honoring quotes.
    return list(lexer)


@main.command("repl")
@click.option("--json", "as_json", is_flag=True, help="Emit structured JSON responses per REPL command.")
def cmd_repl(as_json: bool) -> None:
    """Stateful interactive REPL session (CLI-Anything harness pattern) with history & undo."""
    session: dict[str, Any] = {
        "clip": None,
        "preset": "arf_193_immersion",
        "solver": "mbopc_epe",
        "pixel_nm": 6.0,
        "max_iters": 20,
        "results": [],
    }
    if not as_json:
        click.echo("nanoOPC Interactive REPL (type 'help' for commands, 'quit' to exit)")

    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        try:
            tokens = _split_repl_command(line, windows=sys.platform == "win32")
        except ValueError as exc:
            _emit("repl", {"error": str(exc)}, as_json, [f"Parse error: {exc}"])
            continue
        cmd = tokens[0].lower()
        args = tokens[1:]

        if cmd in ("quit", "exit"):
            _emit("repl quit", {"bye": True}, as_json, ["Bye."])
            break
        elif cmd == "help":
            help_data = {
                "commands": [
                    "load <path> [layer=1/0] [top_cell]",
                    "preset <arf_193_immersion|arf_193_dry|krf_248|gaussian>",
                    "solver <rule_opc|mbopc_epe|mbopc_intensity|ilt_pixel|ilt_mosaic|ilt_levelset>",
                    "set <pixel_nm|max_iters> <value>",
                    "run",
                    "undo",
                    "export <output.oas>",
                    "state",
                    "quit",
                ]
            }
            _emit("repl help", help_data, as_json, help_data["commands"])
        elif cmd == "load" and args:
            try:
                p = args[0]
                lyr = args[1] if len(args) > 1 else "1/0"
                tc = args[2] if len(args) > 2 else None
                session["clip"] = nopc.load_layout(p, top_cell=tc, layer=lyr)
                _emit(
                    "repl load",
                    {
                        "source": p,
                        "top_cell": session["clip"].top_cell,
                        "polygons": len(session["clip"].target_polygons),
                    },
                    as_json,
                    [f"Loaded {p} ({len(session['clip'].target_polygons)} polygons)"],
                )
            except Exception as exc:
                _emit("repl load", {"error": str(exc)}, as_json, [f"Error: {exc}"])
        elif cmd == "preset" and args:
            session["preset"] = args[0]
            _emit("repl preset", {"preset": session["preset"]}, as_json, [f"Preset -> {args[0]}"])
        elif cmd == "solver" and args:
            session["solver"] = args[0]
            _emit("repl solver", {"solver": session["solver"]}, as_json, [f"Solver -> {args[0]}"])
        elif cmd == "set" and len(args) == 2:
            if args[0] == "pixel_nm":
                session["pixel_nm"] = float(args[1])
            elif args[0] == "max_iters":
                session["max_iters"] = int(args[1])
            _emit("repl set", {args[0]: session.get(args[0])}, as_json, [f"{args[0]} = {args[1]}"])
        elif cmd == "run":
            if session["clip"] is None:
                _emit("repl run", {"error": "no layout loaded"}, as_json, ["Error: load a layout first"])
                continue
            res = nopc.run_solver(
                session["clip"],
                solver=session["solver"],
                optical=session["preset"],
                solver_config={"pixel_nm": session["pixel_nm"], "max_iters": session["max_iters"]},
            )
            session["results"].append(res)
            _emit(
                "repl run",
                res.summary_dict(),
                as_json,
                [
                    f"Done ({res.solver_metadata.id}): L2 {res.metrics_before['l2_error_pixels']:.0f} -> "
                    f"{res.metrics_after['l2_error_pixels']:.0f} px, "
                    f"Mean EPE {res.metrics_before['mean_abs_epe_nm']:.2f} -> {res.metrics_after['mean_abs_epe_nm']:.2f} nm"
                ],
            )
        elif cmd == "undo":
            if session["results"]:
                popped = session["results"].pop()
                _emit(
                    "repl undo",
                    {"undone_solver": popped.solver_metadata.id, "remaining": len(session["results"])},
                    as_json,
                    [f"Undone run ({popped.solver_metadata.id}); {len(session['results'])} result(s) left."],
                )
            else:
                _emit("repl undo", {"undone": None}, as_json, ["Nothing to undo."])
        elif cmd == "export" and args:
            if not session["results"]:
                _emit("repl export", {"error": "no result to export"}, as_json, ["Error: run a solver first"])
                continue
            out = session["results"][-1].save_comparison_layout(args[0])
            _emit("repl export", {"file": str(out)}, as_json, [f"Exported comparison OASIS -> {out}"])
        elif cmd == "state":
            st = {
                "loaded": session["clip"].source_path if session["clip"] else None,
                "preset": session["preset"],
                "solver": session["solver"],
                "pixel_nm": session["pixel_nm"],
                "max_iters": session["max_iters"],
                "history_len": len(session["results"]),
            }
            _emit("repl state", st, as_json)
        else:
            _emit("repl", {"error": f"unknown command: {cmd}"}, as_json, [f"Unknown command: {cmd}"])


@main.command("mcp")
def cmd_mcp() -> None:
    """Launch the Model Context Protocol (MCP) stdio server."""
    from nanoopc.mcp_server import main as mcp_main

    mcp_main()


@main.command("gui")
@click.argument("layout_path", required=False, type=click.Path(exists=True, dir_okay=False))
def cmd_gui(layout_path: str | None) -> None:
    """Launch the pure-Rust native cross-platform GUI (`nanoopc-gui`)."""
    import shutil
    import subprocess

    repo_bin = Path(__file__).resolve().parents[2] / "target" / "release" / "nanoopc-gui"
    exe = str(repo_bin) if repo_bin.exists() else shutil.which("nanoopc-gui")
    if not exe:
        click.echo(
            "Pure-Rust GUI binary not found. Build it with:\n"
            "  cargo build --release -p nanoopc-gui",
            err=True,
        )
        sys.exit(1)
    cmd = [exe] + ([layout_path] if layout_path else [])
    subprocess.Popen(cmd)


@main.command("web")
@click.argument("layout_path", required=False, type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--port", default=0, type=click.IntRange(0, 65535), help="Local port. Zero selects an available port.")
@click.option("--no-open", is_flag=True, help="Print the URL without opening a browser.")
def cmd_web(layout_path: Path | None, port: int, no_open: bool) -> None:
    """Review an OASIS or GDSII layout in a local browser."""
    from contextlib import suppress
    from tempfile import TemporaryDirectory
    from webbrowser import open as open_browser

    from nanoopc.web_review import ReviewServer

    with TemporaryDirectory(prefix="nanoopc-web-") as scratch:
        try:
            server = ReviewServer(port, Path(scratch), layout_path)
        except (OSError, ValueError) as err:
            raise click.ClickException(str(err)) from err
        with server:
            click.echo(f"nanoOPC layout review at {server.url}")
            if not no_open:
                open_browser(server.url)
            with suppress(KeyboardInterrupt):
                server.serve_forever()


if __name__ == "__main__":
    main()
