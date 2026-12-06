"""Standard Model Context Protocol (MCP) JSON-RPC 2.0 stdio server for nanoOPC.

Allows AI agents (Claude Code, Codex, Cursor, Antigravity, OpenClaw) to directly inspect OASIS
layouts, inspect segmentation points & model evaluation points (MEPs), run peer-reviewed OPC/ILT
solvers, compare solvers, retrieve formal academic citations, and export OASIS outputs.
"""

from __future__ import annotations

import json
import sys
from typing import Any

import nanoopc as nopc
from nanoopc._workflows import (
    BUILTIN_SOLVER_IDS,
    FRAGMENTATION_CHOICES,
    MEP_PLACEMENT_CHOICES,
    compare_solvers,
    inspect_target,
    segmentation_options,
)

PROTOCOL_VERSION = "2024-11-05"

SEGMENTATION_PROPERTIES = {
    "fragmentation": {"type": "string", "enum": list(FRAGMENTATION_CHOICES)},
    "mep_placement": {"type": "string", "enum": list(MEP_PLACEMENT_CHOICES)},
    "max_segment_nm": {"type": "number", "minimum": 5.0},
}

TOOLS: list[dict[str, Any]] = [
    {
        "name": "inspect_layout",
        "description": "Inspect an OASIS (.oas) or GDSII (.gds) layout file for top cells, layers, DBU, and layer bounds.",
        "inputSchema": {
            "type": "object",
            "properties": {"path": {"type": "string", "description": "Absolute or workspace path to .oas/.gds file"}},
            "required": ["path"],
        },
    },
    {
        "name": "create_canonical_layout",
        "description": "Generate a canonical teaching/benchmark OASIS or GDSII layout pattern.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "pattern": {
                    "type": "string",
                    "enum": ["iso_dense_lines", "l_corner", "t_junction", "sram_clip", "contact_array", "m1_benchmark"],
                },
                "output_path": {"type": "string"},
                "layer": {"type": "string", "default": "1/0"},
            },
            "required": ["pattern", "output_path"],
        },
    },
    {
        "name": "list_solvers",
        "description": "List all available built-in Rust and custom Python OPC/ILT solvers with formal academic citations.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "list_templates",
        "description": "List paired lithography model + layout benchmark templates (32nm M1, 70nm Via Quasar, Dipole Iso-Dense, SKY130 KrF/VTR, canonical).",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "inspect_template",
        "description": "Inspect a paired (optical model + layout) benchmark template and measure its unoptimized baseline printability.",
        "inputSchema": {
            "type": "object",
            "properties": {"template_id": {"type": "string"}},
            "required": ["template_id"],
        },
    },
    {
        "name": "run_template",
        "description": "Run a built-in OPC/ILT solver directly on a calibrated paired (optical model + layout) template.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "template_id": {"type": "string"},
                "solver": {
                    "type": "string",
                    "enum": list(BUILTIN_SOLVER_IDS),
                    "default": "ilt_mosaic",
                },
                "max_iters": {"type": "integer"},
            },
            "required": ["template_id"],
        },
    },
    {
        "name": "get_citations",
        "description": "Retrieve verified IEEE references and BibTeX bibliography for nanoOPC models and solvers.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "keys": {"type": "array", "items": {"type": "string"}},
                "format": {"type": "string", "enum": ["json", "bibtex"], "default": "json"},
            },
        },
    },
    {
        "name": "inspect_segmentation_and_meps",
        "description": "Compute edge segments, segmentation points, and initial model evaluation points (MEPs) with intensity, NILS, and signed EPE.",
        "inputSchema": {
            "type": "object",
            "properties": {
                **SEGMENTATION_PROPERTIES,
                "path": {"type": "string"},
                "top_cell": {"type": "string"},
                "layer": {"type": "string", "default": "1/0"},
                "preset": {"type": "string", "default": "arf_193_immersion"},
                "pixel_nm": {"type": "number", "default": 6.0},
            },
            "required": ["path"],
        },
    },
    {
        "name": "run_opc_ilt",
        "description": "Run a peer-reviewed OPC or ILT solver on an OASIS/GDSII layout and optionally export comparison & replacement OASIS files.",
        "inputSchema": {
            "type": "object",
            "properties": {
                **SEGMENTATION_PROPERTIES,
                "path": {"type": "string"},
                "solver": {
                    "type": "string",
                    "enum": list(BUILTIN_SOLVER_IDS),
                    "default": "mbopc_epe",
                },
                "preset": {"type": "string", "default": "arf_193_immersion"},
                "top_cell": {"type": "string"},
                "layer": {"type": "string", "default": "1/0"},
                "pixel_nm": {"type": "number", "default": 6.0},
                "max_iters": {"type": "integer", "default": 20},
                "export_comparison_path": {"type": "string"},
                "export_printed_contours_path": {
                    "type": "string",
                    "description": "Write target (1/0) and nominal print before (9/0) and after (10/0) OPC to .oas or .gds.",
                },
                "export_replacement_path": {"type": "string"},
                "embed_printed_contours": {
                    "type": "boolean",
                    "default": False,
                    "description": "Write original geometry, markers and contours into export_replacement_path.",
                },
                "sraf_layers": {
                    "type": "array", "items": {"type": "string"},
                    "description": "Source layer/datatype IDs for original SRAF polygons.",
                },
                "srif_layers": {
                    "type": "array", "items": {"type": "string"},
                    "description": "Source layer/datatype IDs for original SRIF polygons.",
                },
                "include_meps": {"type": "boolean", "default": False},
            },
            "required": ["path"],
        },
    },
    {
        "name": "compare_solvers",
        "description": "Benchmark multiple OPC/ILT solvers side-by-side on the same OASIS/GDSII layout and return L2, PVBand, EPE, and runtime comparison.",
        "inputSchema": {
            "type": "object",
            "properties": {
                **SEGMENTATION_PROPERTIES,
                "path": {"type": "string"},
                "solvers": {
                    "type": "array",
                    "items": {"type": "string"},
                    "default": list(BUILTIN_SOLVER_IDS),
                },
                "preset": {"type": "string", "default": "arf_193_immersion"},
                "layer": {"type": "string", "default": "1/0"},
                "pixel_nm": {"type": "number", "default": 8.0},
                "max_iters": {"type": "integer", "default": 16},
            },
            "required": ["path"],
        },
    },
]

RESOURCES: list[dict[str, Any]] = [
    {
        "uri": "nanoopc://presets",
        "name": "Optical Model Presets",
        "description": "Physical DUV/KrF/Gaussian optical and resist presets.",
        "mimeType": "application/json",
    },
    {
        "uri": "nanoopc://templates",
        "name": "Paired Lithography Model + Layout Templates",
        "description": "Calibrated optical/resist models paired with CD-matched OASIS layouts.",
        "mimeType": "application/json",
    },
    {
        "uri": "nanoopc://citations.bib",
        "name": "nanoOPC Academic Bibliography (BibTeX)",
        "description": "Complete verified BibTeX bibliography for all models and solvers.",
        "mimeType": "text/plain",
    },
]


def _call_tool(name: str, args: dict[str, Any]) -> Any:
    if name == "inspect_layout":
        return nopc.inspect_layout(args["path"])
    if name == "create_canonical_layout":
        out = nopc.create_canonical_layout(
            args["pattern"], args["output_path"], layer=args.get("layer", "1/0")
        )
        return {"file": str(out), "inventory": nopc.inspect_layout(out)}
    if name == "list_solvers":
        return {"solvers": [s.to_dict() for s in nopc.list_solvers()]}
    if name == "list_templates":
        return {"templates": [t.to_dict() for t in nopc.list_templates()]}
    if name == "inspect_template":
        tpl = nopc.load_template(args["template_id"])
        return {"template": tpl.to_dict(), "baseline": tpl.evaluate_baseline()}
    if name == "run_template":
        tpl = nopc.load_template(args["template_id"])
        overrides = {"max_iters": int(args["max_iters"])} if args.get("max_iters") is not None else None
        res = tpl.run_solver(solver=args.get("solver", "ilt_mosaic"), solver_overrides=overrides)
        out = res.summary_dict()
        out["template_id"] = tpl.id
        out["k1"] = round(tpl.k1, 4)
        out["mask_complexity"] = res.mask_complexity()
        return out
    if name == "get_citations":
        keys = args.get("keys")
        if args.get("format") == "bibtex":
            return {"bibtex": nopc.export_bibtex(keys)}
        cites = nopc.list_citations()
        if keys:
            key_set = set(keys)
            cites = [c for c in cites if c.key in key_set]
        return {"citations": [c.to_dict() for c in cites]}
    segmentation = segmentation_options(
        args.get("fragmentation"), args.get("mep_placement"), args.get("max_segment_nm")
    )
    if name == "inspect_segmentation_and_meps":
        clip = nopc.load_layout(
            args["path"], top_cell=args.get("top_cell"), layer=args.get("layer", "1/0")
        )
        data = inspect_target(
            clip,
            preset=args.get("preset", "arf_193_immersion"),
            pixel_nm=float(args.get("pixel_nm", 6.0)),
            segmentation=segmentation,
        )
        return {key: value for key, value in data.items() if key not in {"roi_nm", "counts"}}
    if name == "run_opc_ilt":
        sraf_layers = args.get("sraf_layers", ())
        srif_layers = args.get("srif_layers", ())
        export_review = args.get("embed_printed_contours", False) or bool(sraf_layers or srif_layers)
        replacement_path = args.get("export_replacement_path")
        if export_review and not replacement_path:
            raise ValueError("OPC review export requires export_replacement_path")
        clip = nopc.load_layout(
            args["path"], top_cell=args.get("top_cell"), layer=args.get("layer", "1/0")
        )
        solver_config: dict[str, Any] = {
            "pixel_nm": float(args.get("pixel_nm", 6.0)),
            "max_iters": int(args.get("max_iters", 20)),
        }
        if segmentation:
            solver_config["segmentation"] = segmentation
        res = nopc.run_solver(
            clip,
            solver=args.get("solver", "mbopc_epe"),
            optical=args.get("preset", "arf_193_immersion"),
            solver_config=solver_config,
        )
        out = res.summary_dict(
            include_meps=bool(args.get("include_meps", False)),
            include_segmentation=bool(args.get("include_meps", False)),
        )
        if args.get("export_comparison_path"):
            out["export_comparison_path"] = str(
                res.save_comparison_layout(args["export_comparison_path"])
            )
        if args.get("export_printed_contours_path"):
            out["export_printed_contours_path"] = str(
                res.save_printed_contour_layout(args["export_printed_contours_path"])
            )
        if replacement_path:
            if export_review:
                path, layers = res.save_opc_review_layout(
                    replacement_path, sraf_layers=sraf_layers, srif_layers=srif_layers
                )
                out["opc_review_layers"] = layers
                out["embedded_contour_layers"] = {
                    "before": layers["contour_before"], "after": layers["contour_after"]
                }
            else:
                path = res.save_replacement_layout(replacement_path)
            out["export_replacement_path"] = str(path)
        return out
    if name == "compare_solvers":
        clip = nopc.load_layout(args["path"], layer=args.get("layer", "1/0"))
        solvers = args.get("solvers", BUILTIN_SOLVER_IDS)
        if solvers == []:
            return {"layout": args["path"], "results": []}
        rows = compare_solvers(
            clip,
            solvers,
            preset=args.get("preset", "arf_193_immersion"),
            pixel_nm=float(args.get("pixel_nm", 8.0)),
            max_iters=int(args.get("max_iters", 16)),
            segmentation=segmentation,
        )
        cli_fields = {"display_name", "pvband_before_nm2", "mean_epe_before_nm"}
        for row in rows:
            row["runtime_ms"] = round(row["runtime_ms"], 2)
        data = {
            "layout": args["path"],
            "results": [{key: val for key, val in row.items() if key not in cli_fields} for row in rows],
        }
        if segmentation:
            data["segmentation_config"] = segmentation
        return data
    raise ValueError(f"unknown MCP tool: {name!r}")


def handle_jsonrpc_message(msg: dict[str, Any]) -> dict[str, Any] | None:
    """Process one MCP JSON-RPC 2.0 request and return a response dict (or None for notifications)."""
    method = msg.get("method", "")
    req_id = msg.get("id")
    params = msg.get("params") or {}

    if method == "notifications/initialized":
        return None

    try:
        if method == "initialize":
            result = {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}, "resources": {}},
                "serverInfo": {"name": "nanoopc-mcp", "version": nopc.__version__},
            }
        elif method == "tools/list":
            result = {"tools": TOOLS}
        elif method == "tools/call":
            tool_name = params["name"]
            tool_args = params.get("arguments") or {}
            payload = _call_tool(tool_name, tool_args)
            result = {
                "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False, indent=2)}],
                "isError": False,
            }
        elif method == "resources/list":
            result = {"resources": RESOURCES}
        elif method == "resources/read":
            uri = params["uri"]
            if uri == "nanoopc://presets":
                text = json.dumps(
                    {p: nopc.optical_preset(p) for p in nopc.OPTICAL_PRESETS}, indent=2
                )
                mime = "application/json"
            elif uri == "nanoopc://templates":
                text = json.dumps([t.to_dict() for t in nopc.list_templates()], ensure_ascii=False, indent=2)
                mime = "application/json"
            elif uri == "nanoopc://citations.bib":
                text = nopc.export_bibtex()
                mime = "text/plain"
            else:
                raise ValueError(f"unknown resource URI: {uri!r}")
            result = {"contents": [{"uri": uri, "mimeType": mime, "text": text}]}
        elif method == "ping":
            result = {}
        else:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            }
        return {"jsonrpc": "2.0", "id": req_id, "result": result}
    except Exception as exc:
        if method == "tools/call":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps({"error": str(exc)})}],
                    "isError": True,
                },
            }
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32000, "message": str(exc)},
        }


def main() -> None:
    """Run newline-delimited JSON-RPC 2.0 MCP server on stdin/stdout."""
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as exc:
            resp = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"Parse error: {exc}"},
            }
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
            continue
        resp = handle_jsonrpc_message(msg)
        if resp is not None:
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
