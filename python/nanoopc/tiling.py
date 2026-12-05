"""Run built-in OPC/ILT solvers over a selected layout cell using small FFT grids."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from nanoopc import _core
from nanoopc.layout import parse_layer_spec
from nanoopc.models import optical_preset
from nanoopc.solvers import default_solver_config


def run_tiled_solver(
    path: str | Path,
    output_path: str | Path,
    *,
    top_cell: str | None = None,
    layer: str | tuple[int, int] = "1/0",
    solver: str = "mbopc_epe",
    optical: dict[str, Any] | str = "arf_193_immersion",
    solver_config: dict[str, Any] | None = None,
    tiling: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write a stitched OASIS/GDSII mask and return its local seam metrology."""
    source, output = Path(path).resolve(), Path(output_path).resolve()
    if source == output:
        raise ValueError("Choose a different output path for the corrected layout")
    config = default_solver_config(solver)
    config.update(solver_config or {})
    config["solver"] = solver
    optics = optical_preset(optical) if isinstance(optical, str) else optical
    output.parent.mkdir(parents=True, exist_ok=True)
    # Keep the final path untouched until the complete layout has been written.
    with TemporaryDirectory(prefix=".nanoopc-", dir=output.parent) as scratch:
        temporary = Path(scratch) / output.name
        report = json.loads(_core.run_tiled_layout_json(
            (str(source), top_cell, parse_layer_spec(layer)),
            str(temporary),
            json.dumps(optics),
            json.dumps(config),
            json.dumps(tiling or {}),
        ))
        temporary.replace(output)
    report["output_path"] = str(output)
    return report
