"""nanoOPC: Modern high-performance computational lithography (OPC & ILT) platform.

Rust numerical core (`nanoopc._core`) + `layouttk`-compatible OASIS/GDSII I/O +
clean-room peer-reviewed OPC & ILT solvers + AI-agent CLI/MCP + cross-platform GUI.
"""

from nanoopc._core import __version__
from nanoopc.callbacks import EdgeIteration, PixelIteration, Segment, run_ilt, run_opc
from nanoopc.layout import (
    LayoutClip,
    create_canonical_layout,
    from_layouttk,
    inspect_layout,
    load_layout,
    parse_layer_spec,
    polygons_from_numpy,
    polygons_to_numpy,
)
from nanoopc.models import OPTICAL_PRESETS, OpticalModel, make_torch_litho_layer, optical_preset
from nanoopc.solvers import (
    BaseSolver,
    default_solver_config,
    export_bibtex,
    list_citations,
    list_solvers,
    reconstruct_polygons,
    register_solver,
    run_solver,
    segment_polygons,
)
from nanoopc.tiling import run_tiled_solver
from nanoopc.types import PaperCitation, RunResult, SolverMetadata

__all__ = [
    "__version__",
    "OPTICAL_PRESETS",
    "BaseSolver",
    "EdgeIteration",
    "LayoutClip",
    "OpticalModel",
    "PaperCitation",
    "PixelIteration",
    "RunResult",
    "Segment",
    "SolverMetadata",
    "create_canonical_layout",
    "default_solver_config",
    "export_bibtex",
    "from_layouttk",
    "inspect_layout",
    "list_citations",
    "list_solvers",
    "load_layout",
    "make_torch_litho_layer",
    "optical_preset",
    "parse_layer_spec",
    "polygons_from_numpy",
    "polygons_to_numpy",
    "reconstruct_polygons",
    "register_solver",
    "run_ilt",
    "run_opc",
    "run_solver",
    "run_tiled_solver",
    "segment_polygons",
]
