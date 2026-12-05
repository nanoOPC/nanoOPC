from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from nanoopc import _core
from nanoopc.types import Polygon


def parse_layer_spec(layer: str | tuple[int, int] | Any) -> tuple[int, int]:
    """Parse layer specs from `'67/20'`, `(67, 20)`, or a `layouttk.Layer` object."""
    if isinstance(layer, tuple) and len(layer) == 2:
        return int(layer[0]), int(layer[1])
    if isinstance(layer, str):
        parts = layer.strip().split("/")
        if len(parts) == 1:
            return int(parts[0]), 0
        if len(parts) == 2:
            return int(parts[0]), int(parts[1])
        raise ValueError(f"invalid layer string {layer!r}; expected 'layer/datatype'")
    if hasattr(layer, "number") and hasattr(layer, "datatype"):
        return int(layer.number), int(layer.datatype)
    raise TypeError(f"unsupported layer specification: {layer!r}")


@dataclass
class LayoutClip:
    """Target polygons, context layers, and integer-DBU metadata loaded from OASIS/GDSII or layouttk."""

    top_cell: str
    target_layer: tuple[int, int]
    dbu_nm: float
    target_polygons: list[Polygon]
    roi_nm: dict[str, float]
    source_path: str | None = None
    context_layers: dict[str, list[Polygon]] = field(default_factory=dict)

    def roi_tuple(self) -> tuple[float, float, float, float]:
        return (
            float(self.roi_nm["min_x"]),
            float(self.roi_nm["min_y"]),
            float(self.roi_nm["max_x"]),
            float(self.roi_nm["max_y"]),
        )

    def to_layouttk(self, cell_name: str | None = None) -> Any:
        """Convert this clip into a native `layouttk.Layout` object on its exact integer DBU grid."""
        from layouttk import Layer, Layout, PolygonBatch

        cname = cell_name or self.top_cell
        ly = Layout(cname, dbu_nm=self.dbu_nm)
        ly.add_cell(cname)
        verts, indptr = polygons_to_numpy(self.target_polygons, dbu_nm=self.dbu_nm)
        if len(indptr) > 1:
            PolygonBatch.from_numpy(verts, indptr).add_to(
                ly, cname, Layer(self.target_layer[0], self.target_layer[1])
            )
        return ly


def inspect_layout(path: str | Path) -> dict[str, Any]:
    """Inspect an OASIS (.oas) or GDSII (.gds) file: cells, top_cells, layers, DBU, and layer bounds."""
    return json.loads(_core.inspect_layout_json(str(path)))


def load_layout(
    path: str | Path,
    *,
    top_cell: str | None = None,
    layer: str | tuple[int, int] | Any = (1, 0),
    roi: tuple[float, float, float, float] | None = None,
    include_context: bool = True,
) -> LayoutClip:
    """Load target polygons and optional context layers from an OASIS or GDSII file."""
    num, dt = parse_layer_spec(layer)
    raw = json.loads(
        _core.load_layout_clip_json(str(path), top_cell, num, dt, roi, include_context)
    )
    target_polys: list[Polygon] = [
        [(float(x), float(y)) for x, y in p["points"]] for p in raw["target_polygons"]
    ]
    ctx: dict[str, list[Polygon]] = {}
    for k, plist in raw.get("context_layers", {}).items():
        ctx[k] = [[(float(x), float(y)) for x, y in p["points"]] for p in plist]
    return LayoutClip(
        source_path=raw.get("source_path"),
        top_cell=raw["top_cell"],
        target_layer=(int(raw["target_layer"]["number"]), int(raw["target_layer"]["datatype"])),
        dbu_nm=float(raw["dbu_nm"]),
        target_polygons=target_polys,
        roi_nm=raw["roi_nm"],
        context_layers=ctx,
    )


def create_canonical_layout(
    pattern: str,
    path: str | Path,
    *,
    layer: str | tuple[int, int] | Any = (1, 0),
) -> Path:
    """Create a reproducible canonical OASIS or GDSII teaching/benchmark pattern."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    num, dt = parse_layer_spec(layer)
    _core.create_canonical_layout(pattern, str(out), num, dt)
    return out


def polygons_to_numpy(
    polygons: list[Polygon], dbu_nm: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """Pack polygons into `layouttk.PolygonBatch.from_numpy(vertices, indptr)` int64 DBU format."""
    verts: list[tuple[int, int]] = []
    indptr: list[int] = [0]
    for poly in polygons:
        if len(poly) < 3:
            continue
        for x, y in poly:
            verts.append((round(x / dbu_nm), round(y / dbu_nm)))
        indptr.append(len(verts))
    v_arr = np.asarray(verts, dtype=np.int64).reshape((-1, 2))
    i_arr = np.asarray(indptr, dtype=np.int64)
    return v_arr, i_arr


def polygons_from_numpy(
    vertices: np.ndarray, indptr: np.ndarray, dbu_nm: float = 1.0
) -> list[Polygon]:
    """Unpack `layouttk.PolygonBatch.to_numpy()` `(vertices, indptr)` arrays into nm polygons."""
    polys: list[Polygon] = []
    for i in range(len(indptr) - 1):
        seg = vertices[int(indptr[i]) : int(indptr[i + 1])]
        if len(seg) >= 3:
            polys.append([(float(x) * dbu_nm, float(y) * dbu_nm) for x, y in seg])
    return polys


def from_layouttk(
    layout_obj: Any,
    *,
    top_cell: str | None = None,
    layer: str | tuple[int, int] | Any = (1, 0),
    dbu_nm: float | None = None,
) -> LayoutClip:
    """Build a `LayoutClip` directly from an in-memory `layouttk.Layout` or `layouttk.Region`."""
    from layouttk import Layer, PolygonBatch

    num, dt = parse_layer_spec(layer)
    if hasattr(layout_obj, "cell") and hasattr(layout_obj, "dbu_meters"):
        resolved_dbu = float(dbu_nm if dbu_nm is not None else layout_obj.dbu_meters * 1e9)
        cname = top_cell or layout_obj.top_cells()[0]
        region = layout_obj.cell(cname).region(Layer(num, dt))
        batch = PolygonBatch.from_region(region)
        verts, indptr = batch.to_numpy()
        polys = polygons_from_numpy(verts, indptr, dbu_nm=resolved_dbu)
    else:
        # Assume layouttk.Region or PolygonBatch
        resolved_dbu = float(dbu_nm if dbu_nm is not None else 1.0)
        cname = top_cell or "REGION"
        batch = (
            layout_obj
            if hasattr(layout_obj, "to_numpy")
            else PolygonBatch.from_region(layout_obj)
        )
        verts, indptr = batch.to_numpy()
        polys = polygons_from_numpy(verts, indptr, dbu_nm=resolved_dbu)

    if not polys:
        raise ValueError(f"no polygons found on layer {num}/{dt} in cell {cname!r}")
    xs = [p[0] for poly in polys for p in poly]
    ys = [p[1] for poly in polys for p in poly]
    return LayoutClip(
        source_path=None,
        top_cell=cname,
        target_layer=(num, dt),
        dbu_nm=resolved_dbu,
        target_polygons=polys,
        roi_nm={"min_x": min(xs), "min_y": min(ys), "max_x": max(xs), "max_y": max(ys)},
    )
