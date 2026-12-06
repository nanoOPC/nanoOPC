from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from nanoopc import _core

Polygon = list[tuple[float, float]]
FloatArray2D = NDArray[np.float64]


@dataclass(frozen=True)
class PaperCitation:
    key: str
    authors: str
    title: str
    venue: str
    year: int
    pages: str | None
    doi: str | None
    url: str | None
    bibtex: str
    role: str

    def to_ieee(self) -> str:
        s = f'{self.authors}, "{self.title}," {self.venue}'
        if self.pages:
            s += f", pp. {self.pages}"
        s += f", {self.year}."
        if self.doi:
            s += f" DOI: {self.doi}."
        return s

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> PaperCitation:
        return cls(
            key=d["key"],
            authors=d["authors"],
            title=d["title"],
            venue=d["venue"],
            year=int(d["year"]),
            pages=d.get("pages"),
            doi=d.get("doi"),
            url=d.get("url"),
            bibtex=d["bibtex"],
            role=d.get("role", ""),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "authors": self.authors,
            "title": self.title,
            "venue": self.venue,
            "year": self.year,
            "pages": self.pages,
            "doi": self.doi,
            "url": self.url,
            "ieee": self.to_ieee(),
            "bibtex": self.bibtex,
            "role": self.role,
        }


@dataclass(frozen=True)
class SolverMetadata:
    id: str
    display_name: str
    category: str
    summary_en: str
    summary_zh: str
    formulation: str
    citations: list[PaperCitation]
    is_builtin: bool = True

    @classmethod
    def from_dict(cls, d: dict[str, Any], is_builtin: bool = True) -> SolverMetadata:
        return cls(
            id=d["id"],
            display_name=d["display_name"],
            category=d["category"],
            summary_en=d["summary_en"],
            summary_zh=d["summary_zh"],
            formulation=d["formulation"],
            citations=[PaperCitation.from_dict(c) for c in d.get("citations", [])],
            is_builtin=is_builtin,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "display_name": self.display_name,
            "category": self.category,
            "summary_en": self.summary_en,
            "summary_zh": self.summary_zh,
            "formulation": self.formulation,
            "is_builtin": self.is_builtin,
            "citations": [c.to_dict() for c in self.citations],
        }


@dataclass
class RunResult:
    """Complete OPC/ILT optimization result shared identically by Python SDK, CLI, MCP, and GUI."""

    solver_metadata: SolverMetadata
    optical_params: dict[str, Any]
    solver_config: dict[str, Any]
    grid: dict[str, Any]
    roi_nm: dict[str, float]
    socs_summary: dict[str, Any]
    segmentation: dict[str, Any]
    original_polygons: list[Polygon]
    optimized_polygons: list[Polygon]
    nominal_contour_before: list[Polygon]
    nominal_contour_after: list[Polygon]
    outer_contour_after: list[Polygon]
    inner_contour_after: list[Polygon]
    target_raster: FloatArray2D
    optimized_mask_continuous: FloatArray2D
    optimized_mask_binary: FloatArray2D
    aerial_before: FloatArray2D
    aerial_after: FloatArray2D
    aerial_corners_after: list[FloatArray2D]
    meps_before: list[dict[str, Any]]
    meps_after: list[dict[str, Any]]
    metrics_before: dict[str, Any]
    metrics_after: dict[str, Any]
    mrc_report: dict[str, Any]
    history: list[dict[str, Any]]
    best_iteration: int
    total_runtime_ms: float
    improved: bool
    stop_reason: str
    source_path: str | None = None
    top_cell: str | None = None
    target_layer: tuple[int, int] = (1, 0)
    dbu_nm: float = 1.0
    context_layers: dict[str, list[Polygon]] = field(default_factory=dict)

    @classmethod
    def from_native(
        cls,
        native: _core.NativeRunResult,
        *,
        source_path: str | None = None,
        top_cell: str | None = None,
        target_layer: tuple[int, int] = (1, 0),
        dbu_nm: float = 1.0,
        context_layers: dict[str, list[Polygon]] | None = None,
    ) -> RunResult:
        summary = json.loads(native.summary_json())
        return cls(
            solver_metadata=SolverMetadata.from_dict(summary["solver_metadata"], is_builtin=True),
            optical_params=summary["optical_params"],
            solver_config=summary["solver_config"],
            grid=summary["grid"],
            roi_nm=summary["roi_nm"],
            socs_summary=summary["socs_summary"],
            segmentation=json.loads(native.segmentation_json()),
            original_polygons=native.original_polygons(),
            optimized_polygons=native.optimized_polygons(),
            nominal_contour_before=native.nominal_contour_before(),
            nominal_contour_after=native.nominal_contour_after(),
            outer_contour_after=native.outer_contour_after(),
            inner_contour_after=native.inner_contour_after(),
            target_raster=np.asarray(native.target_raster(), dtype=np.float64),
            optimized_mask_continuous=np.asarray(native.optimized_mask_continuous(), dtype=np.float64),
            optimized_mask_binary=np.asarray(native.optimized_mask_binary(), dtype=np.float64),
            aerial_before=np.asarray(native.aerial_before(), dtype=np.float64),
            aerial_after=np.asarray(native.aerial_after(), dtype=np.float64),
            aerial_corners_after=[
                np.asarray(arr, dtype=np.float64) for arr in native.aerial_corners_after()
            ],
            meps_before=json.loads(native.meps_before_json()),
            meps_after=json.loads(native.meps_after_json()),
            metrics_before=summary["metrics_before"],
            metrics_after=summary["metrics_after"],
            mrc_report=summary["mrc_report"],
            history=summary["history"],
            best_iteration=int(summary["best_iteration"]),
            total_runtime_ms=float(summary["total_runtime_ms"]),
            improved=bool(summary["improved"]),
            stop_reason=str(summary["stop_reason"]),
            source_path=source_path,
            top_cell=top_cell,
            target_layer=target_layer,
            dbu_nm=dbu_nm,
            context_layers=context_layers or {},
        )

    @property
    def segmentation_points(self) -> list[dict[str, Any]]:
        return list(self.segmentation.get("segmentation_points", []))

    @property
    def segments(self) -> list[dict[str, Any]]:
        return list(self.segmentation.get("segments", []))

    def mask_complexity(self) -> dict[str, Any]:
        """Measure paper-standard mask manufacturability (MSA, MSD, #Shots, islands, perimeter)."""
        from nanoopc.ops import mask_complexity

        return mask_complexity(self.optimized_mask_binary, float(self.grid["pixel_nm"]))

    def summary_dict(self, include_meps: bool = False, include_segmentation: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "solver": self.solver_metadata.to_dict(),
            "optical_params": self.optical_params,
            "solver_config": self.solver_config,
            "grid": self.grid,
            "roi_nm": self.roi_nm,
            "socs_summary": self.socs_summary,
            "counts": {
                "original_polygons": len(self.original_polygons),
                "optimized_polygons": len(self.optimized_polygons),
                "segments": len(self.segments),
                "segmentation_points": len(self.segmentation_points),
                "model_evaluation_points": len(self.meps_after),
            },
            "metrics_before": self.metrics_before,
            "metrics_after": self.metrics_after,
            "mrc_report": self.mrc_report,
            "best_iteration": self.best_iteration,
            "total_runtime_ms": round(self.total_runtime_ms, 3),
            "improved": self.improved,
            "stop_reason": self.stop_reason,
            "history": self.history,
        }
        if include_segmentation:
            payload["segmentation"] = {
                "segments": self.segments,
                "segmentation_points": self.segmentation_points,
            }
        if include_meps:
            payload["meps_before"] = self.meps_before
            payload["meps_after"] = self.meps_after
        return payload

    def save_comparison_layout(
        self,
        path: str | Path,
        cell_name: str = "NANOOPC_COMPARE",
        layer_map: dict[str, dict[str, int]] | None = None,
    ) -> Path:
        """Write an OASIS (.oas) or GDSII (.gds) file with original, optimized mask, contours,
        segmentation point markers, and model evaluation point markers on distinct layers."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        seg_pts = [(float(p["x_nm"]), float(p["y_nm"])) for p in self.segmentation_points]
        mep_pts = [(float(m["x_nm"]), float(m["y_nm"])) for m in self.meps_after]
        _core.save_comparison_layout(
            str(out),
            cell_name,
            float(self.dbu_nm),
            self.original_polygons,
            self.optimized_polygons,
            self.nominal_contour_after,
            self.outer_contour_after,
            self.inner_contour_after,
            seg_pts,
            mep_pts,
            json.dumps(layer_map) if layer_map is not None else None,
        )
        return out

    def save_printed_contour_layout(
        self, path: str | Path, *, dbu_nm: float | None = None
    ) -> Path:
        """Write target (1/0), nominal print before (9/0) and after (10/0) OPC.

        Uses the saved aerial fields and the run's nominal resist threshold.
        The export uses source DBU unless an explicit DBU in nm is supplied.
        """
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        _core.save_printed_contour_layout(
            str(out),
            float(self.dbu_nm if dbu_nm is None else dbu_nm),
            self.original_polygons,
            *self._printed_contour_inputs(),
        )
        return out

    def _printed_contour_inputs(self) -> tuple[str, str, FloatArray2D, FloatArray2D]:
        return json.dumps(self.grid), json.dumps(self.optical_params), self.aerial_before, self.aerial_after

    def save_mask_layout(
        self,
        path: str | Path,
        cell_name: str | None = None,
        layer: tuple[int, int] | None = None,
    ) -> Path:
        """Write optimized mask polygons to an OASIS (.oas) or GDSII (.gds) file."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        lyr = layer or self.target_layer
        _core.save_polygons_layout(
            str(out),
            cell_name or self.top_cell or "OPC_MASK",
            int(lyr[0]),
            int(lyr[1]),
            self.optimized_polygons,
            float(self.dbu_nm),
        )
        return out

    def save_replacement_layout_with_contours(
        self, path: str | Path
    ) -> tuple[Path, dict[str, str]]:
        """Export an OPC review layout and return the two nominal contour layer IDs."""
        out, layers = self.save_opc_review_layout(path)
        return out, {"before": layers["contour_before"], "after": layers["contour_after"]}

    def save_opc_review_layout(
        self,
        path: str | Path,
        *,
        sraf_layers: tuple[str, ...] = (),
        srif_layers: tuple[str, ...] = (),
    ) -> tuple[Path, dict[str, Any]]:
        """Write original geometry, the OPC mask, markers, and printed contours together.

        Assist polygons retain their source layer IDs. Explicit layer IDs such as
        "31/0" override layer names in the source OASIS. The returned layer map
        uses "layer/datatype" strings and lists the original SRAF and SRIF layers.
        """
        from nanoopc.layout import parse_layer_spec

        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        source = (self.source_path, self._roi_tuple()) if self.source_path and self.top_cell else None
        raw_layers = _core.save_opc_review_layout(
            str(out),
            self.top_cell or "OPC_MASK",
            self.target_layer,
            float(self.dbu_nm),
            self.optimized_polygons,
            *self._printed_contour_inputs(),
            (
                self.original_polygons,
                [(float(point["x_nm"]), float(point["y_nm"])) for point in self.segmentation_points],
                [(float(point["x_nm"]), float(point["y_nm"])) for point in self.meps_after],
            ),
            ([parse_layer_spec(layer) for layer in sraf_layers],
             [parse_layer_spec(layer) for layer in srif_layers]),
            source=source,
        )

        def layer_id(layer: dict[str, int]) -> str:
            return f"{layer['number']}/{layer['datatype']}"

        layers = {
            role: [layer_id(item) for item in layer] if isinstance(layer, list) else layer_id(layer)
            for role, layer in json.loads(raw_layers).items()
            if layer is not None
        }
        return out, layers

    def _roi_tuple(self) -> tuple[float, float, float, float]:
        return (
            float(self.roi_nm["min_x"]),
            float(self.roi_nm["min_y"]),
            float(self.roi_nm["max_x"]),
            float(self.roi_nm["max_y"]),
        )

    def save_replacement_layout(self, path: str | Path) -> Path:
        """Replace only the ROI target layer inside the original source OASIS/GDSII layout."""
        if not self.source_path or not self.top_cell:
            return self.save_mask_layout(path)
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        _core.save_replacement_layout(
            self.source_path,
            str(out),
            self.top_cell,
            int(self.target_layer[0]),
            int(self.target_layer[1]),
            self._roi_tuple(),
            self.optimized_polygons,
        )
        return out

    def save_report_markdown(self, path: str | Path) -> Path:
        """Write a reproducible Markdown + IEEE citation summary report."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        mb = self.metrics_before
        ma = self.metrics_after
        lines = [
            f"# nanoOPC Run Report — `{self.solver_metadata.id}`",
            "",
            f"- **Solver**: {self.solver_metadata.display_name} (`{self.solver_metadata.id}`)",
            f"- **Runtime**: {self.total_runtime_ms:.1f} ms ({len(self.history) - 1} iterations, best={self.best_iteration})",
            f"- **Stop Reason**: `{self.stop_reason}`",
            f"- **MRC Passed**: `{self.mrc_report.get('passed')}`",
            "",
            "## Metrology Comparison",
            "",
            f"EPE tolerance: {ma.get('epe_tolerance_nm', self.solver_config.get('epe_tolerance_nm', 4.0)):g} nm.",
            "",
            "| Metric | Before | After | Delta |",
            "| --- | ---: | ---: | ---: |",
            f"| L2 Error (px) | {mb['l2_error_pixels']:.1f} | {ma['l2_error_pixels']:.1f} | {ma['l2_error_pixels'] - mb['l2_error_pixels']:+.1f} |",
            f"| L2 Error (nm²) | {mb['l2_error_nm2']:.1f} | {ma['l2_error_nm2']:.1f} | {ma['l2_error_nm2'] - mb['l2_error_nm2']:+.1f} |",
            f"| PVBand (nm²) | {mb['pvband_nm2']:.1f} | {ma['pvband_nm2']:.1f} | {ma['pvband_nm2'] - mb['pvband_nm2']:+.1f} |",
            f"| Mean \\|EPE\\| (nm) | {mb['mean_abs_epe_nm']:.2f} | {ma['mean_abs_epe_nm']:.2f} | {ma['mean_abs_epe_nm'] - mb['mean_abs_epe_nm']:+.2f} |",
            f"| Max \\|EPE\\| (nm) | {mb['max_abs_epe_nm']:.2f} | {ma['max_abs_epe_nm']:.2f} | {ma['max_abs_epe_nm'] - mb['max_abs_epe_nm']:+.2f} |",
            f"| P95 \\|EPE\\| (nm) | {mb['p95_abs_epe_nm']:.2f} | {ma['p95_abs_epe_nm']:.2f} | {ma['p95_abs_epe_nm'] - mb['p95_abs_epe_nm']:+.2f} |",
            f"| EPE Violations | {mb['epe_violations']} / {mb['total_meps']} | {ma['epe_violations']} / {ma['total_meps']} | {ma['epe_violations'] - mb['epe_violations']:+d} |",
            f"| Mean NILS | {mb['mean_nils']:.2f} | {ma['mean_nils']:.2f} | {ma['mean_nils'] - mb['mean_nils']:+.2f} |",
            "",
            "## References",
            "",
        ]
        for c in self.solver_metadata.citations:
            lines.append(f"- [{c.key}] {c.to_ieee()}")
        out.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return out
