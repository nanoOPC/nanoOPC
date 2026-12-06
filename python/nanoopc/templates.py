"""Paired lithography model + layout benchmark templates for reproducible OPC/ILT research.

Each :class:`BenchmarkTemplate` bundles a physically calibrated optical/resist/process-window
model with a CD-matched layout (clean-room synthetic 32 nm Metal/Via clips, canonical
teaching patterns, or Apache-2.0 SKY130 standard cells), simulation grid, MRC rules,
segmentation recipe, and verified citations.
"""

from __future__ import annotations

import json
import tempfile
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from nanoopc import _core
from nanoopc.callbacks import (
    EdgeIteration,
    InitialMaskInput,
    Objective,
    PixelIteration,
    run_ilt,
    run_opc,
)
from nanoopc.layout import LayoutClip, create_canonical_layout, load_layout
from nanoopc.models import OpticalModel, optical_preset
from nanoopc.solvers import ProgressCallback, list_citations, run_solver
from nanoopc.types import PaperCitation, Polygon, RunResult

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _citations_map() -> dict[str, PaperCitation]:
    return {c.key: c for c in list_citations()}


def _paper_citation(
    *,
    key: str,
    authors: str,
    title: str,
    venue: str,
    year: int,
    pages: str | None,
    doi: str,
    url: str,
    bibtex: str,
    role: str,
) -> PaperCitation:
    return PaperCitation(
        key=key,
        authors=authors,
        title=title,
        venue=venue,
        year=year,
        pages=pages,
        doi=doi,
        url=url,
        bibtex=bibtex,
        role=role,
    )


def _polygon_bounds(polygons: list[Polygon]) -> dict[str, float]:
    xs = [x for poly in polygons for x, _ in poly]
    ys = [y for poly in polygons for _, y in poly]
    if not xs:
        return {"min_x": 0.0, "min_y": 0.0, "max_x": 0.0, "max_y": 0.0}
    return {"min_x": min(xs), "min_y": min(ys), "max_x": max(xs), "max_y": max(ys)}


def _deep_merge(base: dict[str, Any], overrides: dict[str, Any] | None) -> dict[str, Any]:
    out = deepcopy(base)
    if not overrides:
        return out
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = deepcopy(value)
    return out


@dataclass(frozen=True)
class BenchmarkTemplate:
    """Physically calibrated pairing of a lithography model and a matched layout clip."""

    id: str
    display_name: str
    node_label: str
    summary_en: str
    summary_zh: str
    optical_params: dict[str, Any]
    pixel_nm: float
    halo_nm: float
    reference_cd_nm: float
    epe_tolerance_nm: float
    min_width_nm: float = 28.0
    min_space_nm: float = 28.0
    layer: tuple[int, int] = (1, 0)
    top_cell: str | None = None
    roi_nm: tuple[float, float, float, float] | None = None
    dbu_nm: float = 1.0
    segmentation: dict[str, Any] = field(default_factory=dict)
    recommended_solvers: tuple[str, ...] = ("mbopc_intensity", "ilt_mosaic", "ilt_levelset")
    citations: tuple[PaperCitation, ...] = ()
    polygons: tuple[tuple[tuple[float, float], ...], ...] | None = None
    canonical_pattern: str | None = None
    layout_path: str | Path | None = None

    def __post_init__(self) -> None:
        sources = sum(x is not None for x in (self.polygons, self.canonical_pattern, self.layout_path))
        if sources != 1:
            raise ValueError(
                f"Template '{self.id}' must specify exactly one of polygons, canonical_pattern, or layout_path."
            )

    @property
    def k1(self) -> float:
        """Rayleigh resolution factor ``k1 = CD * NA / wavelength`` for this paired recipe."""
        wl = float(self.optical_params["wavelength_nm"])
        na = float(self.optical_params["na"])
        return self.reference_cd_nm * na / wl

    def optical_config(self, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
        """Return a deep copy of the paired optical/resist/corner configuration."""
        return _deep_merge(self.optical_params, overrides)

    def solver_config(self, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
        """Return matched grid, metrology, MRC, and segmentation solver settings."""
        base: dict[str, Any] = {
            "pixel_nm": float(self.pixel_nm),
            "halo_nm": float(self.halo_nm),
            "reference_cd_nm": float(self.reference_cd_nm),
            "epe_tolerance_nm": float(self.epe_tolerance_nm),
            "min_width_nm": float(self.min_width_nm),
            "min_space_nm": float(self.min_space_nm),
        }
        if self.segmentation:
            base["segmentation"] = deepcopy(self.segmentation)
        return _deep_merge(base, overrides)

    def is_available(self) -> bool:
        """Return True if the backing layout asset can be loaded in this environment."""
        if self.layout_path is None:
            return True
        return self._resolve_layout_path().is_file()

    def _resolve_layout_path(self) -> Path:
        assert self.layout_path is not None
        p = Path(self.layout_path)
        if p.is_absolute():
            return p
        candidate = _REPO_ROOT / p
        return candidate if candidate.exists() else p

    def load_clip(self) -> LayoutClip:
        """Load or materialize the paired :class:`LayoutClip` on its exact layer and ROI."""
        if self.polygons is not None:
            polys: list[Polygon] = [[(float(x), float(y)) for x, y in poly] for poly in self.polygons]
            roi = (
                {
                    "min_x": float(self.roi_nm[0]),
                    "min_y": float(self.roi_nm[1]),
                    "max_x": float(self.roi_nm[2]),
                    "max_y": float(self.roi_nm[3]),
                }
                if self.roi_nm is not None
                else _polygon_bounds(polys)
            )
            return LayoutClip(
                source_path=None,
                top_cell=self.top_cell or self.id.upper(),
                target_layer=self.layer,
                dbu_nm=float(self.dbu_nm),
                roi_nm=roi,
                target_polygons=polys,
                context_layers={},
            )
        if self.canonical_pattern is not None:
            with tempfile.TemporaryDirectory(prefix="nanoopc_tpl_") as tmp:
                oas_path = Path(tmp) / f"{self.canonical_pattern}.oas"
                create_canonical_layout(self.canonical_pattern, oas_path, layer=self.layer)
                clip = load_layout(
                    oas_path,
                    top_cell=self.top_cell,
                    layer=self.layer,
                    roi=self.roi_nm,
                    include_context=False,
                )
                clip.source_path = None
                return clip
        path = self._resolve_layout_path()
        if not path.is_file():
            raise FileNotFoundError(
                f"Template '{self.id}' layout file not found at '{path}'. "
                "Run from a nanoOPC source checkout or export/register a local path."
            )
        return load_layout(
            path,
            top_cell=self.top_cell,
            layer=self.layer,
            roi=self.roi_nm,
        )

    def build_model(
        self,
        *,
        pixel_nm: float | None = None,
        halo_nm: float | None = None,
        optical_overrides: dict[str, Any] | None = None,
    ) -> OpticalModel:
        """Construct the paired :class:`OpticalModel` calibrated to this template's ROI."""
        clip = self.load_clip()
        return OpticalModel(
            clip.roi_tuple(),
            pixel_nm=float(self.pixel_nm if pixel_nm is None else pixel_nm),
            halo_nm=float(self.halo_nm if halo_nm is None else halo_nm),
            params=self.optical_config(optical_overrides),
        )

    def evaluate_baseline(
        self,
        *,
        optical_overrides: dict[str, Any] | None = None,
        solver_overrides: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Measure unoptimized printability (L2, PVBand, EPE, NILS, crossings) for this pairing."""
        clip = self.load_clip()
        cfg = self.solver_config(solver_overrides)
        model = OpticalModel(
            clip.roi_tuple(),
            pixel_nm=float(cfg["pixel_nm"]),
            halo_nm=float(cfg["halo_nm"]),
            params=self.optical_config(optical_overrides),
        )
        seg, target = model.prepare_target(
            clip.target_polygons,
            cfg.get("segmentation"),
            epe_tolerance_nm=float(cfg["epe_tolerance_nm"]),
            reference_cd_nm=float(cfg["reference_cd_nm"]),
        )
        metrics, meps, _ = model.evaluate_mask(
            target,
            target,
            seg,
            epe_tolerance_nm=float(cfg["epe_tolerance_nm"]),
            reference_cd_nm=float(cfg["reference_cd_nm"]),
        )
        crossings = sum(site["printed_point_nm"] is not None for site in meps)
        return {
            "template_id": self.id,
            "node_label": self.node_label,
            "k1": round(self.k1, 4),
            "layer": f"{self.layer[0]}/{self.layer[1]}",
            "roi_nm": clip.roi_nm,
            "grid": model.grid,
            "counts": {
                "polygons": len(clip.target_polygons),
                "segments": len(seg["segments"]),
                "meps": len(meps),
                "meps_with_crossing": crossings,
            },
            "metrics_unoptimized": metrics,
        }

    def run_solver(
        self,
        solver: str = "ilt_mosaic",
        *,
        optical_overrides: dict[str, Any] | None = None,
        solver_overrides: dict[str, Any] | None = None,
        progress_cb: ProgressCallback | None = None,
    ) -> RunResult:
        """Run any built-in Rust or registered Python solver on this paired template."""
        return run_solver(
            self.load_clip(),
            solver=solver,
            optical=self.optical_config(optical_overrides),
            solver_config=self.solver_config(solver_overrides),
            progress_cb=progress_cb,
        )

    def run_opc(
        self,
        update: Callable[[EdgeIteration], Any] | None = None,
        *,
        iterations: int | None = None,
        optical_overrides: dict[str, Any] | None = None,
        solver_overrides: dict[str, Any] | None = None,
        objective: Objective | None = None,
        keep_best: bool = True,
        progress_cb: ProgressCallback | None = None,
        initial_bias_nm: float | Any = 0.0,
        stop_on_tolerance: bool = True,
        enforce_mrc: bool = True,
        name: str | None = None,
        citations: list[PaperCitation] | None = None,
    ) -> RunResult:
        """Run a custom edge-based OPC callback on this paired template."""
        return run_opc(
            self.load_clip(),
            update,
            iterations=iterations,
            optical=self.optical_config(optical_overrides),
            solver_config=self.solver_config(solver_overrides),
            objective=objective,
            keep_best=keep_best,
            progress_cb=progress_cb,
            initial_bias_nm=initial_bias_nm,
            epe_tolerance_nm=self.epe_tolerance_nm,
            stop_on_tolerance=stop_on_tolerance,
            enforce_mrc=enforce_mrc,
            name=name,
            citations=citations,
        )

    def run_ilt(
        self,
        update: Callable[[PixelIteration], Any],
        *,
        iterations: int | None = None,
        optical_overrides: dict[str, Any] | None = None,
        solver_overrides: dict[str, Any] | None = None,
        objective: Objective | None = None,
        keep_best: bool = True,
        progress_cb: ProgressCallback | None = None,
        initial_mask: InitialMaskInput | None = None,
        name: str | None = None,
        citations: list[PaperCitation] | None = None,
    ) -> RunResult:
        """Run a custom pixel/level-set ILT callback on this paired template."""
        return run_ilt(
            self.load_clip(),
            update,
            iterations=iterations,
            optical=self.optical_config(optical_overrides),
            solver_config=self.solver_config(solver_overrides),
            objective=objective,
            keep_best=keep_best,
            progress_cb=progress_cb,
            initial_mask=initial_mask,
            name=name,
            citations=citations,
        )

    def export_bundle(self, output_dir: str | Path, *, fmt: str = "oas") -> dict[str, Path]:
        """Export paired layout (`.oas`/`.gds`) and JSON optical/metrology recipe to disk."""
        ext = fmt.lstrip(".").lower()
        if ext not in ("oas", "gds"):
            raise ValueError("fmt must be 'oas' or 'gds'.")
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        clip = self.load_clip()
        layout_out = out_dir / f"{self.id}.{ext}"
        _core.save_polygons_layout(
            str(layout_out),
            clip.top_cell or self.id.upper(),
            int(self.layer[0]),
            int(self.layer[1]),
            clip.target_polygons,
            float(clip.dbu_nm),
        )
        recipe_out = out_dir / f"{self.id}_recipe.json"
        payload = self.to_dict()
        payload["layout_file"] = layout_out.name
        payload["roi_nm"] = clip.roi_nm
        recipe_out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return {"layout": layout_out, "recipe": recipe_out}

    def to_dict(self) -> dict[str, Any]:
        """Serialize template metadata, paired optical recipe, and citations for CLI/MCP."""
        return {
            "id": self.id,
            "display_name": self.display_name,
            "node_label": self.node_label,
            "summary_en": self.summary_en,
            "summary_zh": self.summary_zh,
            "k1": round(self.k1, 4),
            "layer": f"{self.layer[0]}/{self.layer[1]}",
            "top_cell": self.top_cell,
            "available": self.is_available(),
            "optical_params": self.optical_config(),
            "solver_config": self.solver_config(),
            "recommended_solvers": list(self.recommended_solvers),
            "citations": [c.to_dict() for c in self.citations],
        }


# ---------------------------------------------------------------------------
# Clean-room built-in paired (lithography model + layout) templates
# ---------------------------------------------------------------------------

_ICCAD13_STYLE_M1_POLYGONS: tuple[tuple[tuple[float, float], ...], ...] = (
    ((0.0, 0.0), (56.0, 0.0), (56.0, 224.0), (224.0, 224.0), (224.0, 280.0), (0.0, 280.0)),
    ((124.0, 0.0), (180.0, 0.0), (180.0, 156.0), (124.0, 156.0)),
    ((292.0, 40.0), (348.0, 40.0), (348.0, 200.0), (476.0, 200.0), (476.0, 256.0), (292.0, 256.0)),
    ((60.0, 356.0), (360.0, 356.0), (360.0, 412.0), (60.0, 412.0)),
    ((428.0, 324.0), (484.0, 324.0), (484.0, 468.0), (428.0, 468.0)),
)

_VIA_70NM_ARRAY_POLYGONS: tuple[tuple[tuple[float, float], ...], ...] = (
    ((0.0, 0.0), (70.0, 0.0), (70.0, 70.0), (0.0, 70.0)),
    ((150.0, 0.0), (220.0, 0.0), (220.0, 70.0), (150.0, 70.0)),
    ((300.0, 0.0), (370.0, 0.0), (370.0, 70.0), (300.0, 70.0)),
    ((75.0, 150.0), (145.0, 150.0), (145.0, 220.0), (75.0, 220.0)),
    ((225.0, 150.0), (295.0, 150.0), (295.0, 220.0), (225.0, 220.0)),
    ((0.0, 300.0), (70.0, 300.0), (70.0, 370.0), (0.0, 370.0)),
    ((300.0, 300.0), (370.0, 300.0), (370.0, 370.0), (300.0, 370.0)),
)


def _build_builtin_templates() -> dict[str, BenchmarkTemplate]:
    cites = _citations_map()
    c_iccad13 = cites.get("banerjee2013iccad")
    c_vtr = cites.get("cobb1997vtr")
    c_diffopc = _paper_citation(
        key="chen2024diffopc",
        authors="G. Chen, H. Yang, H. M. Ren, B. Yu, and D. Z. Pan",
        title="Differentiable Edge-based OPC",
        venue="Proc. 43rd IEEE/ACM International Conference on Computer-Aided Design (ICCAD)",
        year=2024,
        pages="1-9",
        doi="10.1145/3676536.3676764",
        url="https://arxiv.org/abs/2408.08969",
        bibtex=(
            "@inproceedings{chen2024diffopc,\n"
            "  author = {Chen, Guojin and Yang, Haoyu and Ren, Haoxing Mark and Yu, Bei and Pan, David Z.},\n"
            "  title = {Differentiable Edge-based OPC},\n"
            "  booktitle = {Proc. 43rd IEEE/ACM ICCAD},\n"
            "  pages = {1--9},\n"
            "  year = {2024},\n"
            "  doi = {10.1145/3676536.3676764}\n"
            "}"
        ),
        role="Metal1 & 70nm Via evaluation protocol",
    )
    c_openilt = cites.get("zheng2023openilt")

    opt_iccad_m1 = optical_preset("arf_193_immersion")
    opt_iccad_m1["num_socs_kernels"] = 24
    opt_iccad_m1["resist"] = {"type": "constant_threshold", "threshold": 0.225}
    opt_iccad_m1["process_corners"] = [
        {"name": "nominal", "dose_scale": 1.0, "defocus_nm": 0.0},
        {"name": "outer_overdose", "dose_scale": 1.02, "defocus_nm": 0.0},
        {"name": "inner_defocus_underdose", "dose_scale": 0.98, "defocus_nm": 35.0},
    ]

    opt_via_quasar = optical_preset("arf_193_immersion")
    opt_via_quasar["source"] = {
        "type": "quasar",
        "sigma_in": 0.55,
        "sigma_out": 0.85,
        "opening_angle_deg": 30.0,
    }
    opt_via_quasar["num_socs_kernels"] = 24
    opt_via_quasar["resist"] = {"type": "constant_threshold", "threshold": 0.225}
    opt_via_quasar["process_corners"] = [
        {"name": "nominal", "dose_scale": 1.0, "defocus_nm": 0.0},
        {"name": "outer_overdose", "dose_scale": 1.03, "defocus_nm": 0.0},
        {"name": "inner_defocus_underdose", "dose_scale": 0.97, "defocus_nm": 35.0},
    ]

    opt_193i = optical_preset("arf_193_immersion")

    opt_193dry_dipole = optical_preset("arf_193_dry")
    opt_193dry_dipole["source"] = {
        "type": "dipole",
        "sigma_center": 0.65,
        "radius": 0.20,
        "horizontal": True,
    }
    opt_193dry_dipole["num_socs_kernels"] = 16
    opt_193dry_dipole["resist"] = {"type": "constant_threshold", "threshold": 0.25}

    opt_krf = optical_preset("krf_248")

    opt_krf_vtr = optical_preset("krf_248")
    opt_krf_vtr["source"] = {"type": "annular", "sigma_in": 0.45, "sigma_out": 0.75}
    opt_krf_vtr["resist"] = {
        "type": "variable_threshold",
        "base_threshold": 0.28,
        "imax_coeff": 0.08,
        "slope_coeff": -0.02,
    }

    iccad_cites = tuple(c for c in (c_iccad13, c_openilt, c_diffopc) if c is not None)
    vtr_cites = tuple(c for c in (c_vtr,) if c is not None)

    templates = [
        BenchmarkTemplate(
            id="iccad13_m1_193i",
            display_name="32nm-Class Metal 1 + 193i Annular (ICCAD-2013 Protocol)",
            node_label="32nm M1 (193i, k1=0.39)",
            summary_en=(
                "Clean-room 56 nm CD Metal-1 clip paired with 193 nm immersion (NA 1.35, annular, "
                "24 SOCS kernels, Ith=0.225, ±2% dose / 35 nm defocus) matching ICCAD-2013 / OpenILT literature."
            ),
            summary_zh=(
                "洁净室 56 nm CD 金属一层（M1）版图搭配 193 nm 浸没式环形照明（NA 1.35、24 阶 SOCS、"
                "Ith=0.225、±2% 剂量 / 35 nm 离焦），对齐 ICCAD-2013 / OpenILT 论文实验规范。"
            ),
            optical_params=opt_iccad_m1,
            pixel_nm=4.0,
            halo_nm=160.0,
            reference_cd_nm=56.0,
            epe_tolerance_nm=4.0,
            min_width_nm=28.0,
            min_space_nm=28.0,
            top_cell="ICCAD13_STYLE_M1",
            segmentation={"fragmentation": "diff_opc", "max_segment_len_nm": 60.0},
            recommended_solvers=("mbopc_intensity", "ilt_mosaic", "ilt_levelset"),
            citations=iccad_cites,
            polygons=_ICCAD13_STYLE_M1_POLYGONS,
        ),
        BenchmarkTemplate(
            id="via_array_193i_quasar",
            display_name="32nm-Class 70nm Via Array + 193i Quasar",
            node_label="32nm Via (193i Quasar, k1=0.49)",
            summary_en=(
                "Staggered 70 nm × 70 nm contact/via array paired with 193 nm immersion Quasar illumination "
                "(NA 1.35, 30° opening, 24 SOCS kernels, Ith=0.225) for via ILT & SRAF studies."
            ),
            summary_zh=(
                "交错 70 nm × 70 nm 通孔阵列搭配 193 nm 浸没式四极（Quasar）照明（NA 1.35、30° 张角、"
                "24 阶 SOCS、Ith=0.225），面向通孔层 ILT 与 SRAF 论文复现。"
            ),
            optical_params=opt_via_quasar,
            pixel_nm=5.0,
            halo_nm=160.0,
            reference_cd_nm=70.0,
            epe_tolerance_nm=4.0,
            min_width_nm=30.0,
            min_space_nm=30.0,
            top_cell="VIA_70NM_ARRAY",
            segmentation={"fragmentation": "corner_aware", "max_segment_len_nm": 45.0},
            recommended_solvers=("ilt_mosaic", "ilt_levelset", "mbopc_intensity"),
            citations=(c_diffopc,),
            polygons=_VIA_70NM_ARRAY_POLYGONS,
        ),
        BenchmarkTemplate(
            id="canonical_l_corner_193i",
            display_name="Canonical L-Corner + 193i Annular",
            node_label="45nm Teaching L-Corner (193i, k1=0.63)",
            summary_en="Fast 90 nm CD L-corner benchmark paired with 193 nm immersion annular optics for rapid prototyping.",
            summary_zh="90 nm 线宽经典 L 拐角版图搭配 193 nm 浸没式环形光学模型，适合算法快速原型与消融验证。",
            optical_params=opt_193i,
            pixel_nm=6.0,
            halo_nm=140.0,
            reference_cd_nm=90.0,
            epe_tolerance_nm=4.0,
            recommended_solvers=("mbopc_intensity", "ilt_mosaic", "ilt_levelset"),
            canonical_pattern="l_corner",
        ),
        BenchmarkTemplate(
            id="canonical_m1_193i",
            display_name="Canonical 5-Polygon M1 + 193i Annular",
            node_label="45nm Canonical M1 (193i, k1=0.63)",
            summary_en="Five-polygon Metal-1 benchmark clip paired with 193 nm immersion annular optics.",
            summary_zh="五多边形经典 M1 基准版图搭配 193 nm 浸没式环形光学模型，用于多求解器横向对比。",
            optical_params=opt_193i,
            pixel_nm=6.0,
            halo_nm=140.0,
            reference_cd_nm=90.0,
            epe_tolerance_nm=4.0,
            recommended_solvers=("mbopc_intensity", "ilt_mosaic", "ilt_levelset"),
            canonical_pattern="m1_benchmark",
        ),
        BenchmarkTemplate(
            id="canonical_sram_193i",
            display_name="Canonical SRAM Clip + 193i Annular",
            node_label="40nm SRAM Clip (193i, k1=0.56)",
            summary_en="Dense 80 nm CD SRAM clip paired with 193 nm immersion annular optics.",
            summary_zh="80 nm 密集 SRAM 片段搭配 193 nm 浸没式环形光学模型，适合密集间距与拐角畸变研究。",
            optical_params=opt_193i,
            pixel_nm=6.0,
            halo_nm=140.0,
            reference_cd_nm=80.0,
            epe_tolerance_nm=4.0,
            recommended_solvers=("ilt_mosaic", "ilt_levelset", "mbopc_intensity"),
            canonical_pattern="sram_clip",
        ),
        BenchmarkTemplate(
            id="iso_dense_193dry_dipole",
            display_name="Iso-Dense Vertical Lines + 193nm Dry X-Dipole",
            node_label="65nm Iso-Dense (193nm Dry Dipole, k1=0.35)",
            summary_en=(
                "80 nm isolated-and-dense vertical lines paired with 193 nm dry horizontal Dipole illumination "
                "(NA 0.85) to reproduce low-k1 iso-dense proximity bias and SRAF insertion."
            ),
            summary_zh=(
                "80 nm 孤立/密集竖线搭配 193 nm 干式水平偶极（X-Dipole）照明（NA 0.85），"
                "用于复现低 k1 孤密偏差与 SRAF 插入。"
            ),
            optical_params=opt_193dry_dipole,
            pixel_nm=6.0,
            halo_nm=160.0,
            reference_cd_nm=80.0,
            epe_tolerance_nm=4.0,
            min_width_nm=32.0,
            min_space_nm=32.0,
            recommended_solvers=("mbopc_intensity", "ilt_mosaic", "ilt_levelset"),
            canonical_pattern="iso_dense_lines",
        ),
        BenchmarkTemplate(
            id="sky130_inv1_li1_krf248",
            display_name="SKY130 Standard Cell INV_1 (LI1 67/20) + KrF 248nm",
            node_label="130nm SKY130 LI1 (KrF 248nm, k1=0.48)",
            summary_en=(
                "Real Apache-2.0 Google/SkyWater SKY130 standard cell inverter local interconnect (layer 67/20) "
                "paired with KrF 248 nm NA 0.70 optics."
            ),
            summary_zh=(
                "真实开源 SKY130 标准单元反相器局域互连层（67/20）搭配 KrF 248 nm（NA 0.70）光学模型。"
            ),
            optical_params=opt_krf,
            pixel_nm=12.0,
            halo_nm=220.0,
            reference_cd_nm=170.0,
            epe_tolerance_nm=8.0,
            min_width_nm=70.0,
            min_space_nm=70.0,
            layer=(67, 20),
            top_cell="sky130_fd_sc_hd__inv_1",
            recommended_solvers=("mbopc_intensity", "ilt_levelset", "ilt_mosaic"),
            layout_path=Path("examples/layouts/sky130/sky130_fd_sc_hd__inv_1.oas"),
        ),
        BenchmarkTemplate(
            id="sky130_inv1_poly_krf248",
            display_name="SKY130 Standard Cell INV_1 Gate Poly (66/20) + KrF 248nm VTR",
            node_label="130nm SKY130 Poly (KrF 248nm VTR, k1=0.42)",
            summary_en=(
                "Real Apache-2.0 SKY130 gate poly layer (66/20, 150 nm gate CD) paired with KrF 248 nm "
                "annular optics and Cobb (1997) Variable-Threshold Resist (VTR)."
            ),
            summary_zh=(
                "真实开源 SKY130 栅极多晶硅层（66/20，150 nm 栅长）搭配 KrF 248 nm 环形照明与 "
                "Cobb (1997) 可变阈值光刻胶模型（VTR）。"
            ),
            optical_params=opt_krf_vtr,
            pixel_nm=10.0,
            halo_nm=220.0,
            reference_cd_nm=150.0,
            epe_tolerance_nm=6.0,
            min_width_nm=60.0,
            min_space_nm=60.0,
            layer=(66, 20),
            top_cell="sky130_fd_sc_hd__inv_1",
            recommended_solvers=("mbopc_intensity", "mbopc_epe", "ilt_levelset"),
            citations=vtr_cites,
            layout_path=Path("examples/layouts/sky130/sky130_fd_sc_hd__inv_1.oas"),
        ),
    ]
    return {tpl.id: tpl for tpl in templates}


_BUILTIN_TEMPLATES: dict[str, BenchmarkTemplate] | None = None
_CUSTOM_TEMPLATES: dict[str, BenchmarkTemplate] = {}


def _registry() -> dict[str, BenchmarkTemplate]:
    global _BUILTIN_TEMPLATES
    if _BUILTIN_TEMPLATES is None:
        _BUILTIN_TEMPLATES = _build_builtin_templates()
    return {**_BUILTIN_TEMPLATES, **_CUSTOM_TEMPLATES}


def list_templates(*, only_available: bool = False) -> list[BenchmarkTemplate]:
    """List all built-in and registered paired (lithography model + layout) templates."""
    items = list(_registry().values())
    return [tpl for tpl in items if tpl.is_available()] if only_available else items


def load_template(template_id: str) -> BenchmarkTemplate:
    """Look up a paired benchmark template by ID."""
    reg = _registry()
    if template_id not in reg:
        choices = ", ".join(sorted(reg))
        raise KeyError(f"Unknown template '{template_id}'. Available templates: {choices}")
    return reg[template_id]


def register_template(
    template: BenchmarkTemplate, *, overwrite: bool = False
) -> BenchmarkTemplate:
    """Register a custom paired (optical model + layout) template in the current process."""
    if not isinstance(template, BenchmarkTemplate):
        raise TypeError("template must be a BenchmarkTemplate instance.")
    reg = _registry()
    if template.id in reg and not overwrite:
        raise ValueError(f"Template '{template.id}' already exists. Pass overwrite=True to replace it.")
    _CUSTOM_TEMPLATES[template.id] = template
    return template


__all__ = [
    "BenchmarkTemplate",
    "list_templates",
    "load_template",
    "register_template",
]
