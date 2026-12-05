pub mod ilt;
pub mod mbopc;
pub mod rule_opc;

use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::citation::PaperCitation;
use crate::error::{NanoOpcError, Result};
use crate::geometry::{
    MrcReport, PolygonNm, RuleOpcParams, SegmentationConfig, SegmentationResult, check_mrc,
};
use crate::layout_io::BoundsNm;
use crate::metrology::{EvaluationSummary, ModelEvaluationPoint, PreparedTarget};
use crate::optics::{OpticalParams, OpticalSimulator, SocsSummary};
use crate::raster::{GridSpec, extract_contours};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SolverKind {
    RuleOpc,
    MbopcEpe,
    MbopcIntensity,
    IltPixel,
    IltMosaic,
    IltLevelset,
}

impl SolverKind {
    pub fn id(self) -> &'static str {
        match self {
            Self::RuleOpc => "rule_opc",
            Self::MbopcEpe => "mbopc_epe",
            Self::MbopcIntensity => "mbopc_intensity",
            Self::IltPixel => "ilt_pixel",
            Self::IltMosaic => "ilt_mosaic",
            Self::IltLevelset => "ilt_levelset",
        }
    }

    pub fn from_id(id: &str) -> Result<Self> {
        match id.to_ascii_lowercase().as_str() {
            "rule_opc" | "rule" => Ok(Self::RuleOpc),
            "mbopc_epe" | "mbopc" | "epe_opc" => Ok(Self::MbopcEpe),
            "mbopc_intensity" | "intensity_opc" | "ils_opc" => Ok(Self::MbopcIntensity),
            "ilt_pixel" | "pixel_ilt" | "ilt" => Ok(Self::IltPixel),
            "ilt_mosaic" | "mosaic" | "pw_ilt" => Ok(Self::IltMosaic),
            "ilt_levelset" | "levelset_ilt" | "levelset" => Ok(Self::IltLevelset),
            _ => Err(NanoOpcError::InvalidParameter(format!(
                "unknown solver '{id}'. Available: rule_opc, mbopc_epe, mbopc_intensity, ilt_pixel, ilt_mosaic, ilt_levelset"
            ))),
        }
    }

    pub fn all() -> [Self; 6] {
        [
            Self::RuleOpc,
            Self::MbopcEpe,
            Self::MbopcIntensity,
            Self::IltPixel,
            Self::IltMosaic,
            Self::IltLevelset,
        ]
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SolverCategory {
    RuleOpc,
    EdgeMbopc,
    PixelIlt,
    ProcessWindowIlt,
    LevelSetIlt,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SolverMetadata {
    pub id: String,
    pub display_name: String,
    pub category: SolverCategory,
    pub summary_en: String,
    pub summary_zh: String,
    pub formulation: String,
    pub citations: Vec<PaperCitation>,
}

/// Unified solver hyperparameters (sensible defaults work out of the box for all 6 solvers).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SolverConfig {
    pub solver: SolverKind,
    pub max_iters: usize,
    pub pixel_nm: f64,
    pub halo_nm: f64,
    pub epe_tolerance_nm: f64,
    pub reference_cd_nm: f64,
    pub segmentation: SegmentationConfig,
    pub rule_params: RuleOpcParams,
    // MBOPC parameters
    pub damping: f64,
    pub max_step_nm: f64,
    pub max_total_shift_nm: f64,
    pub grid_snap_nm: f64,
    pub min_width_nm: f64,
    pub min_space_nm: f64,
    // ILT parameters
    pub learning_rate: f64,
    pub mask_steepness: f64,
    pub resist_steepness: f64,
    pub tv_weight: f64,
    pub bin_weight: f64,
    pub pvb_weight: f64,
    pub curvature_weight: f64,
    pub simplify_tol_nm: f64,
}

impl Default for SolverConfig {
    fn default() -> Self {
        Self {
            solver: SolverKind::MbopcEpe,
            max_iters: 20,
            pixel_nm: 6.0,
            halo_nm: 140.0,
            epe_tolerance_nm: 4.0,
            reference_cd_nm: 90.0,
            segmentation: SegmentationConfig::default(),
            rule_params: RuleOpcParams::default(),
            damping: 0.65,
            max_step_nm: 10.0,
            max_total_shift_nm: 38.0,
            grid_snap_nm: 1.0,
            min_width_nm: 36.0,
            min_space_nm: 36.0,
            learning_rate: 0.18,
            mask_steepness: 6.0,
            resist_steepness: 35.0,
            tv_weight: 0.008,
            bin_weight: 0.015,
            pvb_weight: 1.5,
            curvature_weight: 0.04,
            simplify_tol_nm: 2.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IterationRecord {
    pub iteration: usize,
    pub l2_error_pixels: f64,
    pub l2_error_nm2: f64,
    pub pvband_pixels: f64,
    pub pvband_nm2: f64,
    pub mean_abs_epe_nm: f64,
    pub max_abs_epe_nm: f64,
    pub epe_violations: usize,
    pub objective: f64,
    pub elapsed_ms: f64,
    pub accepted: bool,
    pub note: String,
}

impl IterationRecord {
    fn from_metrics(
        metrics: &EvaluationSummary,
        iteration: usize,
        objective: f64,
        elapsed_ms: f64,
        accepted: bool,
        note: impl Into<String>,
    ) -> Self {
        Self {
            iteration,
            l2_error_pixels: metrics.l2_error_pixels,
            l2_error_nm2: metrics.l2_error_nm2,
            pvband_pixels: metrics.pvband_pixels,
            pvband_nm2: metrics.pvband_nm2,
            mean_abs_epe_nm: metrics.mean_abs_epe_nm,
            max_abs_epe_nm: metrics.max_abs_epe_nm,
            epe_violations: metrics.epe_violations,
            objective,
            elapsed_ms,
            accepted,
            note: note.into(),
        }
    }
}

/// Complete, inspectable result of an OPC or ILT optimization run.
/// Drives GUI overlays, CLI JSON output, MCP tool responses, and OASIS/GDSII export identically.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunResult {
    pub solver_metadata: SolverMetadata,
    pub optical_params: OpticalParams,
    pub solver_config: SolverConfig,
    pub grid: GridSpec,
    pub roi_nm: BoundsNm,
    pub socs_summary: SocsSummary,
    pub segmentation: SegmentationResult,
    pub original_polygons: Vec<PolygonNm>,
    pub optimized_polygons: Vec<PolygonNm>,
    pub nominal_contour_before: Vec<PolygonNm>,
    pub nominal_contour_after: Vec<PolygonNm>,
    pub outer_contour_after: Vec<PolygonNm>,
    pub inner_contour_after: Vec<PolygonNm>,
    pub target_raster: Vec<f64>,
    pub optimized_mask_continuous: Vec<f64>,
    pub optimized_mask_binary: Vec<f64>,
    pub aerial_before: Vec<f64>,
    pub aerial_after: Vec<f64>,
    pub aerial_corners_after: Vec<Vec<f64>>,
    pub meps_before: Vec<ModelEvaluationPoint>,
    pub meps_after: Vec<ModelEvaluationPoint>,
    pub metrics_before: EvaluationSummary,
    pub metrics_after: EvaluationSummary,
    pub mrc_report: MrcReport,
    pub history: Vec<IterationRecord>,
    pub best_iteration: usize,
    pub total_runtime_ms: f64,
    pub improved: bool,
    pub stop_reason: String,
}

pub fn solver_metadata(kind: SolverKind) -> SolverMetadata {
    match kind {
        SolverKind::RuleOpc => rule_opc::metadata(),
        SolverKind::MbopcEpe => mbopc::metadata_epe(),
        SolverKind::MbopcIntensity => mbopc::metadata_intensity(),
        SolverKind::IltPixel => ilt::metadata_pixel(),
        SolverKind::IltMosaic => ilt::metadata_mosaic(),
        SolverKind::IltLevelset => ilt::metadata_levelset(),
    }
}

pub fn all_solver_metadata() -> Vec<SolverMetadata> {
    SolverKind::all().into_iter().map(solver_metadata).collect()
}

struct SolverOutput {
    optimized_polygons: Vec<PolygonNm>,
    optimized_mask_continuous: Vec<f64>,
    optimized_mask_binary: Vec<f64>,
    final_segment_shifts_nm: Option<Vec<f64>>,
    history: Vec<IterationRecord>,
    best_iteration: usize,
    stop_reason: String,
}

/// Run any built-in paper-backed OPC or ILT solver end-to-end on target polygons.
pub fn run_solver(
    target_polygons: &[PolygonNm],
    optical_params: &OpticalParams,
    solver_config: &SolverConfig,
    roi_override: Option<BoundsNm>,
) -> Result<RunResult> {
    run_solver_with_progress(
        target_polygons,
        optical_params,
        solver_config,
        roi_override,
        |_, _| true,
    )
}

/// Run any built-in solver with an optional per-iteration callback `(iter_record, total_iters) -> continue`.
pub fn run_solver_with_progress<F>(
    target_polygons: &[PolygonNm],
    optical_params: &OpticalParams,
    solver_config: &SolverConfig,
    roi_override: Option<BoundsNm>,
    on_progress: F,
) -> Result<RunResult>
where
    F: FnMut(&IterationRecord, usize) -> bool,
{
    let t_start = Instant::now();
    if target_polygons.is_empty() {
        return Err(NanoOpcError::InvalidGeometry(
            "target_polygons must not be empty".into(),
        ));
    }

    let roi_nm = roi_override
        .or_else(|| BoundsNm::from_polygons(target_polygons))
        .ok_or_else(|| NanoOpcError::InvalidGeometry("could not compute target bounds".into()))?;
    let grid = GridSpec::from_roi(roi_nm, solver_config.pixel_nm, solver_config.halo_nm)?;
    let sim = OpticalSimulator::new(grid, optical_params.clone())?;
    let target = prepare_target(&sim, target_polygons, solver_config)?;
    solve_prepared_target(target, roi_nm, solver_config, t_start, on_progress)
}

fn prepare_target<'a>(
    sim: &'a OpticalSimulator,
    target_polygons: &[PolygonNm],
    config: &SolverConfig,
) -> Result<PreparedTarget<'a>> {
    PreparedTarget::new(
        sim,
        target_polygons,
        &config.segmentation,
        config.reference_cd_nm,
    )
}

pub(crate) fn solve_tile(
    target_polygons: &[PolygonNm],
    sim: &OpticalSimulator,
    solver_config: &SolverConfig,
) -> Result<Vec<PolygonNm>> {
    if target_polygons.is_empty() {
        return Ok(Vec::new());
    }
    let target = prepare_target(sim, target_polygons, solver_config)?;
    let (metrics, _, meps) = target.evaluate(target.binary_mask(), solver_config.epe_tolerance_nm);
    let output = solve_mask(&target, solver_config, &metrics, &meps, &mut |_, _| true)?;
    Ok(output.optimized_polygons)
}

fn solve_prepared_target<F>(
    target: PreparedTarget<'_>,
    roi_nm: BoundsNm,
    solver_config: &SolverConfig,
    t_start: Instant,
    mut on_progress: F,
) -> Result<RunResult>
where
    F: FnMut(&IterationRecord, usize) -> bool,
{
    let sim = target.simulator();
    let grid = sim.grid;
    let epe_tolerance = solver_config.epe_tolerance_nm;
    let (metrics_before, aerials_before, meps_before) =
        target.evaluate(target.binary_mask(), epe_tolerance);
    let aerial_before = aerials_before[0].clone();
    let th = sim.params.resist.nominal_threshold();
    let nominal_contour_before = extract_contours(&aerial_before, &grid, th, 1.5);

    let output = solve_mask(
        &target,
        solver_config,
        &metrics_before,
        &meps_before,
        &mut on_progress,
    )?;

    let (metrics_after, aerial_corners_after, meps_after) =
        target.evaluate(&output.optimized_mask_binary, epe_tolerance);
    let optical_params = sim.params.clone();
    let socs_summary = sim.socs_summary(0);
    let (mut segmentation, target_binary) = target.into_parts();
    // Final shifts belong to the exported result, not the fixed measurement geometry.
    if let Some(shifts) = &output.final_segment_shifts_nm {
        for (seg, &shift_nm) in segmentation.segments.iter_mut().zip(shifts) {
            seg.cumulative_shift_nm = shift_nm;
        }
    }

    let aerial_after = aerial_corners_after[0].clone();
    let nominal_contour_after = extract_contours(&aerial_after, &grid, th, 1.5);
    let outer_contour_after = if aerial_corners_after.len() > 1 {
        extract_contours(&aerial_corners_after[1], &grid, th, 1.5)
    } else {
        nominal_contour_after.clone()
    };
    let inner_contour_after = if aerial_corners_after.len() > 2 {
        extract_contours(&aerial_corners_after[2], &grid, th, 1.5)
    } else {
        nominal_contour_after.clone()
    };

    let mrc_report = check_mrc(
        &output.optimized_polygons,
        solver_config.min_width_nm,
        solver_config.min_space_nm,
        segmentation.polygons.len(),
    );

    let improved = metrics_after.mean_abs_epe_nm < metrics_before.mean_abs_epe_nm
        || metrics_after.l2_error_pixels < metrics_before.l2_error_pixels;

    Ok(RunResult {
        solver_metadata: solver_metadata(solver_config.solver),
        optical_params,
        solver_config: solver_config.clone(),
        grid,
        roi_nm,
        socs_summary,
        original_polygons: segmentation.polygons.clone(),
        segmentation,
        optimized_polygons: output.optimized_polygons,
        nominal_contour_before,
        nominal_contour_after,
        outer_contour_after,
        inner_contour_after,
        target_raster: target_binary,
        optimized_mask_continuous: output.optimized_mask_continuous,
        optimized_mask_binary: output.optimized_mask_binary,
        aerial_before,
        aerial_after,
        aerial_corners_after,
        meps_before,
        meps_after,
        metrics_before,
        metrics_after,
        mrc_report,
        history: output.history,
        best_iteration: output.best_iteration,
        total_runtime_ms: t_start.elapsed().as_secs_f64() * 1000.0,
        improved,
        stop_reason: output.stop_reason,
    })
}

fn solve_mask<F>(
    target: &PreparedTarget<'_>,
    config: &SolverConfig,
    baseline: &EvaluationSummary,
    sites: &[ModelEvaluationPoint],
    on_progress: &mut F,
) -> Result<SolverOutput>
where
    F: FnMut(&IterationRecord, usize) -> bool,
{
    match config.solver {
        SolverKind::RuleOpc => rule_opc::solve(target, config, baseline, on_progress),
        SolverKind::MbopcEpe | SolverKind::MbopcIntensity => {
            mbopc::solve(target, config, baseline, sites, on_progress)
        }
        SolverKind::IltPixel | SolverKind::IltMosaic => {
            ilt::solve_gradient_ilt(target, config, baseline, on_progress)
        }
        SolverKind::IltLevelset => ilt::solve_levelset_ilt(target, config, baseline, on_progress),
    }
}
