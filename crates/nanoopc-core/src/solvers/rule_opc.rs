use std::time::Instant;

use crate::citation::citations_by_keys;
use crate::error::Result;
use crate::geometry::apply_rule_opc_geometry;
use crate::metrology::{EvaluationSummary, PreparedTarget};
use crate::raster::binarize_mask;
use crate::solvers::{IterationRecord, SolverCategory, SolverConfig, SolverMetadata, SolverOutput};

pub fn metadata() -> SolverMetadata {
    SolverMetadata {
        id: "rule_opc".into(),
        display_name: "Rule-Based OPC (Bias + Hammerhead + Corner Serifs)".into(),
        category: SolverCategory::RuleOpc,
        summary_en: "Deterministic geometric OPC applying edge bias, line-end hammerhead extensions, and outer/inner corner serifs on Manhattan polygons.".into(),
        summary_zh: "基于规则的确定性几何 OPC：在曼哈顿多边形上施加边缘偏置、线端锤头延伸与内外拐角衬线（Serif）。".into(),
        formulation: "M_rule = ((M_0 ⊕ b) ∪ H_lineend ∪ S_outer) \\ S_inner".into(),
        citations: citations_by_keys(&["cobb1995fast"]),
    }
}

pub(super) fn solve<F>(
    target: &PreparedTarget<'_>,
    cfg: &SolverConfig,
    metrics_before: &EvaluationSummary,
    on_progress: &mut F,
) -> Result<SolverOutput>
where
    F: FnMut(&IterationRecord, usize) -> bool,
{
    let t0 = Instant::now();
    let rec0 = IterationRecord::from_metrics(
        metrics_before,
        0,
        metrics_before.l2_error_pixels,
        0.0,
        true,
        "unoptimized baseline",
    );
    let _ = on_progress(&rec0, 1);

    let optimized_polygons =
        apply_rule_opc_geometry(&target.segmentation().polygons, &cfg.rule_params)?;
    let raster = target.rasterize(&optimized_polygons);
    let binary = binarize_mask(&raster);
    let (metrics_after, _, _) = target.evaluate(&binary, cfg.epe_tolerance_nm);

    let rec1 = IterationRecord::from_metrics(
        &metrics_after,
        1,
        metrics_after.l2_error_pixels,
        t0.elapsed().as_secs_f64() * 1000.0,
        true,
        "rule bias + hammerhead + serifs applied",
    );
    let _ = on_progress(&rec1, 1);

    Ok(SolverOutput {
        optimized_polygons,
        optimized_mask_continuous: raster,
        optimized_mask_binary: binary,
        final_segment_shifts_nm: None,
        history: vec![rec0, rec1],
        best_iteration: 1,
        stop_reason: "completed_single_pass_rule_opc".into(),
    })
}
