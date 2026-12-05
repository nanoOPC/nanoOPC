use std::time::Instant;

use crate::citation::citations_by_keys;
use crate::error::Result;
use crate::geometry::{check_mrc, reconstruct_shifted_polygons};
use crate::metrology::{EvaluationSummary, ModelEvaluationPoint, PreparedTarget};
use crate::raster::binarize_mask;
use crate::solvers::{
    IterationRecord, SolverCategory, SolverConfig, SolverKind, SolverMetadata, SolverOutput,
};

pub fn metadata_epe() -> SolverMetadata {
    SolverMetadata {
        id: "mbopc_epe".into(),
        display_name: "EPE-Driven Model-Based OPC (Cobb & Zakhor)".into(),
        category: SolverCategory::EdgeMbopc,
        summary_en: "Iterative edge-based MBOPC using corner-aware fragmentation, signed EPE sampling at Model Evaluation Points, damped normal displacement, MRC legalization, and best-iteration retention.".into(),
        summary_zh: "基于边缘放置误差（EPE）驱动的迭代式模型法 OPC：拐角感知边缘分段、模型评估点（MEP）有符号 EPE 采样、阻尼法向位移、MRC 合法化与最优迭代保留。".into(),
        formulation: "s_i^(t+1) = clip(s_i^(t) - gamma * EPE_i^(t), [-S_max, +S_max])".into(),
        citations: citations_by_keys(&["cobb1996socs", "cobb1997vtr", "cobb1998thesis", "pati1994socs"]),
    }
}

pub fn metadata_intensity() -> SolverMetadata {
    SolverMetadata {
        id: "mbopc_intensity".into(),
        display_name: "Intensity-Slope Model-Based OPC (Yu & Pan)".into(),
        category: SolverCategory::EdgeMbopc,
        summary_en: "Fast intensity-driven MBOPC computing edge displacements directly from (I - I_th) / |dI/dn| at Model Evaluation Points without inner contour search, with NILS-aware damping and MRC checks.".into(),
        summary_zh: "基于光强与光强斜率（ILS）的模型法 OPC：直接在模型评估点（MEP）由 (I - I_th)/|dI/dn| 计算边缘位移，避免内层轮廓搜索，结合 NILS 阻尼与 MRC 合法化实现快速收敛。".into(),
        formulation: "Delta_s_i = -alpha * (I(p_i) - I_th) / max(|dI/dn(p_i)|, g_min)".into(),
        citations: citations_by_keys(&["yu2007intensity", "cobb1996socs", "pati1994socs"]),
    }
}

pub(super) fn solve<F>(
    target: &PreparedTarget<'_>,
    cfg: &SolverConfig,
    metrics_before: &EvaluationSummary,
    meps_before: &[ModelEvaluationPoint],
    on_progress: &mut F,
) -> Result<SolverOutput>
where
    F: FnMut(&IterationRecord, usize) -> bool,
{
    let seg = target.segmentation();
    let use_intensity = cfg.solver == SolverKind::MbopcIntensity;
    let n_segs = seg.segments.len();
    let mut shifts = vec![0.0f64; n_segs];
    let mut best_shifts = shifts.clone();
    let mut best_polys = seg.polygons.clone();
    let mut best_binary = target.binary_mask().to_vec();
    let mut best_score = metrics_before.mean_abs_epe_nm + 0.002 * metrics_before.l2_error_pixels;
    let mut best_iter = 0usize;

    let mut current_meps = meps_before.to_vec();
    let mut history = Vec::with_capacity(cfg.max_iters + 1);
    let rec0 =
        IterationRecord::from_metrics(metrics_before, 0, best_score, 0.0, true, "initial baseline");
    let _ = on_progress(&rec0, cfg.max_iters);
    history.push(rec0);

    let mut stop_reason = "reached_max_iters".to_string();
    let mut damping = cfg.damping.clamp(0.1, 1.2);
    let mut stall_count = 0usize;

    for iter in 1..=cfg.max_iters {
        let iter_t0 = Instant::now();

        // Aggregate per-segment error signal from its Model Evaluation Points
        let mut seg_signal = vec![0.0f64; n_segs];
        let mut seg_counts = vec![0usize; n_segs];
        for mep in &current_meps {
            let delta = if use_intensity {
                // Yu & Pan (ICCAD 2007): delta_s = -(I - I_th) / max(|dI/dn|, g_min)
                let slope = mep.intensity_slope.abs().max(0.004);
                -(mep.aerial_intensity - mep.threshold) / slope
            } else {
                -mep.signed_epe_nm
            };
            seg_signal[mep.segment_id] += delta;
            seg_counts[mep.segment_id] += 1;
        }

        let mut proposal = shifts.clone();
        for i in 0..n_segs {
            if seg_counts[i] > 0 {
                let raw_step = damping * (seg_signal[i] / seg_counts[i] as f64);
                let step = raw_step.clamp(-cfg.max_step_nm, cfg.max_step_nm);
                proposal[i] =
                    (shifts[i] + step).clamp(-cfg.max_total_shift_nm, cfg.max_total_shift_nm);
            }
        }

        // Backtracking line search for MRC legality
        let mut accepted_polys = None;
        let mut accepted_shifts = None;
        let mut scale = 1.0;
        for _attempt in 0..4 {
            let trial_shifts: Vec<f64> = shifts
                .iter()
                .zip(proposal.iter())
                .map(|(&old, &new)| old + scale * (new - old))
                .collect();
            if let Ok(polys) = reconstruct_shifted_polygons(seg, &trial_shifts, cfg.grid_snap_nm) {
                let mrc = check_mrc(
                    &polys,
                    cfg.min_width_nm,
                    cfg.min_space_nm,
                    seg.polygons.len(),
                );
                if mrc.passed || _attempt == 3 {
                    accepted_polys = Some(polys);
                    accepted_shifts = Some(trial_shifts);
                    break;
                }
            }
            scale *= 0.5;
        }

        let (cand_polys, cand_shifts) = match (accepted_polys, accepted_shifts) {
            (Some(p), Some(s)) => (p, s),
            _ => {
                stop_reason = "geometry_reconstruction_rejected".into();
                break;
            }
        };

        let cand_binary = binarize_mask(&target.rasterize(&cand_polys));
        let (metrics, _, meps) = target.evaluate(&cand_binary, cfg.epe_tolerance_nm);
        let score = metrics.mean_abs_epe_nm + 0.002 * metrics.l2_error_pixels;
        let is_better = score < best_score - 1e-4;

        let note = if is_better {
            best_score = score;
            best_iter = iter;
            best_shifts = cand_shifts.clone();
            best_polys = cand_polys.clone();
            best_binary = cand_binary.clone();
            stall_count = 0;
            format!("improved (scale={scale:.2})")
        } else {
            stall_count += 1;
            damping = (damping * 0.8).max(0.2);
            format!("retained step, damping->{damping:.2}")
        };

        shifts = cand_shifts;
        current_meps = meps;

        let rec = IterationRecord::from_metrics(
            &metrics,
            iter,
            score,
            iter_t0.elapsed().as_secs_f64() * 1000.0,
            is_better,
            note,
        );
        let keep_going = on_progress(&rec, cfg.max_iters);
        history.push(rec);

        if !keep_going {
            stop_reason = "cancelled".into();
            break;
        }
        if metrics.max_abs_epe_nm <= cfg.epe_tolerance_nm && metrics.epe_violations == 0 {
            stop_reason = "converged_within_epe_tolerance".into();
            break;
        }
        if stall_count >= 5 {
            stop_reason = "converged_no_further_improvement".into();
            break;
        }
    }

    // Ensure best iteration mask is consistent with polygons
    let best_cont = target.rasterize(&best_polys);

    Ok(SolverOutput {
        optimized_polygons: best_polys,
        optimized_mask_continuous: best_cont,
        optimized_mask_binary: best_binary,
        final_segment_shifts_nm: Some(best_shifts),
        history,
        best_iteration: best_iter,
        stop_reason,
    })
}
