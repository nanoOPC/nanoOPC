use serde::{Deserialize, Serialize};

use crate::error::Result;
use crate::geometry::{
    EdgeSegment, MepPlacement, MepSite, PolygonNm, SegmentTag, SegmentationConfig,
    SegmentationResult, fragment_polygons, geometric_mep_sites,
};
use crate::optics::{OpticalSimulator, ResistModel};
use crate::raster::{
    GridSpec, MASK_SUPERSAMPLE, bilinear_gradient, bilinear_sample, binarize_mask,
    rasterize_polygons,
};

/// Fully evaluated Model Evaluation Point (MEP / Control Point) for GUI review,
/// MBOPC feedback, and quantitative metrology.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelEvaluationPoint {
    pub id: usize,
    pub segment_id: usize,
    pub polygon_id: usize,
    pub tag: SegmentTag,
    pub x_nm: f64,
    pub y_nm: f64,
    pub normal: (f64, f64),
    pub aerial_intensity: f64,
    pub threshold: f64,
    pub intensity_slope: f64,
    /// Normalized Image Log-Slope: $\text{NILS} = w_{\text{ref}} \cdot |\partial (\ln I) / \partial n|$
    pub nils: f64,
    /// Signed Edge Placement Error in nm:
    /// `> 0` means printed edge extends OUTSIDE the target boundary (too wide / bridging risk),
    /// `< 0` means printed edge pulls INSIDE the target boundary (too narrow / pinching / line-end shortening).
    pub signed_epe_nm: f64,
    pub printed_point_nm: Option<(f64, f64)>,
    pub is_violation: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CornerMetrics {
    pub corner_name: String,
    pub dose_scale: f64,
    pub defocus_nm: f64,
    pub l2_error_pixels: f64,
    pub l2_error_nm2: f64,
    pub mean_abs_epe_nm: f64,
    pub max_abs_epe_nm: f64,
    pub epe_violations: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvaluationSummary {
    pub l2_error_pixels: f64,
    pub l2_error_nm2: f64,
    pub pvband_pixels: f64,
    pub pvband_nm2: f64,
    pub mean_abs_epe_nm: f64,
    pub max_abs_epe_nm: f64,
    pub p95_abs_epe_nm: f64,
    pub rms_epe_nm: f64,
    pub epe_violations: usize,
    pub total_meps: usize,
    pub mean_nils: f64,
    pub epe_tolerance_nm: f64,
    pub corners: Vec<CornerMetrics>,
}

/// Measure signed EPE along the outward normal of a single MEP by bracketed ray-marching + bisection.
fn find_signed_epe_along_normal(
    aerial: &[f64],
    grid: &GridSpec,
    x_nm: f64,
    y_nm: f64,
    normal: (f64, f64),
    threshold: f64,
    max_search_nm: f64,
) -> (f64, Option<(f64, f64)>) {
    let i0 = bilinear_sample(aerial, grid, x_nm, y_nm);
    let diff0 = i0 - threshold;
    if diff0.abs() < 1e-6 {
        return (0.0, Some((x_nm, y_nm)));
    }

    // If I(0) > th, we are inside the printed shape -> search outward (+normal) for drop below th.
    // If I(0) < th, we are outside the printed shape -> search inward (-normal) for rise above th.
    let dir = if diff0 > 0.0 { 1.0 } else { -1.0 };
    let step = (grid.pixel_nm * 0.35).clamp(0.5, 3.0);
    let max_steps = (max_search_nm / step).ceil() as usize;

    let mut prev_t = 0.0;
    let mut prev_val = diff0;

    for s in 1..=max_steps {
        let t = dir * (s as f64 * step);
        let px = x_nm + normal.0 * t;
        let py = y_nm + normal.1 * t;
        let val = bilinear_sample(aerial, grid, px, py) - threshold;
        if (prev_val > 0.0 && val <= 0.0) || (prev_val < 0.0 && val >= 0.0) {
            // Refine crossing with 10 bisection steps (~0.001 * step accuracy)
            let mut lo = prev_t;
            let mut hi = t;
            let mut v_lo = prev_val;
            for _ in 0..10 {
                let mid = 0.5 * (lo + hi);
                let mx = x_nm + normal.0 * mid;
                let my = y_nm + normal.1 * mid;
                let v_mid = bilinear_sample(aerial, grid, mx, my) - threshold;
                if (v_lo > 0.0 && v_mid > 0.0) || (v_lo < 0.0 && v_mid < 0.0) {
                    lo = mid;
                    v_lo = v_mid;
                } else {
                    hi = mid;
                }
            }
            let t_star = 0.5 * (lo + hi);
            return (
                t_star,
                Some((x_nm + normal.0 * t_star, y_nm + normal.1 * t_star)),
            );
        }
        prev_t = t;
        prev_val = val;
    }

    // Fallback: saturated clamp at +/- max_search_nm
    let clamped = dir * max_search_nm;
    (clamped, None)
}

/// Evaluate all Model Evaluation Points against an aerial image and resist model.
pub fn evaluate_meps(
    sites: &[MepSite],
    aerial: &[f64],
    grid: &GridSpec,
    resist: &ResistModel,
    epe_tolerance_nm: f64,
    reference_cd_nm: f64,
) -> Vec<ModelEvaluationPoint> {
    let max_search_nm = (reference_cd_nm * 0.75).clamp(40.0, 120.0);

    sites
        .iter()
        .map(|site| {
            let intensity = bilinear_sample(aerial, grid, site.x_nm, site.y_nm);
            let (gx, gy) = bilinear_gradient(aerial, grid, site.x_nm, site.y_nm);
            // Directional derivative along outward normal (typically negative across bright->dark edge)
            let d_normal = gx * site.normal.0 + gy * site.normal.1;
            let grad_mag = gx.hypot(gy);

            // Estimate local I_max slightly inward along -normal for VTR model
            let local_imax = match resist {
                ResistModel::VariableThreshold { .. } => {
                    let mut best = intensity;
                    for d in [10.0, 20.0, 35.0] {
                        let v = bilinear_sample(
                            aerial,
                            grid,
                            site.x_nm - site.normal.0 * d,
                            site.y_nm - site.normal.1 * d,
                        );
                        if v > best {
                            best = v;
                        }
                    }
                    best
                }
                _ => intensity,
            };
            let th = resist.effective_threshold_at(local_imax, grad_mag);
            let (signed_epe_nm, printed_point_nm) = find_signed_epe_along_normal(
                aerial,
                grid,
                site.x_nm,
                site.y_nm,
                site.normal,
                th,
                max_search_nm,
            );
            let nils = if intensity > 1e-4 {
                reference_cd_nm * (-d_normal).abs() / intensity
            } else {
                0.0
            };

            ModelEvaluationPoint {
                id: site.id,
                segment_id: site.segment_id,
                polygon_id: site.polygon_id,
                tag: site.tag,
                x_nm: site.x_nm,
                y_nm: site.y_nm,
                normal: site.normal,
                aerial_intensity: intensity,
                threshold: th,
                intensity_slope: d_normal,
                nils,
                signed_epe_nm,
                printed_point_nm,
                is_violation: signed_epe_nm.abs() > epe_tolerance_nm,
            }
        })
        .collect()
}

/// A rasterized reference target and fixed measurement sites on one optical model's grid.
/// It can measure any number of masks without moving the sites or needing an OPC solver.
pub struct PreparedTarget<'a> {
    sim: &'a OpticalSimulator,
    segmentation: SegmentationResult,
    binary_mask: Vec<f64>,
    reference_cd_nm: f64,
}

impl<'a> PreparedTarget<'a> {
    pub fn new(
        sim: &'a OpticalSimulator,
        polygons: &[PolygonNm],
        config: &SegmentationConfig,
        reference_cd_nm: f64,
    ) -> Result<Self> {
        let mut segmentation = fragment_polygons(polygons, config)?;
        let binary_mask = binarize_mask(&rasterize_polygons(
            &segmentation.polygons,
            &sim.grid,
            MASK_SUPERSAMPLE,
        ));
        segmentation.mep_sites = match config.mep_placement {
            MepPlacement::BaselineMaxEpe => {
                let baseline = sim.simulate_nominal(&binary_mask);
                select_baseline_sites(&segmentation.segments, sim, &baseline, reference_cd_nm)
            }
            _ => geometric_mep_sites(&segmentation.segments, config)?,
        };
        Ok(Self {
            sim,
            segmentation,
            binary_mask,
            reference_cd_nm,
        })
    }

    pub fn simulator(&self) -> &OpticalSimulator {
        self.sim
    }

    pub fn segmentation(&self) -> &SegmentationResult {
        &self.segmentation
    }

    pub fn binary_mask(&self) -> &[f64] {
        &self.binary_mask
    }

    pub(crate) fn rasterize(&self, polygons: &[PolygonNm]) -> Vec<f64> {
        rasterize_polygons(polygons, &self.sim.grid, MASK_SUPERSAMPLE)
    }

    /// Measure a mask on the simulator's grid using the fixed reference sites.
    pub fn evaluate(
        &self,
        mask: &[f64],
        epe_tolerance_nm: f64,
    ) -> (EvaluationSummary, Vec<Vec<f64>>, Vec<ModelEvaluationPoint>) {
        evaluate_mask_full(
            self.sim,
            mask,
            &self.binary_mask,
            &self.segmentation.mep_sites,
            epe_tolerance_nm,
            self.reference_cd_nm,
        )
    }

    pub fn into_parts(self) -> (SegmentationResult, Vec<f64>) {
        (self.segmentation, self.binary_mask)
    }
}

/// Prepare a target and return its independent geometry and binary mask.
/// The tolerance argument is retained for existing callers. It is applied during measurement.
pub fn prepare_segmented_target(
    sim: &OpticalSimulator,
    polygons: &[PolygonNm],
    cfg: &SegmentationConfig,
    _epe_tolerance_nm: f64,
    reference_cd_nm: f64,
) -> Result<(SegmentationResult, Vec<f64>)> {
    Ok(PreparedTarget::new(sim, polygons, cfg, reference_cd_nm)?.into_parts())
}

fn select_baseline_sites(
    segments: &[EdgeSegment],
    sim: &OpticalSimulator,
    baseline: &[f64],
    reference_cd_nm: f64,
) -> Vec<MepSite> {
    // Adapt model-driven site placement to a fixed nominal scan (Bahnas et al.,
    // https://doi.org/10.1117/12.660180; EPE-based adjustment in US8566753B2).
    // Put the center first so a flat response retains the midpoint.
    const FRACTIONS: [f64; 5] = [0.5, 0.1, 0.3, 0.7, 0.9];
    let candidates: Vec<_> = segments
        .iter()
        .flat_map(|edge| FRACTIONS.map(|fraction| MepSite::on_segment(edge, edge.id, fraction)))
        .collect();
    let measured = evaluate_meps(
        &candidates,
        baseline,
        &sim.grid,
        &sim.params.resist,
        f64::INFINITY,
        reference_cd_nm,
    );
    let (candidate_sets, _) = candidates.as_chunks::<{ FRACTIONS.len() }>();
    let (measurements, _) = measured.as_chunks::<{ FRACTIONS.len() }>();
    candidate_sets
        .iter()
        .zip(measurements)
        .map(|(sites, values)| {
            let best = values.iter().enumerate().fold(0, |best, (index, value)| {
                if value.signed_epe_nm.abs() > values[best].signed_epe_nm.abs() {
                    index
                } else {
                    best
                }
            });
            sites[best].clone()
        })
        .collect()
}

/// Evaluate complete multi-corner ICCAD-2013-compatible metrology:
/// L2 pattern error, PVBand (union minus intersection across all process corners), and MEP EPE stats.
pub fn evaluate_mask_full(
    sim: &OpticalSimulator,
    mask: &[f64],
    target_binary: &[f64],
    mep_sites: &[MepSite],
    epe_tolerance_nm: f64,
    reference_cd_nm: f64,
) -> (EvaluationSummary, Vec<Vec<f64>>, Vec<ModelEvaluationPoint>) {
    let n = sim.grid.len();
    let px_area = sim.grid.pixel_nm * sim.grid.pixel_nm;

    let mut aerials = Vec::with_capacity(sim.corners.len());
    let mut corner_metrics = Vec::with_capacity(sim.corners.len());
    let mut nominal_meps = Vec::new();

    let mut union_print = vec![0.0f64; n];
    let mut inter_print = vec![1.0f64; n];

    for (idx, compiled) in sim.corners.iter().enumerate() {
        let aerial = sim.simulate_corner(mask, idx);
        let printed = sim.params.resist.apply_binary(&aerial);

        let mut l2_px = 0.0;
        for i in 0..n {
            let d = printed[i] - target_binary[i];
            l2_px += d * d;
            if printed[i] > 0.5 {
                union_print[i] = 1.0;
            } else {
                inter_print[i] = 0.0;
            }
        }

        let meps = evaluate_meps(
            mep_sites,
            &aerial,
            &sim.grid,
            &sim.params.resist,
            epe_tolerance_nm,
            reference_cd_nm,
        );
        let (mean_epe, max_epe, violations) = summarize_meps_basic(&meps);

        corner_metrics.push(CornerMetrics {
            corner_name: compiled.corner.name.clone(),
            dose_scale: compiled.corner.dose_scale,
            defocus_nm: compiled.corner.defocus_nm,
            l2_error_pixels: l2_px,
            l2_error_nm2: l2_px * px_area,
            mean_abs_epe_nm: mean_epe,
            max_abs_epe_nm: max_epe,
            epe_violations: violations,
        });

        if idx == 0 {
            nominal_meps = meps;
        }
        aerials.push(aerial);
    }

    let pvband_pixels: f64 = union_print
        .iter()
        .zip(inter_print.iter())
        .map(|(&u, &i)| (u - i).max(0.0))
        .sum();

    let mut abs_epes: Vec<f64> = nominal_meps.iter().map(|m| m.signed_epe_nm.abs()).collect();
    abs_epes.sort_by(|a, b| a.total_cmp(b));
    let total_meps = nominal_meps.len();
    let mean_abs_epe_nm = if total_meps > 0 {
        abs_epes.iter().sum::<f64>() / total_meps as f64
    } else {
        0.0
    };
    let max_abs_epe_nm = abs_epes.last().copied().unwrap_or(0.0);
    let p95_abs_epe_nm = if total_meps > 0 {
        let p_idx = ((total_meps as f64 - 1.0) * 0.95).round() as usize;
        abs_epes[p_idx.min(total_meps - 1)]
    } else {
        0.0
    };
    let rms_epe_nm = if total_meps > 0 {
        (abs_epes.iter().map(|e| e * e).sum::<f64>() / total_meps as f64).sqrt()
    } else {
        0.0
    };
    let epe_violations = nominal_meps.iter().filter(|m| m.is_violation).count();
    let mean_nils = if total_meps > 0 {
        nominal_meps.iter().map(|m| m.nils).sum::<f64>() / total_meps as f64
    } else {
        0.0
    };

    let nom_l2 = corner_metrics
        .first()
        .map(|c| c.l2_error_pixels)
        .unwrap_or(0.0);

    let summary = EvaluationSummary {
        l2_error_pixels: nom_l2,
        l2_error_nm2: nom_l2 * px_area,
        pvband_pixels,
        pvband_nm2: pvband_pixels * px_area,
        mean_abs_epe_nm,
        max_abs_epe_nm,
        p95_abs_epe_nm,
        rms_epe_nm,
        epe_violations,
        total_meps,
        mean_nils,
        epe_tolerance_nm,
        corners: corner_metrics,
    };

    (summary, aerials, nominal_meps)
}

fn summarize_meps_basic(meps: &[ModelEvaluationPoint]) -> (f64, f64, usize) {
    if meps.is_empty() {
        return (0.0, 0.0, 0);
    }
    let mut sum = 0.0;
    let mut max_v = 0.0f64;
    let mut viol = 0usize;
    for m in meps {
        let a = m.signed_epe_nm.abs();
        sum += a;
        if a > max_v {
            max_v = a;
        }
        if m.is_violation {
            viol += 1;
        }
    }
    (sum / meps.len() as f64, max_v, viol)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout_io::BoundsNm;
    use crate::optics::OpticalParams;

    #[test]
    fn prepared_target_reuses_sites_for_different_masks_without_a_solver() {
        let polygons = [PolygonNm::rect(0.0, 0.0, 300.0, 80.0)];
        let roi = BoundsNm::from_polygons(&polygons).unwrap();
        let grid = GridSpec::from_roi(roi, 8.0, 140.0).unwrap();
        let model = OpticalSimulator::new(grid, OpticalParams::gaussian_teaching()).unwrap();
        let config = SegmentationConfig {
            mep_placement: MepPlacement::BaselineMaxEpe,
            ..SegmentationConfig::default()
        };
        assert!(
            fragment_polygons(&polygons, &config)
                .unwrap()
                .mep_sites
                .is_empty()
        );

        let target = PreparedTarget::new(&model, &polygons, &config, 90.0).unwrap();
        let (baseline, _, before) = target.evaluate(target.binary_mask(), 4.0);
        let empty_mask = vec![0.0; grid.len()];
        let (empty, _, after) = target.evaluate(&empty_mask, 4.0);

        assert_eq!(before.len(), target.segmentation().segments.len());
        assert_eq!(before.len(), after.len());
        assert!(empty.l2_error_pixels > baseline.l2_error_pixels);
        assert!(empty.mean_abs_epe_nm > baseline.mean_abs_epe_nm);
        for (point, (before, after)) in target
            .segmentation()
            .mep_sites
            .iter()
            .zip(before.iter().zip(&after))
        {
            let position = (point.id, point.segment_id, point.x_nm, point.y_nm);
            assert_eq!(
                position,
                (before.id, before.segment_id, before.x_nm, before.y_nm)
            );
            assert_eq!(
                position,
                (after.id, after.segment_id, after.x_nm, after.y_nm)
            );
        }
    }
}
