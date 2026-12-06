//! # nanoopc-core
//!
//! High-performance, clean-room computational lithography (OPC & ILT) engine in Rust.
//!
//! ## Highlights
//! - Integer-DBU OASIS and GDSII layout I/O powered by [`layouttk`].
//! - Multi-threaded 2D FFT Hopkins/SOCS partially coherent imaging with exact analytical adjoints (VJP),
//!   2D discrete source Abbe reference simulation, Gaussian PSF, and CTR/Sigmoid/VTR resist models.
//! - First-class corner-aware edge segmentation (`SegmentationPoint`, `EdgeSegment`) and
//!   Model Evaluation Point (`ModelEvaluationPoint`) metrology (signed EPE, NILS, L2, PVBand).
//! - Six clean-room, peer-reviewed OPC & ILT solvers with formal IEEE/DOI/BibTeX citations.

pub mod citation;
pub mod error;
pub mod geometry;
pub mod layout_io;
pub mod metrology;
pub mod ops;
pub mod optics;
pub mod raster;
pub mod solvers;
pub mod tiling;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout_io::{
        CanonicalPattern, LayerSpec, inspect_layout_file, load_layout_clip, write_canonical_pattern,
    };
    use crate::optics::OpticalParams;
    use crate::solvers::{SolverConfig, SolverKind, run_solver};

    #[test]
    fn oasis_roundtrip_and_all_six_solvers_improve_printability() {
        let tmp_dir = std::env::temp_dir().join("nanoopc_core_test_oasis");
        let _ = std::fs::create_dir_all(&tmp_dir);
        let oas_path = tmp_dir.join("l_corner.oas");

        let layer = LayerSpec::new(1, 0);
        write_canonical_pattern(CanonicalPattern::LCorner, &oas_path, layer).unwrap();

        let inv = inspect_layout_file(&oas_path).unwrap();
        assert_eq!(inv.format, "oasis");
        assert!((inv.dbu_nm - 1.0).abs() < 1e-9);
        assert!(inv.layers.contains(&layer));

        let clip = load_layout_clip(&oas_path, None, layer, None, true).unwrap();
        assert_eq!(clip.target_polygons.len(), 1);
        assert!(clip.context_layers.contains_key("100/0"));

        let optical = OpticalParams::arf_193_immersion();

        for kind in SolverKind::all() {
            let mut cfg = SolverConfig {
                solver: kind,
                max_iters: if matches!(
                    kind,
                    SolverKind::IltPixel | SolverKind::IltMosaic | SolverKind::IltLevelset
                ) {
                    18
                } else {
                    14
                },
                pixel_nm: 8.0,
                halo_nm: 120.0,
                ..SolverConfig::default()
            };
            if kind == SolverKind::RuleOpc {
                cfg.rule_params.edge_bias_nm = 2.0;
                cfg.rule_params.line_end_extension_nm = 16.0;
                cfg.rule_params.corner_serif_size_nm = 14.0;
            }
            let res = run_solver(&clip.target_polygons, &optical, &cfg, None).unwrap();
            println!(
                "{:<16} | before L2={:>5.0} PVB={:>5.0} EPE={:>5.2}nm | after L2={:>5.0} PVB={:>5.0} EPE={:>5.2}nm | {:.1}ms | {}",
                kind.id(),
                res.metrics_before.l2_error_pixels,
                res.metrics_before.pvband_pixels,
                res.metrics_before.mean_abs_epe_nm,
                res.metrics_after.l2_error_pixels,
                res.metrics_after.pvband_pixels,
                res.metrics_after.mean_abs_epe_nm,
                res.total_runtime_ms,
                res.stop_reason,
            );
            assert!(!res.solver_metadata.citations.is_empty());
            assert!(!res.segmentation.segmentation_points.is_empty());
            assert!(!res.meps_after.is_empty());
            assert!(!res.optimized_polygons.is_empty());

            // Verify real measurable improvement for every solver!
            assert!(
                res.improved,
                "solver {} failed to improve: before(L2={}, EPE={:.2}) after(L2={}, EPE={:.2})",
                kind.id(),
                res.metrics_before.l2_error_pixels,
                res.metrics_before.mean_abs_epe_nm,
                res.metrics_after.l2_error_pixels,
                res.metrics_after.mean_abs_epe_nm
            );

            // Verify comparison OASIS export round-trips cleanly!
            let cmp_path = tmp_dir.join(format!("l_corner_{}_compare.oas", kind.id()));
            let seg_pts: Vec<(f64, f64)> = res
                .segmentation
                .segmentation_points
                .iter()
                .map(|p| (p.x_nm, p.y_nm))
                .collect();
            let mep_pts: Vec<(f64, f64)> =
                res.meps_after.iter().map(|m| (m.x_nm, m.y_nm)).collect();
            layout_io::export_comparison_layout(
                &cmp_path,
                "COMPARE",
                1.0,
                layout_io::ComparisonLayerMap::default(),
                &res.original_polygons,
                &res.optimized_polygons,
                &res.nominal_contour_after,
                &res.outer_contour_after,
                &res.inner_contour_after,
                &seg_pts,
                &mep_pts,
            )
            .unwrap();
            let cmp_inv = inspect_layout_file(&cmp_path).unwrap();
            assert_eq!(cmp_inv.format, "oasis");
            assert!(cmp_inv.layers.contains(&LayerSpec::new(2, 0)));
            assert!(cmp_inv.layers.contains(&LayerSpec::new(20, 0)));
            assert!(cmp_inv.layers.contains(&LayerSpec::new(21, 0)));
        }
    }
}
