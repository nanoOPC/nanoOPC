//! Spatial scheduling around the existing OPC/ILT solvers.
//! [liao2022distributedopc] describes overlapping optical windows. The DBU ownership
//! rules and the checked seam re-solves below are nanoOPC project logic.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::error::{NanoOpcError, Result};
use crate::geometry::{
    PolygonNm, difference_polygons_nm, intersect_polygons_nm, union_polygons_nm,
};
use crate::layout_io::BoundsNm;
use crate::optics::{OpticalParams, OpticalSimulator};
use crate::raster::{GridSpec, MASK_SUPERSAMPLE, binarize_mask, rasterize_polygons};
use crate::solvers::{SolverConfig, solve_tile};

/// Bibliography key for the overlapping-window design reference.
pub const TILING_REFERENCE: &str = "liao2022distributedopc";

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct TilingConfig {
    pub tile_size_nm: f64,
    /// Real layout context fetched on each side of a core.
    pub overlap_nm: f64,
    /// Maximum repair half-width. Zero disables seam re-solves.
    pub heal_nm: f64,
    /// Shared Rayon worker budget. None uses at most four workers.
    pub jobs: Option<usize>,
}

impl Default for TilingConfig {
    fn default() -> Self {
        Self {
            tile_size_nm: 2000.0,
            overlap_nm: 200.0,
            heal_nm: 48.0,
            jobs: None,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct SeamError {
    pub band_error_pixels: usize,
    pub guard_error_pixels: usize,
}

impl SeamError {
    fn no_worse_than(self, before: Self) -> bool {
        self.band_error_pixels <= before.band_error_pixels
            && self.guard_error_pixels <= before.guard_error_pixels
    }
}

#[derive(Debug, Serialize)]
pub struct SeamReport {
    pub bounds_nm: BoundsNm,
    pub before: SeamError,
    pub after: SeamError,
    pub repaired: bool,
}

#[derive(Debug, Serialize)]
pub struct TilingReport {
    pub bounds_nm: BoundsNm,
    pub dbu_nm: f64,
    pub rows: usize,
    pub columns: usize,
    pub tile_count: usize,
    pub solved_tiles: usize,
    pub jobs: usize,
    pub overlap_nm: f64,
    pub max_heal_nm: f64,
    pub repairs_reverted: bool,
    pub seams: Vec<SeamReport>,
}

pub struct TiledResult {
    pub optimized_polygons: Vec<PolygonNm>,
    pub report: TilingReport,
}

fn invalid(message: &str) -> NanoOpcError {
    NanoOpcError::InvalidParameter(message.into())
}

fn rectangle(bounds: BoundsNm) -> PolygonNm {
    PolygonNm::rect(bounds.min_x, bounds.min_y, bounds.max_x, bounds.max_y)
}

fn box_nm(min_x: f64, min_y: f64, max_x: f64, max_y: f64) -> BoundsNm {
    BoundsNm {
        min_x,
        min_y,
        max_x,
        max_y,
    }
}

fn edges(lo: f64, hi: f64, dbu: f64, tile_dbu: i64) -> Result<Vec<f64>> {
    let start = (lo / dbu).floor() as i64;
    let end = (hi / dbu).ceil() as i64;
    let span = end
        .checked_sub(start)
        .filter(|&span| span > 0)
        .ok_or_else(|| invalid("layout bounds cannot form tile cores"))?;
    let count = (span - 1) / tile_dbu + 1;
    let base = span / count;
    let remainder = span % count;
    // Balance the cores so an edge tile does not collapse to a tiny remainder.
    Ok((0..=count)
        .map(|i| (start + i * base + i.min(remainder)) as f64 * dbu)
        .collect())
}

struct TilePlan {
    xs: Vec<f64>,
    ys: Vec<f64>,
}

impl TilePlan {
    fn bounds(&self) -> BoundsNm {
        box_nm(
            self.xs[0],
            self.ys[0],
            self.xs[self.xs.len() - 1],
            self.ys[self.ys.len() - 1],
        )
    }

    fn tile_count(&self) -> usize {
        (self.xs.len() - 1) * (self.ys.len() - 1)
    }

    fn cores(&self) -> Vec<BoundsNm> {
        self.ys
            .windows(2)
            .flat_map(|y| {
                self.xs
                    .windows(2)
                    .map(move |x| box_nm(x[0], y[0], x[1], y[1]))
            })
            .collect()
    }

    fn buckets(&self, bounds: BoundsNm) -> impl Iterator<Item = usize> + '_ {
        fn indices(axis: &[f64], lo: f64, hi: f64) -> std::ops::RangeInclusive<usize> {
            let bucket = |v| {
                axis.partition_point(|&edge| edge <= v)
                    .saturating_sub(1)
                    .min(axis.len() - 2)
            };
            bucket(lo)..=bucket(hi)
        }
        let cols = self.xs.len() - 1;
        let xs = indices(&self.xs, bounds.min_x, bounds.max_x);
        indices(&self.ys, bounds.min_y, bounds.max_y)
            .flat_map(move |row| xs.clone().map(move |col| row * cols + col))
    }

    /// Own junctions separately so all repair cores are disjoint.
    fn seams(&self, half_width: f64, dbu: f64) -> Vec<BoundsNm> {
        if half_width == 0.0 {
            return Vec::new();
        }
        fn bands(axis: &[f64], half_width: f64, dbu: f64) -> Vec<(f64, f64)> {
            axis.iter()
                .enumerate()
                .map(|(i, &edge)| {
                    if i == 0 || i == axis.len() - 1 {
                        return (edge, edge);
                    }
                    let half = |span: f64| {
                        let dbus = (span / dbu).round();
                        ((dbus / 2.0).floor() * dbu).min(half_width)
                    };
                    let (left, right) = (half(edge - axis[i - 1]), half(axis[i + 1] - edge));
                    if left == 0.0 || right == 0.0 {
                        (edge, edge)
                    } else {
                        (edge - left, edge + right)
                    }
                })
                .collect()
        }
        let xs = bands(&self.xs, half_width, dbu);
        let ys = bands(&self.ys, half_width, dbu);
        let mut seams = Vec::new();
        let mut push = |x: (f64, f64), y: (f64, f64)| {
            if x.0 < x.1 && y.0 < y.1 {
                seams.push(box_nm(x.0, y.0, x.1, y.1));
            }
        };
        for &x in &xs {
            for row in ys.windows(2) {
                push(x, (row[0].1, row[1].0));
            }
            for &y in &ys {
                push(x, y);
            }
        }
        for &y in &ys {
            for col in xs.windows(2) {
                push((col[0].1, col[1].0), y);
            }
        }
        seams
    }
}

/// A geometry bucket index is shared by the tile workers and seam verification.
struct GeometryIndex<'a> {
    plan: &'a TilePlan,
    polygons: &'a [PolygonNm],
    buckets: Vec<Vec<usize>>,
    dbu: f64,
}

impl<'a> GeometryIndex<'a> {
    fn new(plan: &'a TilePlan, polygons: &'a [PolygonNm], dbu: f64) -> Self {
        let mut buckets = vec![Vec::new(); plan.tile_count()];
        for (id, polygon) in polygons.iter().enumerate() {
            if let Some(bounds) = BoundsNm::from_polygons(std::slice::from_ref(polygon)) {
                for bucket in plan.buckets(bounds) {
                    buckets[bucket].push(id);
                }
            }
        }
        Self {
            plan,
            polygons,
            buckets,
            dbu,
        }
    }

    fn clip(&self, bounds: BoundsNm) -> Result<Vec<PolygonNm>> {
        let mut ids: Vec<usize> = self
            .plan
            .buckets(bounds)
            .flat_map(|bucket| self.buckets[bucket].iter().copied())
            .collect();
        ids.sort_unstable();
        ids.dedup();
        let polys: Vec<PolygonNm> = ids
            .into_iter()
            .map(|id| self.polygons[id].clone())
            .collect();
        intersect_polygons_nm(&polys, &rectangle(bounds), self.dbu)
    }
}

struct TileSolver<'a> {
    target: GeometryIndex<'a>,
    optical: &'a OpticalParams,
    config: &'a SolverConfig,
    overlap_nm: f64,
    heal_nm: f64,
}

impl TileSolver<'_> {
    fn grid(&self, bounds: BoundsNm) -> Result<GridSpec> {
        GridSpec::for_tile(bounds, self.config.pixel_nm, self.config.halo_nm)
    }

    fn solve_core(&self, core: BoundsNm) -> Result<(bool, Vec<PolygonNm>)> {
        let work = core.expand(self.overlap_nm);
        let target = self.target.clip(work)?;
        if target.is_empty() {
            return Ok((false, Vec::new()));
        }
        let sim = OpticalSimulator::new(self.grid(work)?, self.optical.clone())?;
        let mask = solve_tile(&target, &sim, self.config)?;
        Ok((
            true,
            intersect_polygons_nm(&mask, &rectangle(core), self.target.dbu)?,
        ))
    }

    fn inspect_seam(
        &self,
        band: BoundsNm,
        mask: &GeometryIndex<'_>,
        propose: bool,
    ) -> Result<(SeamError, Option<Vec<PolygonNm>>)> {
        let work = band.expand(self.overlap_nm);
        let target = self.target.clip(work)?;
        let current = mask.clip(work)?;
        if target.is_empty() && current.is_empty() {
            return Ok((SeamError::default(), None));
        }
        let sim = OpticalSimulator::new(self.grid(work)?, self.optical.clone())?;
        let target_image = mask_image(&target, &sim.grid);
        let watch = band.expand(self.heal_nm.min(self.overlap_nm));
        let score = |geometry: &[PolygonNm]| {
            let aerial = sim.simulate_nominal(&mask_image(geometry, &sim.grid));
            let print = sim.params.resist.apply_binary(&aerial);
            let mut score = SeamError::default();
            for (i, (&actual, &expected)) in print.iter().zip(&target_image).enumerate() {
                if actual == expected {
                    continue;
                }
                let (x, y) = sim.grid.pixel_center_nm(i % sim.grid.nx, i / sim.grid.nx);
                let contains =
                    |r: BoundsNm| r.min_x <= x && x < r.max_x && r.min_y <= y && y < r.max_y;
                if contains(band) {
                    score.band_error_pixels += 1;
                } else if contains(watch) && contains(self.target.plan.bounds()) {
                    score.guard_error_pixels += 1;
                }
            }
            score
        };
        let before = score(&current);
        if !propose || before.band_error_pixels == 0 {
            return Ok((before, None));
        }

        let rect = rectangle(band);
        let dbu = self.target.dbu;
        let patch = solve_tile(&target, &sim, self.config)?;
        let patch = intersect_polygons_nm(&patch, &rect, dbu)?;
        let mut candidate = difference_polygons_nm(&current, std::slice::from_ref(&rect), dbu)?;
        candidate.extend(patch.iter().cloned());
        let after = score(&candidate);
        Ok((
            before,
            (after.band_error_pixels < before.band_error_pixels && after.no_worse_than(before))
                .then_some(patch),
        ))
    }
}

fn mask_image(polygons: &[PolygonNm], grid: &GridSpec) -> Vec<f64> {
    binarize_mask(&rasterize_polygons(polygons, grid, MASK_SUPERSAMPLE))
}

/// Stitch a target layer on the original DBU lattice, without allocating a full-chip FFT grid.
pub fn run_tiled_solver(
    polygons: &[PolygonNm],
    dbu_nm: f64,
    optical: &OpticalParams,
    solver: &SolverConfig,
    tiling: &TilingConfig,
) -> Result<TiledResult> {
    if !dbu_nm.is_finite() || dbu_nm <= 0.0 {
        return Err(invalid("DBU must be positive and finite"));
    }
    if !tiling.tile_size_nm.is_finite() || tiling.tile_size_nm < dbu_nm {
        return Err(invalid("tile_size_nm must be at least one DBU and finite"));
    }
    if [tiling.overlap_nm, tiling.heal_nm, solver.halo_nm]
        .iter()
        .any(|&v| v < 0.0 || !v.is_finite())
    {
        return Err(invalid(
            "overlap, solver halo and healing widths must be finite and nonnegative",
        ));
    }
    let jobs = tiling
        .jobs
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get().min(4)));
    if jobs == 0 {
        return Err(invalid("jobs must be positive"));
    }
    let tile_dbu = (tiling.tile_size_nm / dbu_nm).floor() as i64;
    let overlap = (tiling.overlap_nm / dbu_nm).ceil() * dbu_nm;
    let heal = (tiling.heal_nm / dbu_nm).ceil() * dbu_nm;
    let outer = overlap.max(solver.halo_nm);
    let bounds = BoundsNm::from_polygons(polygons)
        .ok_or_else(|| NanoOpcError::InvalidGeometry("tile target layer is empty".into()))?
        .expand(outer);
    let plan = TilePlan {
        xs: edges(bounds.min_x, bounds.max_x, dbu_nm, tile_dbu)?,
        ys: edges(bounds.min_y, bounds.max_y, dbu_nm, tile_dbu)?,
    };
    let work = TileSolver {
        target: GeometryIndex::new(&plan, polygons, dbu_nm),
        optical,
        config: solver,
        overlap_nm: overlap,
        heal_nm: heal,
    };
    // install() keeps nested Rayon work from optics and the tile tasks in the same pool.
    // https://docs.rs/rayon/1.12.0/rayon/struct.ThreadPool.html#method.install
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(jobs)
        .build()
        .map_err(|err| NanoOpcError::Solver(format!("could not create tile worker pool: {err}")))?;
    pool.install(|| assemble(&plan, &work, jobs))
}

fn assemble(plan: &TilePlan, solver: &TileSolver<'_>, jobs: usize) -> Result<TiledResult> {
    let dbu = solver.target.dbu;
    let tiles: Vec<_> = plan
        .cores()
        .par_iter()
        .map(|&core| solver.solve_core(core))
        .collect::<Result<_>>()?;
    let solved_tiles = tiles.iter().filter(|(solved, _)| *solved).count();
    let stitched: Vec<PolygonNm> = tiles.into_iter().flat_map(|(_, mask)| mask).collect();
    let bands = plan.seams(solver.heal_nm, dbu);
    let baseline = GeometryIndex::new(plan, &stitched, dbu);
    let measurements: Vec<_> = bands
        .par_iter()
        .map(|&band| solver.inspect_seam(band, &baseline, true))
        .collect::<Result<_>>()?;
    let repair_boxes: Vec<_> = bands
        .iter()
        .zip(&measurements)
        .filter(|(_, (_, patch))| patch.is_some())
        .map(|(&band, _)| rectangle(band))
        .collect();
    let proposed = if repair_boxes.is_empty() {
        None
    } else {
        let mut combined = difference_polygons_nm(&stitched, &repair_boxes, dbu)?;
        combined.extend(
            measurements
                .iter()
                .filter_map(|(_, patch)| patch.as_ref())
                .flatten()
                .cloned(),
        );
        Some(union_polygons_nm(&combined, dbu)?)
    };

    let mut seams: Vec<_> = bands
        .into_iter()
        .zip(measurements)
        .map(|(bounds_nm, (before, patch))| SeamReport {
            bounds_nm,
            before,
            after: before,
            repaired: patch.is_some(),
        })
        .collect();
    let mut repairs_reverted = false;
    let optimized_polygons = if let Some(mask) = proposed {
        let final_mask = GeometryIndex::new(plan, &mask, dbu);
        seams.par_iter_mut().try_for_each(|seam| -> Result<()> {
            seam.after = solver.inspect_seam(seam.bounds_nm, &final_mask, false)?.0;
            Ok(())
        })?;
        // Disjoint write regions can still interact optically. Check the assembled mask.
        if seams
            .iter()
            .all(|seam| seam.after.no_worse_than(seam.before))
        {
            mask
        } else {
            repairs_reverted = true;
            for seam in &mut seams {
                seam.after = seam.before;
                seam.repaired = false;
            }
            union_polygons_nm(&stitched, dbu)?
        }
    } else {
        union_polygons_nm(&stitched, dbu)?
    };
    Ok(TiledResult {
        optimized_polygons,
        report: TilingReport {
            bounds_nm: plan.bounds(),
            dbu_nm: dbu,
            rows: plan.ys.len() - 1,
            columns: plan.xs.len() - 1,
            tile_count: plan.tile_count(),
            solved_tiles,
            jobs,
            overlap_nm: solver.overlap_nm,
            max_heal_nm: solver.heal_nm,
            repairs_reverted,
            seams,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solvers::SolverKind;

    fn unoptimized() -> SolverConfig {
        SolverConfig {
            solver: SolverKind::MbopcEpe,
            max_iters: 0,
            pixel_nm: 8.0,
            halo_nm: 32.0,
            ..SolverConfig::default()
        }
    }

    #[test]
    fn disjoint_tile_cores_reconstruct_crossing_geometry_on_the_source_grid() {
        let target = [
            PolygonNm::rect(-15.5, 7.5, 143.0, 49.0),
            PolygonNm::rect(58.0, -20.0, 104.5, 113.0),
        ];
        let optical = OpticalParams::gaussian_teaching();
        let config = TilingConfig {
            tile_size_nm: 110.0,
            overlap_nm: 40.0,
            heal_nm: 0.0,
            jobs: Some(2),
        };
        let result = run_tiled_solver(&target, 0.5, &optical, &unoptimized(), &config).unwrap();
        assert!(result.report.rows > 1 && result.report.columns > 1);
        assert!(result.report.solved_tiles > 1);
        let expected = union_polygons_nm(&target, 0.5).unwrap();
        assert!(
            difference_polygons_nm(&result.optimized_polygons, &expected, 0.5)
                .unwrap()
                .is_empty()
        );
        assert!(
            difference_polygons_nm(&expected, &result.optimized_polygons, 0.5)
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn cross_seam_window_repairs_a_reproducible_gap() {
        let plan = TilePlan {
            xs: vec![-20.0, 100.0, 220.0],
            ys: vec![-20.0, 120.0],
        };
        let target = [PolygonNm::rect(0.0, 0.0, 200.0, 100.0)];
        let broken = [
            PolygonNm::rect(0.0, 0.0, 76.0, 100.0),
            PolygonNm::rect(124.0, 0.0, 200.0, 100.0),
        ];
        let solver = TileSolver {
            target: GeometryIndex::new(&plan, &target, 1.0),
            optical: &OpticalParams::gaussian_teaching(),
            config: &unoptimized(),
            overlap_nm: 80.0,
            heal_nm: 32.0,
        };
        let band = plan.seams(solver.heal_nm, 1.0)[0];
        let (before, patch) = solver
            .inspect_seam(band, &GeometryIndex::new(&plan, &broken, 1.0), true)
            .unwrap();
        assert!(before.band_error_pixels > 0);
        let mut repaired = difference_polygons_nm(&broken, &[rectangle(band)], 1.0).unwrap();
        repaired.extend(patch.expect("cross-seam correction passes the optical check"));
        let repaired = union_polygons_nm(&repaired, 1.0).unwrap();
        assert!(
            difference_polygons_nm(&target, &repaired, 1.0)
                .unwrap()
                .is_empty()
        );
        let (after, _) = solver
            .inspect_seam(band, &GeometryIndex::new(&plan, &repaired, 1.0), false)
            .unwrap();
        assert!(after.band_error_pixels < before.band_error_pixels);
        assert!(after.no_worse_than(before));
    }
}
