use std::collections::HashMap;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::error::{NanoOpcError, Result};
use crate::geometry::PolygonNm;
use crate::layout_io::BoundsNm;

pub(crate) const MASK_SUPERSAMPLE: usize = 2;

/// Binarize a mask by treating pixels with at least half coverage as on.
pub(crate) fn binarize_mask(mask: &[f64]) -> Vec<f64> {
    mask.iter()
        .map(|&value| if value >= 0.5 { 1.0 } else { 0.0 })
        .collect()
}

/// Uniform 2D simulation grid specification in nanometres.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GridSpec {
    pub origin_x_nm: f64,
    pub origin_y_nm: f64,
    pub pixel_nm: f64,
    pub nx: usize,
    pub ny: usize,
    pub halo_nm: f64,
}

impl GridSpec {
    /// Choose the next 5-smooth (2^a * 3^b * 5^c) even FFT-friendly grid dimension >= n.
    pub fn next_fft_size(n: usize) -> usize {
        let mut candidate = n.max(32);
        if candidate % 2 == 1 {
            candidate += 1;
        }
        loop {
            let mut m = candidate;
            for p in [2, 3, 5] {
                while m.is_multiple_of(p) {
                    m /= p;
                }
            }
            if m == 1 {
                return candidate;
            }
            candidate += 2;
        }
    }

    /// Construct a simulation grid enclosing `roi_nm` expanded by `halo_nm` on all sides.
    pub fn from_roi(roi_nm: BoundsNm, pixel_nm: f64, halo_nm: f64) -> Result<Self> {
        Self::build(roi_nm, pixel_nm, halo_nm, false)
    }

    /// A fixed global image lattice keeps neighboring tile and seam simulations in phase.
    pub(crate) fn for_tile(roi_nm: BoundsNm, pixel_nm: f64, halo_nm: f64) -> Result<Self> {
        Self::build(roi_nm, pixel_nm, halo_nm, true)
    }

    fn build(roi_nm: BoundsNm, pixel_nm: f64, halo_nm: f64, aligned: bool) -> Result<Self> {
        if !pixel_nm.is_finite() || pixel_nm <= 0.0 {
            return Err(NanoOpcError::InvalidParameter(
                "pixel_nm must be strictly positive".into(),
            ));
        }
        let mut expanded = roi_nm.expand(halo_nm.max(0.0));
        if aligned {
            expanded.min_x = (expanded.min_x / pixel_nm).floor() * pixel_nm;
            expanded.min_y = (expanded.min_y / pixel_nm).floor() * pixel_nm;
        }
        let raw_nx = (expanded.width() / pixel_nm).ceil() as usize;
        let raw_ny = (expanded.height() / pixel_nm).ceil() as usize;
        let nx = Self::next_fft_size(raw_nx.max(32));
        let ny = Self::next_fft_size(raw_ny.max(32));
        let total_w = nx as f64 * pixel_nm;
        let total_h = ny as f64 * pixel_nm;
        let cx = 0.5 * (roi_nm.min_x + roi_nm.max_x);
        let cy = 0.5 * (roi_nm.min_y + roi_nm.max_y);
        Ok(Self {
            origin_x_nm: if aligned {
                expanded.min_x
            } else {
                cx - 0.5 * total_w
            },
            origin_y_nm: if aligned {
                expanded.min_y
            } else {
                cy - 0.5 * total_h
            },
            pixel_nm,
            nx,
            ny,
            halo_nm,
        })
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.nx * self.ny
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.nx == 0 || self.ny == 0
    }

    #[inline]
    pub fn pixel_center_nm(&self, ix: usize, iy: usize) -> (f64, f64) {
        (
            self.origin_x_nm + (ix as f64 + 0.5) * self.pixel_nm,
            self.origin_y_nm + (iy as f64 + 0.5) * self.pixel_nm,
        )
    }

    #[inline]
    pub fn nm_to_pixel_f(&self, x_nm: f64, y_nm: f64) -> (f64, f64) {
        (
            (x_nm - self.origin_x_nm) / self.pixel_nm - 0.5,
            (y_nm - self.origin_y_nm) / self.pixel_nm - 0.5,
        )
    }

    pub fn bounds_nm(&self) -> BoundsNm {
        BoundsNm {
            min_x: self.origin_x_nm,
            min_y: self.origin_y_nm,
            max_x: self.origin_x_nm + self.nx as f64 * self.pixel_nm,
            max_y: self.origin_y_nm + self.ny as f64 * self.pixel_nm,
        }
    }
}

/// Fast parallel scanline rasterization of polygons onto `GridSpec` with optional supersampling
/// (`supersample = 1` for binary center-point sampling, `2` or `4` for anti-aliased edge coverage).
pub fn rasterize_polygons(polygons: &[PolygonNm], grid: &GridSpec, supersample: usize) -> Vec<f64> {
    let ss = supersample.clamp(1, 8);
    let nx = grid.nx;
    let ny = grid.ny;
    let mut out = vec![0.0f64; nx * ny];
    if polygons.is_empty() || nx == 0 || ny == 0 {
        return out;
    }

    // Flatten edges once for fast scanline intersection checks.
    struct Edge {
        x0: f64,
        y0: f64,
        x1: f64,
        y1: f64,
        min_y: f64,
        max_y: f64,
    }
    let mut edges = Vec::new();
    for poly in polygons {
        let n = poly.points.len();
        if n < 3 {
            continue;
        }
        for i in 0..n {
            let (x0, y0) = poly.points[i];
            let (x1, y1) = poly.points[(i + 1) % n];
            if (y1 - y0).abs() > 1e-12 {
                edges.push(Edge {
                    x0,
                    y0,
                    x1,
                    y1,
                    min_y: y0.min(y1),
                    max_y: y0.max(y1),
                });
            }
        }
    }

    let inv_ss2 = 1.0 / (ss * ss) as f64;
    let inv_px = 1.0 / grid.pixel_nm;
    let ox = grid.origin_x_nm;
    let oy = grid.origin_y_nm;
    let px = grid.pixel_nm;

    out.par_chunks_mut(nx).enumerate().for_each(|(iy, row)| {
        let mut xs = Vec::with_capacity(32);
        for sy in 0..ss {
            let y = oy + (iy as f64 + (sy as f64 + 0.5) / ss as f64) * px;
            xs.clear();
            for e in &edges {
                if y >= e.min_y && y < e.max_y {
                    let t = (y - e.y0) / (e.y1 - e.y0);
                    xs.push(e.x0 + t * (e.x1 - e.x0));
                }
            }
            if xs.len() < 2 {
                continue;
            }
            xs.sort_by(|a, b| a.total_cmp(b));
            for &[x_start, x_end] in xs.as_chunks::<2>().0 {
                if x_end <= x_start {
                    continue;
                }
                let ix0 =
                    (((x_start - ox) * inv_px).floor() as isize).clamp(0, nx as isize) as usize;
                let ix1 = (((x_end - ox) * inv_px).ceil() as isize).clamp(0, nx as isize) as usize;
                if ss == 1 {
                    for (ix, cell) in row.iter_mut().enumerate().take(ix1).skip(ix0) {
                        let x_mid = ox + (ix as f64 + 0.5) * px;
                        if x_mid >= x_start && x_mid < x_end {
                            *cell = 1.0;
                        }
                    }
                } else {
                    for (ix, cell) in row.iter_mut().enumerate().take(ix1).skip(ix0) {
                        let cell_l = ox + ix as f64 * px;
                        let cell_r = cell_l + px;
                        if cell_l >= x_start && cell_r <= x_end {
                            *cell += ss as f64 * inv_ss2;
                        } else {
                            let mut hits = 0usize;
                            for sx in 0..ss {
                                let x_sub = cell_l + (sx as f64 + 0.5) / ss as f64 * px;
                                if x_sub >= x_start && x_sub < x_end {
                                    hits += 1;
                                }
                            }
                            *cell += hits as f64 * inv_ss2;
                        }
                    }
                }
            }
        }
        for v in row.iter_mut() {
            *v = v.clamp(0.0, 1.0);
        }
    });

    out
}

/// Bilinearly sample a 2D scalar field at physical nanometre coordinates `(x_nm, y_nm)`.
#[inline]
pub fn bilinear_sample(field: &[f64], grid: &GridSpec, x_nm: f64, y_nm: f64) -> f64 {
    let (fx, fy) = grid.nm_to_pixel_f(x_nm, y_nm);
    let max_x = (grid.nx - 1) as f64;
    let max_y = (grid.ny - 1) as f64;
    let cx = fx.clamp(0.0, max_x);
    let cy = fy.clamp(0.0, max_y);
    let x0 = cx.floor() as usize;
    let y0 = cy.floor() as usize;
    let x1 = (x0 + 1).min(grid.nx - 1);
    let y1 = (y0 + 1).min(grid.ny - 1);
    let tx = cx - x0 as f64;
    let ty = cy - y0 as f64;

    let v00 = field[y0 * grid.nx + x0];
    let v10 = field[y0 * grid.nx + x1];
    let v01 = field[y1 * grid.nx + x0];
    let v11 = field[y1 * grid.nx + x1];

    let a = v00 + tx * (v10 - v00);
    let b = v01 + tx * (v11 - v01);
    a + ty * (b - a)
}

/// Central-difference spatial gradient `(dI/dx, dI/dy)` in `1/nm` at `(x_nm, y_nm)`.
#[inline]
pub fn bilinear_gradient(field: &[f64], grid: &GridSpec, x_nm: f64, y_nm: f64) -> (f64, f64) {
    let h = 0.5 * grid.pixel_nm;
    let gx = (bilinear_sample(field, grid, x_nm + h, y_nm)
        - bilinear_sample(field, grid, x_nm - h, y_nm))
        / (2.0 * h);
    let gy = (bilinear_sample(field, grid, x_nm, y_nm + h)
        - bilinear_sample(field, grid, x_nm, y_nm - h))
        / (2.0 * h);
    (gx, gy)
}

// Ramer–Douglas–Peucker [ramer1972, douglas1973peucker].
fn rdp_simplify(pts: &[(f64, f64)], eps: f64) -> Vec<(f64, f64)> {
    if pts.len() <= 3 || eps <= 1e-6 {
        return pts.to_vec();
    }
    let first = pts[0];
    let last = pts[pts.len() - 1];
    let dx = last.0 - first.0;
    let dy = last.1 - first.1;
    let denom = dx.hypot(dy);
    let mut max_dist = 0.0;
    let mut max_idx = 0usize;
    for (i, &p) in pts.iter().enumerate().skip(1).take(pts.len() - 2) {
        let dist = if denom < 1e-12 {
            (p.0 - first.0).hypot(p.1 - first.1)
        } else {
            ((p.0 - first.0) * dy - (p.1 - first.1) * dx).abs() / denom
        };
        if dist > max_dist {
            max_dist = dist;
            max_idx = i;
        }
    }
    if max_dist > eps {
        let mut left = rdp_simplify(&pts[..=max_idx], eps);
        let right = rdp_simplify(&pts[max_idx..], eps);
        left.pop();
        left.extend(right);
        left
    } else {
        vec![first, last]
    }
}

/// Extract closed iso-contours at `threshold` using Marching Squares + loop stitching + RDP simplification.
/// See `vtkMarchingSquares` in docs/REFERENCES.md for the 2D isoline algorithm.
/// Returns clean polygons in nanometre coordinates suitable for aerial contour display and OASIS export.
pub fn extract_contours(
    field: &[f64],
    grid: &GridSpec,
    threshold: f64,
    simplify_tol_nm: f64,
) -> Vec<PolygonNm> {
    let min_area = (grid.pixel_nm * grid.pixel_nm) * 1.5;
    trace_contours(field, grid, threshold, simplify_tol_nm, false)
        .into_iter()
        .map(PolygonNm::ensure_ccw)
        .filter(|polygon| polygon.signed_area().abs() >= min_area)
        .collect()
}

/// Trace unsimplified boundaries for region export. Outer and hole loops retain opposite winding.
pub(crate) fn trace_closed_contours(
    field: &[f64],
    grid: &GridSpec,
    threshold: f64,
) -> Vec<PolygonNm> {
    trace_contours(field, grid, threshold, 0.0, true)
}

fn trace_contours(
    field: &[f64],
    grid: &GridSpec,
    threshold: f64,
    simplify_tol_nm: f64,
    require_closed: bool,
) -> Vec<PolygonNm> {
    let nx = grid.nx;
    let ny = grid.ny;
    if nx < 2 || ny < 2 {
        return Vec::new();
    }

    // Pad field with a 1-pixel zero border so features touching grid edges still form closed contours.
    let pnx = nx + 2;
    let pny = ny + 2;
    let val = |px: usize, py: usize| -> f64 {
        if px == 0 || py == 0 || px == pnx - 1 || py == pny - 1 {
            0.0
        } else {
            field[(py - 1) * nx + (px - 1)]
        }
    };

    // Quantized endpoint key for exact segment chaining (0.01 nm resolution).
    let quant = |p: (f64, f64)| -> (i64, i64) {
        ((p.0 * 100.0).round() as i64, (p.1 * 100.0).round() as i64)
    };
    let interp = |p0: (f64, f64), p1: (f64, f64), v0: f64, v1: f64| -> (f64, f64) {
        let dv = v1 - v0;
        let t = if dv.abs() < 1e-12 {
            0.5
        } else {
            ((threshold - v0) / dv).clamp(0.0, 1.0)
        };
        (p0.0 + t * (p1.0 - p0.0), p0.1 + t * (p1.1 - p0.1))
    };

    let mut raw_segs: Vec<((f64, f64), (f64, f64))> = Vec::new();

    for py in 0..(pny - 1) {
        let y0 = grid.origin_y_nm + (py as f64 - 0.5) * grid.pixel_nm;
        let y1 = y0 + grid.pixel_nm;
        for px in 0..(pnx - 1) {
            let v00 = val(px, py);
            let v10 = val(px + 1, py);
            let v11 = val(px + 1, py + 1);
            let v01 = val(px, py + 1);

            let idx = (usize::from(v00 >= threshold))
                | (usize::from(v10 >= threshold) << 1)
                | (usize::from(v11 >= threshold) << 2)
                | (usize::from(v01 >= threshold) << 3);

            if idx == 0 || idx == 15 {
                continue;
            }

            let x0 = grid.origin_x_nm + (px as f64 - 0.5) * grid.pixel_nm;
            let x1 = x0 + grid.pixel_nm;

            let e_bottom = interp((x0, y0), (x1, y0), v00, v10);
            let e_right = interp((x1, y0), (x1, y1), v10, v11);
            let e_top = interp((x0, y1), (x1, y1), v01, v11);
            let e_left = interp((x0, y0), (x0, y1), v00, v01);

            // Directed Marching Squares edges give exterior and hole loops opposite winding.
            match idx {
                1 => raw_segs.push((e_left, e_bottom)),
                2 => raw_segs.push((e_bottom, e_right)),
                3 => raw_segs.push((e_left, e_right)),
                4 => raw_segs.push((e_right, e_top)),
                5 => {
                    let center = 0.25 * (v00 + v10 + v11 + v01);
                    if center >= threshold {
                        raw_segs.push((e_left, e_top));
                        raw_segs.push((e_right, e_bottom));
                    } else {
                        raw_segs.push((e_left, e_bottom));
                        raw_segs.push((e_right, e_top));
                    }
                }
                6 => raw_segs.push((e_bottom, e_top)),
                7 => raw_segs.push((e_left, e_top)),
                8 => raw_segs.push((e_top, e_left)),
                9 => raw_segs.push((e_top, e_bottom)),
                10 => {
                    let center = 0.25 * (v00 + v10 + v11 + v01);
                    if center >= threshold {
                        raw_segs.push((e_bottom, e_left));
                        raw_segs.push((e_top, e_right));
                    } else {
                        raw_segs.push((e_bottom, e_right));
                        raw_segs.push((e_top, e_left));
                    }
                }
                11 => raw_segs.push((e_top, e_right)),
                12 => raw_segs.push((e_right, e_left)),
                13 => raw_segs.push((e_right, e_bottom)),
                14 => raw_segs.push((e_bottom, e_left)),
                _ => {}
            }
        }
    }

    // Stitch oriented segments into closed loops.
    let mut adj: HashMap<(i64, i64), Vec<usize>> = HashMap::with_capacity(raw_segs.len());
    for (i, &(a, _)) in raw_segs.iter().enumerate() {
        adj.entry(quant(a)).or_default().push(i);
    }

    let mut visited = vec![false; raw_segs.len()];
    let mut contours = Vec::new();
    for start in 0..raw_segs.len() {
        if visited[start] {
            continue;
        }
        visited[start] = true;
        let (p0, mut curr_p) = raw_segs[start];
        let start_key = quant(p0);
        let mut loop_pts = vec![p0, curr_p];

        let mut steps = 0usize;
        while quant(curr_p) != start_key && steps < raw_segs.len() {
            steps += 1;
            let key = quant(curr_p);
            let next_idx = adj
                .get(&key)
                .and_then(|list| list.iter().copied().find(|&idx| !visited[idx]));
            match next_idx {
                Some(idx) => {
                    visited[idx] = true;
                    curr_p = raw_segs[idx].1;
                    loop_pts.push(curr_p);
                }
                None => break,
            }
        }

        if loop_pts.len() >= 4 && (!require_closed || quant(curr_p) == start_key) {
            // Simplify closed loop cleanly
            let simplified = if simplify_tol_nm > 1e-4 && loop_pts.len() > 6 {
                let mut s = rdp_simplify(&loop_pts, simplify_tol_nm);
                if s.len() >= 2
                    && (s[0].0 - s[s.len() - 1].0).hypot(s[0].1 - s[s.len() - 1].1) < 1e-4
                {
                    s.pop();
                }
                s
            } else {
                loop_pts.pop();
                loop_pts
            };
            if simplified.len() >= 3 {
                contours.push(PolygonNm::new(simplified));
            }
        }
    }

    contours
}
