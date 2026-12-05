use layouttk::Point;
use layouttk::geometry::{self, BooleanOp, Join};
use serde::{Deserialize, Serialize};

use crate::error::{NanoOpcError, Result};

/// A simple 2D polygon in nanometre coordinates (implicitly closed, CCW outer boundary).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PolygonNm {
    pub points: Vec<(f64, f64)>,
}

impl PolygonNm {
    pub fn new(points: Vec<(f64, f64)>) -> Self {
        Self { points }
    }

    pub fn rect(min_x: f64, min_y: f64, max_x: f64, max_y: f64) -> Self {
        Self {
            points: vec![
                (min_x, min_y),
                (max_x, min_y),
                (max_x, max_y),
                (min_x, max_y),
            ],
        }
    }

    /// Clean-room helper for T-junction construction via exact union.
    pub fn union_rect_fallback(self, other: Self) -> Self {
        match union_polygons_nm(&[self.clone(), other], 0.5) {
            Ok(mut v) if !v.is_empty() => v.remove(0),
            _ => self,
        }
    }

    /// Signed area via the shoelace formula (> 0 for CCW, < 0 for CW).
    pub fn signed_area(&self) -> f64 {
        let n = self.points.len();
        if n < 3 {
            return 0.0;
        }
        let (ox, oy) = self.points[0];
        let mut sum = 0.0;
        for edge in self.points[1..].windows(2) {
            let (x0, y0) = edge[0];
            let (x1, y1) = edge[1];
            sum += (x0 - ox) * (y1 - oy) - (x1 - ox) * (y0 - oy);
        }
        0.5 * sum
    }

    /// Convert a normalized, hole-free integer face without floating-point simplification.
    pub(crate) fn from_dbu_face(ring: Vec<Point>, dbu_nm: f64) -> Self {
        let mut poly = Self::new(
            ring.into_iter()
                .map(|p| (p.x as f64 * dbu_nm, p.y as f64 * dbu_nm))
                .collect(),
        );
        if poly.signed_area() < 0.0 {
            poly.points.reverse();
        }
        poly
    }

    pub fn ensure_ccw(mut self) -> Self {
        if self.signed_area() < 0.0 {
            self.points.reverse();
        }
        self.clean_collinear(1e-6)
    }

    /// Remove duplicate consecutive vertices and strictly collinear redundant points.
    pub fn clean_collinear(self, tol: f64) -> Self {
        let mut pts: Vec<(f64, f64)> = Vec::with_capacity(self.points.len());
        for p in self.points {
            if let Some(&(lx, ly)) = pts.last()
                && (p.0 - lx).hypot(p.1 - ly) <= tol
            {
                continue;
            }
            pts.push(p);
        }
        if pts.len() >= 2 {
            let first = pts[0];
            let last = *pts.last().unwrap();
            if (first.0 - last.0).hypot(first.1 - last.1) <= tol {
                pts.pop();
            }
        }
        if pts.len() < 3 {
            return Self { points: pts };
        }
        let mut cleaned = Vec::with_capacity(pts.len());
        let n = pts.len();
        for i in 0..n {
            let prev = pts[(i + n - 1) % n];
            let curr = pts[i];
            let next = pts[(i + 1) % n];
            let dx1 = curr.0 - prev.0;
            let dy1 = curr.1 - prev.1;
            let dx2 = next.0 - curr.0;
            let dy2 = next.1 - curr.1;
            let cross = (dx1 * dy2 - dy1 * dx2).abs();
            let scale = dx1.hypot(dy1) * dx2.hypot(dy2);
            if scale > tol * tol && cross > tol * scale.sqrt().max(1.0) {
                cleaned.push(curr);
            }
        }
        Self { points: cleaned }
    }

    pub fn is_manhattan(&self, tol: f64) -> bool {
        let n = self.points.len();
        if n < 4 {
            return false;
        }
        for i in 0..n {
            let (x0, y0) = self.points[i];
            let (x1, y1) = self.points[(i + 1) % n];
            if (x1 - x0).abs() > tol && (y1 - y0).abs() > tol {
                return false;
            }
        }
        true
    }
}

/// Owns the quantization and normalization rules at the layouttk boundary.
struct PolygonGrid {
    units_per_nm: f64,
}

impl PolygonGrid {
    fn new(grid_nm: f64) -> Self {
        let dbu_nm = if grid_nm.is_finite() && grid_nm > 0.0 {
            grid_nm
        } else {
            1e-3
        };
        Self {
            units_per_nm: 1.0 / dbu_nm,
        }
    }

    fn rings(&self, polygons: &[PolygonNm]) -> Vec<Vec<Point>> {
        let mut rings = Vec::new();
        for poly in polygons {
            let ring: Vec<Point> = poly
                .points
                .iter()
                .map(|&(x, y)| Point {
                    x: (x * self.units_per_nm).round() as i64,
                    y: (y * self.units_per_nm).round() as i64,
                })
                .collect();
            if ring.len() >= 3
                && let Ok(normalized) = geometry::normalize_ring(ring)
            {
                rings.extend(normalized);
            }
        }
        rings
    }

    fn polygons(&self, region: &[Vec<Point>]) -> Result<Vec<PolygonNm>> {
        let fractured = geometry::fracture(region, usize::MAX)?;
        Ok(fractured
            .into_iter()
            .map(|ring| PolygonNm::from_dbu_face(ring, 1.0 / self.units_per_nm))
            .collect())
    }
}

/// Union arbitrary polygons on an integer sub-nanometre grid via `layouttk::geometry::boolean`.
pub fn union_polygons_nm(polygons: &[PolygonNm], grid_nm: f64) -> Result<Vec<PolygonNm>> {
    let grid = PolygonGrid::new(grid_nm);
    let rings = grid.rings(polygons);
    if rings.is_empty() {
        return Ok(Vec::new());
    }
    let merged = geometry::boolean(&rings, &[], BooleanOp::Union)?;
    grid.polygons(&merged)
}

/// Difference `subject \ clip` on an integer sub-nanometre grid via `layouttk::geometry::boolean`.
pub fn difference_polygons_nm(
    subject: &[PolygonNm],
    clip: &[PolygonNm],
    grid_nm: f64,
) -> Result<Vec<PolygonNm>> {
    if subject.is_empty() {
        return Ok(Vec::new());
    }
    if clip.is_empty() {
        return union_polygons_nm(subject, grid_nm);
    }
    let grid = PolygonGrid::new(grid_nm);
    let difference = geometry::boolean(
        &grid.rings(subject),
        &grid.rings(clip),
        BooleanOp::Difference,
    )?;
    grid.polygons(&difference)
}

/// Clip polygons on the same integer grid used to join the tile cores.
pub(crate) fn intersect_polygons_nm(
    subject: &[PolygonNm],
    clip: &PolygonNm,
    grid_nm: f64,
) -> Result<Vec<PolygonNm>> {
    if subject.is_empty() {
        return Ok(Vec::new());
    }
    let grid = PolygonGrid::new(grid_nm);
    let intersection = geometry::boolean(
        &grid.rings(subject),
        &grid.rings(std::slice::from_ref(clip)),
        BooleanOp::Intersection,
    )?;
    grid.polygons(&intersection)
}

/// Offset polygons outward (`delta_nm > 0`) or inward (`delta_nm < 0`) using `layouttk`.
pub fn offset_polygons_nm(
    polygons: &[PolygonNm],
    delta_nm: f64,
    grid_nm: f64,
) -> Result<Vec<PolygonNm>> {
    if polygons.is_empty() {
        return Ok(Vec::new());
    }
    let grid = PolygonGrid::new(grid_nm);
    let delta = delta_nm * grid.units_per_nm;
    if delta_nm.abs() < 1e-6 || delta.abs() < 1e-6 {
        return union_polygons_nm(polygons, grid_nm);
    }
    let shifted = geometry::offset(&grid.rings(polygons), delta, Join::Miter, 2.0, 0.25)?;
    grid.polygons(&shifted)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VertexKind {
    OriginalCorner,
    CornerSplit,
    FragmentSplit,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SegmentOrientation {
    Horizontal,
    Vertical,
    Angled,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SegmentTag {
    MainEdge,
    CornerAdjacent,
    LineEnd,
}

/// Explicit vertex dividing adjacent edge segments (reviewable directly in GUI & OASIS export).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SegmentationPoint {
    pub id: usize,
    pub polygon_id: usize,
    pub x_nm: f64,
    pub y_nm: f64,
    pub kind: VertexKind,
    pub prev_segment_id: usize,
    pub next_segment_id: usize,
}

/// Directed edge fragment along a target polygon boundary.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EdgeSegment {
    pub id: usize,
    pub polygon_id: usize,
    pub start: (f64, f64),
    pub end: (f64, f64),
    pub outward_normal: (f64, f64),
    pub orientation: SegmentOrientation,
    pub tag: SegmentTag,
    pub length_nm: f64,
    pub cumulative_shift_nm: f64,
}

impl EdgeSegment {
    pub fn midpoint(&self) -> (f64, f64) {
        (
            0.5 * (self.start.0 + self.end.0),
            0.5 * (self.start.1 + self.end.1),
        )
    }
}

/// Target evaluation site along an edge segment before optical simulation fills in intensity/EPE.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MepSite {
    pub id: usize,
    pub segment_id: usize,
    pub polygon_id: usize,
    pub x_nm: f64,
    pub y_nm: f64,
    pub normal: (f64, f64),
    pub tag: SegmentTag,
}

impl MepSite {
    pub(crate) fn on_segment(edge: &EdgeSegment, id: usize, fraction: f64) -> Self {
        Self {
            id,
            segment_id: edge.id,
            polygon_id: edge.polygon_id,
            x_nm: edge.start.0 + (edge.end.0 - edge.start.0) * fraction,
            y_nm: edge.start.1 + (edge.end.1 - edge.start.1) * fraction,
            normal: edge.outward_normal,
            tag: edge.tag,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FragmentationStrategy {
    #[default]
    CornerAware,
    DiffOpc,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MepPlacement {
    #[default]
    UniformPerFragment,
    FragmentMidpoint,
    BaselineMaxEpe,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(default)]
pub struct SegmentationConfig {
    pub fragmentation: FragmentationStrategy,
    pub mep_placement: MepPlacement,
    pub max_segment_len_nm: f64,
    pub corner_segment_len_nm: f64,
    pub min_segment_len_nm: f64,
    pub line_end_max_width_nm: f64,
    pub mep_spacing_nm: f64,
}

impl Default for SegmentationConfig {
    fn default() -> Self {
        Self {
            fragmentation: FragmentationStrategy::default(),
            mep_placement: MepPlacement::default(),
            max_segment_len_nm: 60.0,
            corner_segment_len_nm: 30.0,
            min_segment_len_nm: 15.0,
            line_end_max_width_nm: 110.0,
            mep_spacing_nm: 45.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SegmentationResult {
    pub polygons: Vec<PolygonNm>,
    pub segments: Vec<EdgeSegment>,
    pub segmentation_points: Vec<SegmentationPoint>,
    pub mep_sites: Vec<MepSite>,
    pub polygon_segment_ranges: Vec<(usize, usize)>,
}

fn classify_orientation(dx: f64, dy: f64) -> SegmentOrientation {
    if dy.abs() <= 1e-6 {
        SegmentOrientation::Horizontal
    } else if dx.abs() <= 1e-6 {
        SegmentOrientation::Vertical
    } else {
        SegmentOrientation::Angled
    }
}

// Midpoint-anchored fixed pitch from DiffOPC Algorithm 1, expressed in arc length.
// https://www.cse.cuhk.edu.hk/~byu/papers/C240-ICCAD2024-DiffOPC.pdf#page=3
fn centered_split_fractions(
    length_nm: f64,
    pitch_nm: f64,
    min_segment_nm: f64,
) -> impl Iterator<Item = f64> {
    let half = length_nm * 0.5;
    let steps = ((half - 1e-6) / pitch_nm).floor().max(0.0) as i64;
    // Redistribute a small end remainder across each half to avoid tiny corner edges.
    let remainder = half - steps as f64 * pitch_nm;
    let step_nm = if steps > 0 && remainder < min_segment_nm {
        half / (steps + 1) as f64
    } else {
        pitch_nm
    };
    (-steps..=steps).map(move |step| 0.5 + step as f64 * step_nm / length_nm)
}

/// Fragment target polygons and populate their geometry-based MEP sites.
pub fn segment_polygons(
    polygons: &[PolygonNm],
    cfg: &SegmentationConfig,
) -> Result<SegmentationResult> {
    let mut segmentation = fragment_polygons(polygons, cfg)?;
    segmentation.mep_sites = geometric_mep_sites(&segmentation.segments, cfg)?;
    Ok(segmentation)
}

/// Build edge fragments and their endpoints without placing any MEPs or simulating a mask.
pub fn fragment_polygons(
    polygons: &[PolygonNm],
    cfg: &SegmentationConfig,
) -> Result<SegmentationResult> {
    if polygons.is_empty() {
        return Err(NanoOpcError::InvalidGeometry(
            "cannot segment empty polygon list".into(),
        ));
    }
    let max_len = cfg.max_segment_len_nm.max(5.0);
    let corner_len = cfg.corner_segment_len_nm.max(5.0);
    let min_len = cfg.min_segment_len_nm.max(2.0);

    let mut clean_polys = Vec::with_capacity(polygons.len());
    let mut segments = Vec::new();
    let mut seg_points = Vec::new();
    let mut polygon_segment_ranges = Vec::with_capacity(polygons.len());

    for (poly_idx, raw_poly) in polygons.iter().enumerate() {
        let poly = raw_poly.clone().ensure_ccw();
        let n = poly.points.len();
        if n < 3 {
            continue;
        }
        let seg_start_idx = segments.len();

        // Precompute turn signs at each original vertex (for CCW polygon: cross > 0 => convex 90 deg corner).
        let mut is_convex = vec![false; n];
        for i in 0..n {
            let p_prev = poly.points[(i + n - 1) % n];
            let p_curr = poly.points[i];
            let p_next = poly.points[(i + 1) % n];
            let e1 = (p_curr.0 - p_prev.0, p_curr.1 - p_prev.1);
            let e2 = (p_next.0 - p_curr.0, p_next.1 - p_curr.1);
            is_convex[i] = e1.0 * e2.1 - e1.1 * e2.0 > 1e-6;
        }

        // Build ordered (point, vertex_kind) and segments for this polygon.
        let mut poly_vertices: Vec<((f64, f64), VertexKind)> = Vec::new();
        let mut poly_seg_tags: Vec<SegmentTag> = Vec::new();

        for i in 0..n {
            let a = poly.points[i];
            let b = poly.points[(i + 1) % n];
            let dx = b.0 - a.0;
            let dy = b.1 - a.1;
            let len = dx.hypot(dy);
            if len < 1e-6 {
                continue;
            }
            let next_i = (i + 1) % n;
            let is_line_end = is_convex[i] && is_convex[next_i] && len <= cfg.line_end_max_width_nm;

            poly_vertices.push((a, VertexKind::OriginalCorner));

            // Midpoint-anchored fragmentation, adapted from Algorithm 1 [chen2024diffopc].
            if cfg.fragmentation == FragmentationStrategy::DiffOpc {
                poly_seg_tags.push(if is_line_end {
                    SegmentTag::LineEnd
                } else {
                    SegmentTag::CornerAdjacent
                });
                let mut cuts = centered_split_fractions(len, max_len, min_len).peekable();
                while let Some(fraction) = cuts.next() {
                    let point = (a.0 + dx * fraction, a.1 + dy * fraction);
                    poly_vertices.push((point, VertexKind::FragmentSplit));
                    poly_seg_tags.push(if is_line_end {
                        SegmentTag::LineEnd
                    } else if cuts.peek().is_none() {
                        SegmentTag::CornerAdjacent
                    } else {
                        SegmentTag::MainEdge
                    });
                }
                continue;
            }

            if is_line_end || len <= corner_len * 1.6 {
                poly_seg_tags.push(if is_line_end {
                    SegmentTag::LineEnd
                } else {
                    SegmentTag::CornerAdjacent
                });
                continue;
            }

            // Place corner-adjacent splits at both ends if edge is long enough.
            if len >= 2.0 * corner_len + min_len {
                let t0 = corner_len / len;
                let t1 = 1.0 - corner_len / len;
                let mid_len = len - 2.0 * corner_len;
                let n_mid = (mid_len / max_len).ceil().max(1.0) as usize;

                // First segment: [0, t0] (CornerAdjacent)
                poly_seg_tags.push(SegmentTag::CornerAdjacent);
                poly_vertices.push(((a.0 + dx * t0, a.1 + dy * t0), VertexKind::CornerSplit));

                // Middle segments: [t0, t1] subdivided into n_mid parts (MainEdge)
                for k in 0..n_mid {
                    poly_seg_tags.push(SegmentTag::MainEdge);
                    if k + 1 < n_mid {
                        let tk = t0 + (t1 - t0) * ((k + 1) as f64 / n_mid as f64);
                        poly_vertices
                            .push(((a.0 + dx * tk, a.1 + dy * tk), VertexKind::FragmentSplit));
                    }
                }
                poly_vertices.push(((a.0 + dx * t1, a.1 + dy * t1), VertexKind::CornerSplit));
                // Final segment: [t1, 1] (CornerAdjacent)
                poly_seg_tags.push(SegmentTag::CornerAdjacent);
            } else {
                // Split evenly into 2 corner-adjacent segments
                let n_sub = (len / max_len).ceil().max(2.0) as usize;
                for k in 0..n_sub {
                    poly_seg_tags.push(if k == 0 || k + 1 == n_sub {
                        SegmentTag::CornerAdjacent
                    } else {
                        SegmentTag::MainEdge
                    });
                    if k + 1 < n_sub {
                        let tk = (k + 1) as f64 / n_sub as f64;
                        poly_vertices
                            .push(((a.0 + dx * tk, a.1 + dy * tk), VertexKind::FragmentSplit));
                    }
                }
            }
        }

        let m = poly_vertices.len();
        if m < 3 {
            continue;
        }
        debug_assert_eq!(m, poly_seg_tags.len());

        for k in 0..m {
            let start = poly_vertices[k].0;
            let end = poly_vertices[(k + 1) % m].0;
            let dx = end.0 - start.0;
            let dy = end.1 - start.1;
            let len = dx.hypot(dy).max(1e-9);
            // For CCW polygon, outward normal is right-hand normal (dy, -dx) / len
            let normal = (dy / len, -dx / len);
            let seg_id = segments.len();
            let tag = poly_seg_tags[k];

            segments.push(EdgeSegment {
                id: seg_id,
                polygon_id: poly_idx,
                start,
                end,
                outward_normal: normal,
                orientation: classify_orientation(dx, dy),
                tag,
                length_nm: len,
                cumulative_shift_nm: 0.0,
            });
        }

        // Create explicit SegmentationPoint records linking adjacent segments in cyclic order.
        for (k, &(pt, kind)) in poly_vertices.iter().enumerate() {
            let prev_seg = seg_start_idx + (k + m - 1) % m;
            let next_seg = seg_start_idx + k;
            seg_points.push(SegmentationPoint {
                id: seg_points.len(),
                polygon_id: poly_idx,
                x_nm: pt.0,
                y_nm: pt.1,
                kind,
                prev_segment_id: prev_seg,
                next_segment_id: next_seg,
            });
        }

        polygon_segment_ranges.push((seg_start_idx, segments.len()));
        clean_polys.push(poly);
    }

    Ok(SegmentationResult {
        polygons: clean_polys,
        segments,
        segmentation_points: seg_points,
        mep_sites: Vec::new(),
        polygon_segment_ranges,
    })
}

pub(crate) fn geometric_mep_sites(
    segments: &[EdgeSegment],
    cfg: &SegmentationConfig,
) -> Result<Vec<MepSite>> {
    if cfg.mep_placement == MepPlacement::BaselineMaxEpe {
        return Err(NanoOpcError::InvalidParameter(
            "baseline_max_epe needs an optical model; prepare a simulated target to place these sites".into(),
        ));
    }
    let spacing_nm = cfg.mep_spacing_nm.max(5.0);
    let mut sites = Vec::new();
    for segment in segments {
        let count = if cfg.mep_placement == MepPlacement::FragmentMidpoint {
            1
        } else {
            ((segment.length_nm / spacing_nm).round() as usize).max(1)
        };
        for index in 0..count {
            let fraction = (index as f64 + 0.5) / count as f64;
            sites.push(MepSite::on_segment(segment, sites.len(), fraction));
        }
    }
    Ok(sites)
}

fn intersect_lines(
    p1: (f64, f64),
    d1: (f64, f64),
    p2: (f64, f64),
    d2: (f64, f64),
) -> Option<(f64, f64)> {
    let denom = d1.0 * d2.1 - d1.1 * d2.0;
    if denom.abs() < 1e-9 {
        return None;
    }
    let rx = p2.0 - p1.0;
    let ry = p2.1 - p1.1;
    let t = (rx * d2.1 - ry * d2.0) / denom;
    Some((p1.0 + t * d1.0, p1.1 + t * d1.1))
}

/// Reconstruct clean unioned polygons after shifting each edge segment along its outward normal.
/// Adjacent collinear fragments with different shifts get crisp orthogonal jog steps;
/// perpendicular corners reconnect via exact supporting-line intersection.
pub fn reconstruct_shifted_polygons(
    seg: &SegmentationResult,
    shifts_nm: &[f64],
    grid_snap_nm: f64,
) -> Result<Vec<PolygonNm>> {
    if shifts_nm.len() != seg.segments.len() {
        return Err(NanoOpcError::InvalidParameter(format!(
            "shifts length {} does not match segment count {}",
            shifts_nm.len(),
            seg.segments.len()
        )));
    }
    let snap = |v: f64| -> f64 {
        if grid_snap_nm > 1e-6 {
            (v / grid_snap_nm).round() * grid_snap_nm
        } else {
            v
        }
    };

    let mut raw_polys = Vec::with_capacity(seg.polygon_segment_ranges.len());

    for &(start_idx, end_idx) in &seg.polygon_segment_ranges {
        let m = end_idx - start_idx;
        if m < 3 {
            continue;
        }
        let shifted_edges: Vec<((f64, f64), (f64, f64))> = (start_idx..end_idx)
            .map(|idx| {
                let s = &seg.segments[idx];
                let d = snap(shifts_nm[idx]);
                let ox = s.outward_normal.0 * d;
                let oy = s.outward_normal.1 * d;
                (
                    (snap(s.start.0 + ox), snap(s.start.1 + oy)),
                    (snap(s.end.0 + ox), snap(s.end.1 + oy)),
                )
            })
            .collect();

        let mut pts: Vec<(f64, f64)> = Vec::with_capacity(m * 2);
        for k in 0..m {
            let prev_k = (k + m - 1) % m;
            let (p_start, p_end) = shifted_edges[prev_k];
            let (c_start, c_end) = shifted_edges[k];
            let d1 = (p_end.0 - p_start.0, p_end.1 - p_start.1);
            let d2 = (c_end.0 - c_start.0, c_end.1 - c_start.1);
            let cross = (d1.0 * d2.1 - d1.1 * d2.0).abs();
            let scale = d1.0.hypot(d1.1) * d2.0.hypot(d2.1);

            if scale > 1e-9 && cross / scale > 1e-3 {
                // Non-collinear corner: exact supporting-line intersection
                if let Some(inter) = intersect_lines(p_start, d1, c_start, d2) {
                    let orig = seg.segments[start_idx + k].start;
                    // Guard against extreme acute miter spikes
                    if (inter.0 - orig.0).hypot(inter.1 - orig.1) <= 200.0 {
                        pts.push((snap(inter.0), snap(inter.1)));
                    } else {
                        pts.push(p_end);
                        pts.push(c_start);
                    }
                } else {
                    pts.push(p_end);
                    pts.push(c_start);
                }
            } else {
                // Parallel / collinear fragments: add orthogonal jog step if shifted differently
                if (p_end.0 - c_start.0).hypot(p_end.1 - c_start.1) > 1e-6 {
                    pts.push(p_end);
                    pts.push(c_start);
                } else {
                    pts.push(c_start);
                }
            }
        }

        let poly = PolygonNm::new(pts).ensure_ccw();
        if poly.points.len() >= 3 && poly.signed_area().abs() > 1.0 {
            raw_polys.push(poly);
        }
    }

    let grid = if grid_snap_nm > 1e-3 {
        (grid_snap_nm * 0.5).min(0.5)
    } else {
        0.5
    };
    union_polygons_nm(&raw_polys, grid)
}

/// Mask Rule Check (MRC) report for minimum width and minimum spacing verification.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MrcReport {
    pub passed: bool,
    pub min_width_ok: bool,
    pub min_space_ok: bool,
    pub polygon_count: usize,
    pub min_width_nm: f64,
    pub min_space_nm: f64,
}

/// Perform exact geometric MRC verification via morphological erosion (width) & dilation (space).
pub fn check_mrc(
    polygons: &[PolygonNm],
    min_width_nm: f64,
    min_space_nm: f64,
    expected_min_polygons: usize,
) -> MrcReport {
    let unioned = union_polygons_nm(polygons, 0.5).unwrap_or_default();
    if unioned.is_empty() {
        return MrcReport {
            passed: false,
            min_width_ok: false,
            min_space_ok: false,
            polygon_count: 0,
            min_width_nm,
            min_space_nm,
        };
    }

    // Min-width check: eroding by (min_width/2 - eps) should not annihilate any feature completely.
    let min_width_ok = if min_width_nm > 1.0 {
        let half_w = (min_width_nm * 0.5 - 0.5).max(0.5);
        match offset_polygons_nm(&unioned, -half_w, 0.5) {
            Ok(eroded) => {
                !eroded.is_empty() && eroded.len() >= expected_min_polygons.min(unioned.len())
            }
            Err(_) => false,
        }
    } else {
        true
    };

    // Min-spacing check: dilating by (min_space/2 - eps) should not merge distinct shapes together.
    let min_space_ok = if min_space_nm > 1.0 && unioned.len() > 1 {
        let half_s = (min_space_nm * 0.5 - 0.5).max(0.5);
        match offset_polygons_nm(&unioned, half_s, 0.5) {
            Ok(dilated) => dilated.len() >= unioned.len(),
            Err(_) => false,
        }
    } else {
        true
    };

    MrcReport {
        passed: min_width_ok && min_space_ok,
        min_width_ok,
        min_space_ok,
        polygon_count: unioned.len(),
        min_width_nm,
        min_space_nm,
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuleOpcParams {
    pub edge_bias_nm: f64,
    pub line_end_extension_nm: f64,
    pub line_end_hammerhead_nm: f64,
    pub corner_serif_size_nm: f64,
    pub line_end_max_width_nm: f64,
    pub grid_snap_nm: f64,
}

impl Default for RuleOpcParams {
    fn default() -> Self {
        Self {
            edge_bias_nm: 2.0,
            line_end_extension_nm: 16.0,
            line_end_hammerhead_nm: 8.0,
            corner_serif_size_nm: 14.0,
            line_end_max_width_nm: 110.0,
            grid_snap_nm: 1.0,
        }
    }
}

/// Apply classic Rule-Based OPC (edge bias, line-end hammerhead, outer/inner corner serifs)
/// per Cobb & Zakhor (SPIE 1995).
pub fn apply_rule_opc_geometry(
    polygons: &[PolygonNm],
    params: &RuleOpcParams,
) -> Result<Vec<PolygonNm>> {
    let base = if params.edge_bias_nm.abs() > 1e-6 {
        offset_polygons_nm(polygons, params.edge_bias_nm, 0.5)?
    } else {
        union_polygons_nm(polygons, 0.5)?
    };

    let mut additions: Vec<PolygonNm> = base.clone();
    let mut subtractions: Vec<PolygonNm> = Vec::new();

    for raw in &base {
        let poly = raw.clone().ensure_ccw();
        let n = poly.points.len();
        if n < 4 {
            continue;
        }
        let mut is_convex = vec![false; n];
        for i in 0..n {
            let p0 = poly.points[(i + n - 1) % n];
            let p1 = poly.points[i];
            let p2 = poly.points[(i + 1) % n];
            let cross = (p1.0 - p0.0) * (p2.1 - p1.1) - (p1.1 - p0.1) * (p2.0 - p1.0);
            is_convex[i] = cross > 1e-6;
        }

        // 1. Line-end extensions + optional hammerhead ears
        if params.line_end_extension_nm > 0.5 {
            for i in 0..n {
                let next = (i + 1) % n;
                let a = poly.points[i];
                let b = poly.points[next];
                let dx = b.0 - a.0;
                let dy = b.1 - a.1;
                let len = dx.hypot(dy);
                if is_convex[i]
                    && is_convex[next]
                    && len > 1e-3
                    && len <= params.line_end_max_width_nm
                {
                    let tx = dx / len;
                    let ty = dy / len;
                    let nx = dy / len;
                    let ny = -dx / len;
                    let ext = params.line_end_extension_nm;
                    let ear = params.line_end_hammerhead_nm.max(0.0);
                    let p0 = (a.0 - tx * ear, a.1 - ty * ear);
                    let p1 = (b.0 + tx * ear, b.1 + ty * ear);
                    let p2 = (p1.0 + nx * ext, p1.1 + ny * ext);
                    let p3 = (p0.0 + nx * ext, p0.1 + ny * ext);
                    additions.push(PolygonNm::new(vec![p0, p1, p2, p3]).ensure_ccw());
                }
            }
        }

        // 2. Outer (convex) and inner (concave) corner serifs
        let s = params.corner_serif_size_nm;
        if s > 1.0 {
            let half = 0.5 * s;
            for i in 0..n {
                let (cx, cy) = poly.points[i];
                let serif = PolygonNm::rect(cx - half, cy - half, cx + half, cy + half);
                if is_convex[i] {
                    additions.push(serif);
                } else {
                    subtractions.push(serif);
                }
            }
        }
    }

    let with_add = union_polygons_nm(&additions, params.grid_snap_nm.max(0.5))?;
    let final_polys = if subtractions.is_empty() {
        with_add
    } else {
        difference_polygons_nm(&with_add, &subtractions, params.grid_snap_nm.max(0.5))?
    };
    Ok(final_polys)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diff_opc_splits_from_the_midpoint_and_preserves_corner_fragments() {
        let config = SegmentationConfig {
            fragmentation: FragmentationStrategy::DiffOpc,
            mep_placement: MepPlacement::FragmentMidpoint,
            max_segment_len_nm: 80.0,
            ..SegmentationConfig::default()
        };
        let result = segment_polygons(&[PolygonNm::rect(0.0, 0.0, 300.0, 70.0)], &config).unwrap();
        let bottom: Vec<_> = result
            .segments
            .iter()
            .filter(|edge| edge.start.1 == 0.0 && edge.end.1 == 0.0)
            .collect();
        assert_eq!(bottom.len(), 4);
        for (segment, start) in bottom.iter().zip([0.0, 70.0, 150.0, 230.0]) {
            assert!((segment.start.0 - start).abs() < 1e-8);
        }
        assert_eq!(bottom[0].tag, SegmentTag::CornerAdjacent);
        assert_eq!(bottom[1].tag, SegmentTag::MainEdge);
        assert_eq!(bottom[3].tag, SegmentTag::CornerAdjacent);
        let short_edges: Vec<_> = result
            .segments
            .iter()
            .filter(|edge| edge.orientation == SegmentOrientation::Vertical)
            .collect();
        assert_eq!(short_edges.len(), 4);
        assert!(short_edges.iter().all(|edge| edge.length_nm == 35.0));
        assert_eq!(result.mep_sites.len(), result.segments.len());
        for (site, edge) in result.mep_sites.iter().zip(&result.segments) {
            assert_eq!(site.segment_id, edge.id);
            assert!((site.x_nm - 0.5 * (edge.start.0 + edge.end.0)).abs() < 1e-8);
            assert!((site.y_nm - 0.5 * (edge.start.1 + edge.end.1)).abs() < 1e-8);
        }
    }

    #[test]
    fn diff_opc_redistributes_short_corner_remainders() {
        let fractions: Vec<_> = centered_split_fractions(160.2, 80.0, 15.0).collect();
        assert_eq!(fractions, [0.25, 0.5, 0.75]);
    }

    #[test]
    fn polygon_operations_share_quantization_and_keep_holes_empty() {
        let subject = [PolygonNm::rect(0.1, 0.1, 10.1, 10.1)];
        let hole = [PolygonNm::rect(3.1, 3.1, 7.1, 7.1)];
        let grid_nm = 0.25;

        let union = union_polygons_nm(&subject, grid_nm).unwrap();
        assert_eq!(union.len(), 1);
        assert_eq!(union[0].signed_area(), 100.0);
        assert!(union[0].points.contains(&(0.0, 0.0)));

        let difference = difference_polygons_nm(&subject, &hole, grid_nm).unwrap();
        assert!(difference.iter().all(|polygon| polygon.signed_area() > 0.0));
        assert_eq!(
            difference.iter().map(PolygonNm::signed_area).sum::<f64>(),
            84.0
        );

        let offset = offset_polygons_nm(&subject, 0.5, grid_nm).unwrap();
        assert_eq!(offset.len(), 1);
        assert_eq!(offset[0].signed_area(), 121.0);
        assert!(offset[0].points.contains(&(-0.5, -0.5)));
    }
}
