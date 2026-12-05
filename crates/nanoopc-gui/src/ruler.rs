use egui::{Color32, FontId, Painter, Pos2, Rect, Stroke, Vec2};
use nanoopc_core::geometry::PolygonNm;

type PointNm = (f64, f64);
const SNAP_RADIUS_PT: f64 = 8.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RulerTarget {
    point: PointNm,
    snapped: bool,
}

pub struct Ruler {
    pub enabled: bool,
    pub snap_to_segment: bool,
    start: Option<PointNm>,
    end: Option<PointNm>,
}

impl Default for Ruler {
    fn default() -> Self {
        Self {
            enabled: false,
            snap_to_segment: true,
            start: None,
            end: None,
        }
    }
}

impl Ruler {
    pub fn has_measurement(&self) -> bool {
        self.start.is_some()
    }

    pub fn clear(&mut self) {
        self.start = None;
        self.end = None;
    }

    pub fn target<'a>(
        &self,
        cursor: PointNm,
        shift: bool,
        nm_per_pt: f64,
        visible: impl Iterator<Item = &'a PolygonNm>,
    ) -> RulerTarget {
        let axis = self
            .start
            .filter(|_| shift && self.end.is_none())
            .map(|start| Axis::toward(start, cursor));
        let point = axis.map_or(cursor, |axis| axis.constrain(cursor));
        let radius = SNAP_RADIUS_PT * nm_per_pt;
        let mut best = RulerTarget {
            point,
            snapped: false,
        };
        if self.snap_to_segment {
            let mut distance = radius * radius;
            for polygon in visible {
                let points = &polygon.points;
                for (&a, &b) in points.iter().zip(points.iter().cycle().skip(1)) {
                    if let Some(candidate) = closest_point(point, a, b, axis) {
                        let candidate_distance =
                            (point.0 - candidate.0).powi(2) + (point.1 - candidate.1).powi(2);
                        if candidate_distance < distance
                            || (!best.snapped && candidate_distance == distance)
                        {
                            best = RulerTarget {
                                point: candidate,
                                snapped: true,
                            };
                            distance = candidate_distance;
                        }
                    }
                }
            }
        }
        best
    }

    pub fn place(&mut self, target: RulerTarget) {
        if self.start.is_some() && self.end.is_none() {
            self.end = Some(target.point);
        } else {
            self.start = Some(target.point);
            self.end = None;
        }
    }

    pub fn draw(
        &self,
        painter: &Painter,
        rect: Rect,
        project: impl Fn(PointNm) -> Pos2,
        target: Option<RulerTarget>,
    ) {
        let accent = Color32::from_rgb(251, 222, 122);
        if let Some(target) = target.filter(|target| target.snapped) {
            let center = project(target.point);
            let marker = Rect::from_center_size(center, Vec2::splat(11.0));
            painter.rect_stroke(
                marker,
                1.0,
                Stroke::new(1.5_f32, accent),
                egui::StrokeKind::Middle,
            );
        }
        let Some(start) = self.start else { return };
        let start_pos = project(start);
        painter.circle_filled(start_pos, 4.0, accent);
        let end = self.end.or_else(|| target.map(|target| target.point));
        let Some(end) = end else { return };
        let end_pos = project(end);
        painter.line_segment(
            [start_pos, end_pos],
            Stroke::new(3.5_f32, Color32::from_gray(20)),
        );
        painter.line_segment([start_pos, end_pos], Stroke::new(1.5_f32, accent));
        painter.circle_filled(end_pos, 4.0, accent);

        let (dx, dy) = (end.0 - start.0, end.1 - start.1);
        let label = painter.layout_no_wrap(
            format!("{:.2} nm   ΔX {dx:+.2}   ΔY {dy:+.2} nm", dx.hypot(dy)),
            FontId::monospace(12.0),
            accent,
        );
        let size = label.size() + Vec2::new(12.0, 8.0);
        let anchor = start_pos.lerp(end_pos, 0.5);
        let min = rect.min + Vec2::splat(4.0);
        let max = (rect.max - size - Vec2::splat(4.0)).max(min);
        let pos = (anchor - Vec2::new(size.x / 2.0, size.y + 8.0)).clamp(min, max);
        painter.rect_filled(
            Rect::from_min_size(pos, size),
            4.0,
            Color32::from_rgb(27, 29, 32),
        );
        painter.galley(pos + Vec2::new(6.0, 4.0), label, accent);
    }
}

#[derive(Clone, Copy)]
enum Axis {
    Horizontal { y: f64 },
    Vertical { x: f64 },
}

impl Axis {
    fn toward(start: PointNm, cursor: PointNm) -> Self {
        if (cursor.0 - start.0).abs() >= (cursor.1 - start.1).abs() {
            Self::Horizontal { y: start.1 }
        } else {
            Self::Vertical { x: start.0 }
        }
    }

    fn constrain(self, point: PointNm) -> PointNm {
        match self {
            Self::Horizontal { y } => (point.0, y),
            Self::Vertical { x } => (x, point.1),
        }
    }

    fn perpendicular_offset(self, point: PointNm) -> f64 {
        match self {
            Self::Horizontal { y } => point.1 - y,
            Self::Vertical { x } => point.0 - x,
        }
    }
}

fn closest_point(point: PointNm, a: PointNm, b: PointNm, axis: Option<Axis>) -> Option<PointNm> {
    let delta = (b.0 - a.0, b.1 - a.1);
    if let Some(axis) = axis {
        let (from, to) = (axis.perpendicular_offset(a), axis.perpendicular_offset(b));
        if (from > 0.0 && to > 0.0) || (from < 0.0 && to < 0.0) {
            return None;
        }
        if from != to {
            let fraction = from / (from - to);
            return Some(axis.constrain((a.0 + delta.0 * fraction, a.1 + delta.1 * fraction)));
        }
    }
    let length_squared = delta.0.powi(2) + delta.1.powi(2);
    let fraction = if length_squared == 0.0 {
        0.0
    } else {
        (((point.0 - a.0) * delta.0 + (point.1 - a.1) * delta.1) / length_squared).clamp(0.0, 1.0)
    };
    Some((a.0 + delta.0 * fraction, a.1 + delta.1 * fraction))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::iter::empty;

    #[test]
    fn ruler_places_two_world_points_and_constrains_the_second() {
        let mut ruler = Ruler::default();
        ruler.place(ruler.target((24.0, -10.0), false, 1.0, empty()));
        ruler.place(ruler.target((-10.0, -6.0), true, 1.0, empty()));
        assert_eq!(ruler.end, Some((-10.0, -10.0)));
        ruler.place(ruler.target((30.0, 50.0), false, 1.0, empty()));
        assert_eq!(ruler.end, None);
        ruler.place(ruler.target((29.0, 38.0), true, 1.0, empty()));
        assert_eq!(ruler.end, Some((30.0, 38.0)));
        ruler.clear();
        assert!(!ruler.has_measurement());
    }

    #[test]
    fn ruler_snaps_to_edge_interior_and_respects_zoom_and_axis() {
        let polygons = [
            PolygonNm::rect(0.0, 0.0, 10.0, 16.0),
            PolygonNm::new(vec![(24.0, 0.0), (40.0, 0.0), (40.0, 16.0)]),
        ];
        let mut ruler = Ruler::default();
        let near_edge = (0.5, 7.0);
        let start = ruler.target(near_edge, false, 0.1, polygons.iter());
        assert_eq!(
            start,
            RulerTarget {
                point: (0.0, 7.0),
                snapped: true
            }
        );
        assert!(
            !ruler
                .target(near_edge, false, 0.05, polygons.iter())
                .snapped
        );
        ruler.place(start);
        let end = ruler.target((30.5, 7.6), true, 0.1, polygons.iter());
        assert_eq!(
            end,
            RulerTarget {
                point: (31.0, 7.0),
                snapped: true
            }
        );
        ruler.snap_to_segment = false;
        assert_eq!(
            ruler.target((30.5, 7.6), true, 0.1, polygons.iter()),
            RulerTarget {
                point: (30.5, 7.0),
                snapped: false
            }
        );
    }
}
