use std::collections::BTreeMap;

use egui::{Align2, Color32, FontId, Pos2, Rect, Sense, Shape, Stroke, TextureHandle, Ui, Vec2};
use nanoopc_core::geometry::{PolygonNm, SegmentationResult, VertexKind};
use nanoopc_core::layout_io::BoundsNm;
use nanoopc_core::metrology::ModelEvaluationPoint;
use nanoopc_core::raster::GridSpec;

use crate::ruler::Ruler;

/// Toggleable visual inspection layers in the CAD viewport.
#[derive(Debug, Clone)]
pub struct LayerVisibility {
    pub original: bool,
    pub context: bool,
    pub optimized: bool,
    pub seg_points: bool,
    pub seg_normals: bool,
    pub meps: bool,
    pub epe_vectors: bool,
    pub aerial: bool,
    pub nominal_contour: bool,
    pub pvband: bool,
    pub cont_mask: bool,
}

impl Default for LayerVisibility {
    fn default() -> Self {
        Self {
            original: true,
            context: true,
            optimized: true,
            seg_points: true,
            seg_normals: true,
            meps: true,
            epe_vectors: true,
            aerial: true,
            nominal_contour: true,
            pvband: true,
            cont_mask: false,
        }
    }
}

/// Interactive camera state in physical nanometre coordinates (Y-up).
#[derive(Debug, Clone)]
pub struct ViewportCamera {
    pub center_x_nm: f64,
    pub center_y_nm: f64,
    pub nm_per_px: f64,
    pub last_rect: Rect,
}

impl Default for ViewportCamera {
    fn default() -> Self {
        Self {
            center_x_nm: 200.0,
            center_y_nm: 200.0,
            nm_per_px: 1.5,
            last_rect: Rect::from_min_size(Pos2::ZERO, Vec2::new(800.0, 600.0)),
        }
    }
}

impl ViewportCamera {
    #[inline]
    pub fn world_to_screen(&self, rect: Rect, x_nm: f64, y_nm: f64) -> Pos2 {
        let c = rect.center();
        let sx = c.x + ((x_nm - self.center_x_nm) / self.nm_per_px) as f32;
        let sy = c.y - ((y_nm - self.center_y_nm) / self.nm_per_px) as f32;
        Pos2::new(sx, sy)
    }

    #[inline]
    pub fn screen_to_world(&self, rect: Rect, pos: Pos2) -> (f64, f64) {
        let c = rect.center();
        let x_nm = self.center_x_nm + (pos.x - c.x) as f64 * self.nm_per_px;
        let y_nm = self.center_y_nm - (pos.y - c.y) as f64 * self.nm_per_px;
        (x_nm, y_nm)
    }

    pub fn fit_bounds(&mut self, bounds: &BoundsNm, rect: Rect) {
        let w = bounds.width().max(60.0);
        let h = bounds.height().max(60.0);
        self.center_x_nm = 0.5 * (bounds.min_x + bounds.max_x);
        self.center_y_nm = 0.5 * (bounds.min_y + bounds.max_y);
        let pad = 1.45;
        let sx = (w * pad) / rect.width().max(120.0) as f64;
        let sy = (h * pad) / rect.height().max(120.0) as f64;
        self.nm_per_px = sx.max(sy).clamp(0.05, 500.0);
    }

    pub fn focus_point(&mut self, x_nm: f64, y_nm: f64, span_nm: f64) {
        self.center_x_nm = x_nm;
        self.center_y_nm = y_nm;
        let min_dim = self
            .last_rect
            .width()
            .min(self.last_rect.height())
            .max(200.0) as f64;
        self.nm_per_px = (span_nm / min_dim).clamp(0.05, 50.0);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SelectedMarker {
    None,
    Mep(usize),
    SegPoint(usize),
}

pub struct ViewportScene<'a> {
    pub grid: Option<GridSpec>,
    pub original_polygons: &'a [PolygonNm],
    pub context_layers: &'a BTreeMap<String, Vec<PolygonNm>>,
    pub optimized_polygons: &'a [PolygonNm],
    pub nominal_contour: &'a [PolygonNm],
    pub outer_contour: &'a [PolygonNm],
    pub inner_contour: &'a [PolygonNm],
    pub segmentation: Option<&'a SegmentationResult>,
    pub meps: &'a [ModelEvaluationPoint],
    pub aerial_tex: Option<&'a TextureHandle>,
    pub cont_mask_tex: Option<&'a TextureHandle>,
    pub show_before: bool,
    pub wipe_fraction: f32,
}

impl ViewportScene<'_> {
    fn visible_polygons(&self, vis: &LayerVisibility) -> impl Iterator<Item = &PolygonNm> {
        let include_context = vis.context;
        [
            (vis.original, self.original_polygons),
            (vis.optimized, self.optimized_polygons),
            (vis.nominal_contour, self.nominal_contour),
            (vis.pvband, self.outer_contour),
            (vis.pvband, self.inner_contour),
        ]
        .into_iter()
        .filter_map(|(visible, polygons)| visible.then_some(polygons))
        .flatten()
        .chain(
            self.context_layers
                .values()
                .filter(move |_| include_context)
                .flatten(),
        )
    }
}

pub struct ViewportOutput {
    pub cursor_nm: Option<(f64, f64)>,
    pub clicked_marker: Option<SelectedMarker>,
    pub fit_requested: bool,
}

fn draw_polygon_outlines(
    painter: &egui::Painter,
    cam: &ViewportCamera,
    rect: Rect,
    polygons: &[PolygonNm],
    stroke: Stroke,
) {
    for poly in polygons {
        if poly.points.len() < 2 {
            continue;
        }
        let pts: Vec<Pos2> = poly
            .points
            .iter()
            .map(|&(x, y)| cam.world_to_screen(rect, x, y))
            .collect();
        painter.add(Shape::closed_line(pts, stroke));
    }
}

fn draw_diamond(painter: &egui::Painter, center: Pos2, r: f32, fill: Color32, stroke: Stroke) {
    let pts = vec![
        Pos2::new(center.x, center.y - r),
        Pos2::new(center.x + r, center.y),
        Pos2::new(center.x, center.y + r),
        Pos2::new(center.x - r, center.y),
    ];
    painter.add(Shape::convex_polygon(pts, fill, stroke));
}

fn nice_step(target: f64) -> f64 {
    let exp = target.max(1e-3).log10().floor();
    let base = 10f64.powf(exp);
    let frac = target / base;
    if frac < 1.5 {
        base
    } else if frac < 3.5 {
        2.0 * base
    } else if frac < 7.5 {
        5.0 * base
    } else {
        10.0 * base
    }
}

/// Render the full interactive physical-nm CAD viewport with mouse zoom/pan,
/// layer overlays, segmentation points, MEPs, EPE vectors, and hover/click inspection.
pub fn render_viewport(
    ui: &mut Ui,
    cam: &mut ViewportCamera,
    vis: &LayerVisibility,
    selected: SelectedMarker,
    scene: &ViewportScene<'_>,
    ruler: &mut Ruler,
) -> ViewportOutput {
    let avail = ui.available_size();
    let (rect, response) = ui.allocate_exact_size(avail, Sense::click_and_drag());
    cam.last_rect = rect;

    let mut fit_requested = false;

    // Pan with primary or middle mouse drag
    if response.dragged() {
        let delta = response.drag_delta();
        cam.center_x_nm -= delta.x as f64 * cam.nm_per_px;
        cam.center_y_nm += delta.y as f64 * cam.nm_per_px;
    }

    // Cursor-centered scroll-wheel zoom
    let cursor_pos = response.hover_pos();
    if response.hovered() {
        let scroll_y = ui.input(|i| i.smooth_scroll_delta.y);
        if scroll_y.abs() > 0.1 {
            let zoom_factor = (-scroll_y as f64 * 0.0025).exp();
            if let Some(pos) = cursor_pos {
                let (wx_before, wy_before) = cam.screen_to_world(rect, pos);
                cam.nm_per_px = (cam.nm_per_px * zoom_factor).clamp(0.05, 500.0);
                let (wx_after, wy_after) = cam.screen_to_world(rect, pos);
                cam.center_x_nm += wx_before - wx_after;
                cam.center_y_nm += wy_before - wy_after;
            } else {
                cam.nm_per_px = (cam.nm_per_px * zoom_factor).clamp(0.05, 500.0);
            }
        }
    }

    if !ruler.enabled && response.double_clicked() {
        fit_requested = true;
    }
    let axis = ui.input(|input| input.modifiers.shift);
    let cursor_nm = cursor_pos.map(|pos| cam.screen_to_world(rect, pos));
    let ruler_target = if ruler.enabled && !response.dragged() {
        if response.hovered() {
            ui.ctx().set_cursor_icon(egui::CursorIcon::Crosshair);
        }
        let clicked = response
            .interact_pointer_pos()
            .filter(|_| response.clicked());
        let target = clicked.or(cursor_pos).map(|pos| {
            ruler.target(
                cam.screen_to_world(rect, pos),
                axis,
                cam.nm_per_px,
                scene.visible_polygons(vis),
            )
        });
        if clicked.is_some()
            && let Some(target) = target
        {
            ruler.place(target);
        }
        target
    } else {
        None
    };

    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 0.0, Color32::from_rgb(13, 17, 23));

    // 1. Subtle physical nm coordinate grid
    let step_nm = nice_step(85.0 * cam.nm_per_px);
    let (w_min_x, w_max_y) = cam.screen_to_world(rect, rect.min);
    let (w_max_x, w_min_y) = cam.screen_to_world(rect, rect.max);
    let grid_stroke = Stroke::new(0.7_f32, Color32::from_rgb(28, 35, 46));
    let mut gx = (w_min_x / step_nm).floor() * step_nm;
    while gx <= w_max_x {
        let sx = cam.world_to_screen(rect, gx, 0.0).x;
        painter.line_segment(
            [Pos2::new(sx, rect.top()), Pos2::new(sx, rect.bottom())],
            grid_stroke,
        );
        gx += step_nm;
    }
    let mut gy = (w_min_y / step_nm).floor() * step_nm;
    while gy <= w_max_y {
        let sy = cam.world_to_screen(rect, 0.0, gy).y;
        painter.line_segment(
            [Pos2::new(rect.left(), sy), Pos2::new(rect.right(), sy)],
            grid_stroke,
        );
        gy += step_nm;
    }

    // 2. Aerial Image & Continuous ILT Field GPU textures
    if let Some(grid) = scene.grid {
        let b = grid.bounds_nm();
        let top_left = cam.world_to_screen(rect, b.min_x, b.max_y);
        let bot_right = cam.world_to_screen(rect, b.max_x, b.min_y);
        let tex_rect = Rect::from_min_max(top_left, bot_right);
        let uv = Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0));

        if vis.aerial
            && let Some(tex) = scene.aerial_tex
        {
            painter.image(tex.id(), tex_rect, uv, Color32::WHITE);
            if !scene.show_before && scene.wipe_fraction < 0.995 {
                let wx = b.min_x + b.width() * scene.wipe_fraction as f64;
                let sx = cam.world_to_screen(rect, wx, 0.0).x;
                painter.line_segment(
                    [
                        Pos2::new(sx, tex_rect.top()),
                        Pos2::new(sx, tex_rect.bottom()),
                    ],
                    Stroke::new(1.4_f32, Color32::from_rgb(226, 232, 240)),
                );
                painter.text(
                    Pos2::new(sx - 6.0, tex_rect.top() + 14.0),
                    Align2::RIGHT_CENTER,
                    "After",
                    FontId::proportional(11.0),
                    Color32::from_rgb(52, 211, 153),
                );
                painter.text(
                    Pos2::new(sx + 6.0, tex_rect.top() + 14.0),
                    Align2::LEFT_CENTER,
                    "Before",
                    FontId::proportional(11.0),
                    Color32::from_rgb(248, 113, 113),
                );
            }
        }
        if vis.cont_mask
            && let Some(tex) = scene.cont_mask_tex
        {
            painter.image(tex.id(), tex_rect, uv, Color32::WHITE);
        }
    }

    // 3. Context Layers
    if vis.context {
        let ctx_stroke = Stroke::new(1.0_f32, Color32::from_rgb(84, 98, 117));
        for polys in scene.context_layers.values() {
            draw_polygon_outlines(&painter, cam, rect, polys, ctx_stroke);
        }
    }

    // 4. Original OASIS Target Polygons
    if vis.original {
        draw_polygon_outlines(
            &painter,
            cam,
            rect,
            scene.original_polygons,
            Stroke::new(1.8_f32, Color32::from_rgb(56, 189, 248)),
        );
    }

    // 5. Optimized OPC / ILT Mask Polygons
    if vis.optimized {
        draw_polygon_outlines(
            &painter,
            cam,
            rect,
            scene.optimized_polygons,
            Stroke::new(2.0_f32, Color32::from_rgb(245, 158, 11)),
        );
    }

    // 6. Process-Window PVBand Contours (Outer & Inner)
    if vis.pvband {
        draw_polygon_outlines(
            &painter,
            cam,
            rect,
            scene.outer_contour,
            Stroke::new(1.2_f32, Color32::from_rgb(167, 139, 250)),
        );
        draw_polygon_outlines(
            &painter,
            cam,
            rect,
            scene.inner_contour,
            Stroke::new(1.2_f32, Color32::from_rgb(244, 114, 182)),
        );
    }

    // 7. Nominal Printed Contour
    if vis.nominal_contour {
        draw_polygon_outlines(
            &painter,
            cam,
            rect,
            scene.nominal_contour,
            Stroke::new(2.0_f32, Color32::from_rgb(52, 211, 153)),
        );
    }

    // 8. Segmentation Points & Outward Normals
    let mut hovered_tooltip: Option<(Pos2, String)> = None;
    let mut clicked_marker: Option<SelectedMarker> = None;
    let clicked_pos = if !ruler.enabled && response.clicked() {
        response.interact_pointer_pos()
    } else {
        None
    };
    let inspect_pos = cursor_pos.filter(|_| !ruler.enabled);

    if let Some(seg) = scene.segmentation {
        if vis.seg_normals {
            let norm_stroke = Stroke::new(1.0_f32, Color32::from_rgb(148, 163, 184));
            for s in &seg.segments {
                let (mx, my) = s.midpoint();
                let p0 = cam.world_to_screen(rect, mx, my);
                let p1 = cam.world_to_screen(
                    rect,
                    mx + s.outward_normal.0 * 9.0,
                    my + s.outward_normal.1 * 9.0,
                );
                painter.line_segment([p0, p1], norm_stroke);
            }
        }
        if vis.seg_points {
            for sp in &seg.segmentation_points {
                let p = cam.world_to_screen(rect, sp.x_nm, sp.y_nm);
                if !rect.expand(12.0).contains(p) {
                    continue;
                }
                let fill = match sp.kind {
                    VertexKind::OriginalCorner => Color32::from_rgb(34, 211, 238),
                    VertexKind::CornerSplit => Color32::from_rgb(251, 146, 60),
                    VertexKind::FragmentSplit => Color32::from_rgb(250, 204, 21),
                };
                draw_diamond(
                    &painter,
                    p,
                    4.5,
                    fill,
                    Stroke::new(1.0_f32, Color32::from_rgb(15, 23, 42)),
                );

                if selected == SelectedMarker::SegPoint(sp.id) {
                    painter.circle_stroke(p, 10.0, Stroke::new(2.2_f32, Color32::WHITE));
                }
                if let Some(cp) = clicked_pos
                    && p.distance(cp) <= 8.5
                {
                    clicked_marker = Some(SelectedMarker::SegPoint(sp.id));
                }
                if let Some(hp) = inspect_pos
                    && p.distance(hp) <= 8.5
                {
                    hovered_tooltip = Some((
                        p,
                        format!(
                            "SegPt #{} ({:?})\n({:.1}, {:.1}) nm\nSegs {} / {}",
                            sp.id,
                            sp.kind,
                            sp.x_nm,
                            sp.y_nm,
                            sp.prev_segment_id,
                            sp.next_segment_id
                        ),
                    ));
                }
            }
        }
    }

    // 9. Model Evaluation Points (MEPs) & Signed EPE Vectors
    if vis.epe_vectors {
        let vec_stroke = Stroke::new(1.8_f32, Color32::from_rgb(251, 113, 133));
        for m in scene.meps {
            if let Some((px, py)) = m.printed_point_nm {
                let p0 = cam.world_to_screen(rect, m.x_nm, m.y_nm);
                let p1 = cam.world_to_screen(rect, px, py);
                painter.line_segment([p0, p1], vec_stroke);
            }
        }
    }

    if vis.meps {
        for m in scene.meps {
            let p = cam.world_to_screen(rect, m.x_nm, m.y_nm);
            if !rect.expand(12.0).contains(p) {
                continue;
            }
            if m.is_violation {
                painter.circle_filled(p, 4.6, Color32::from_rgb(239, 68, 68));
                painter.circle_stroke(p, 4.6, Stroke::new(1.1_f32, Color32::from_rgb(15, 23, 42)));
            } else {
                let g = Stroke::new(1.8_f32, Color32::from_rgb(34, 197, 94));
                painter.line_segment([Pos2::new(p.x - 4.0, p.y), Pos2::new(p.x + 4.0, p.y)], g);
                painter.line_segment([Pos2::new(p.x, p.y - 4.0), Pos2::new(p.x, p.y + 4.0)], g);
            }

            if selected == SelectedMarker::Mep(m.id) {
                painter.circle_stroke(p, 10.5, Stroke::new(2.2_f32, Color32::WHITE));
            }
            if let Some(cp) = clicked_pos
                && p.distance(cp) <= 9.0
            {
                clicked_marker = Some(SelectedMarker::Mep(m.id));
            }
            if let Some(hp) = inspect_pos
                && p.distance(hp) <= 9.0
            {
                hovered_tooltip = Some((
                    p,
                    format!(
                        "MEP #{} (Seg {}, {:?})\nPos: ({:.1}, {:.1}) nm\nI = {:.3} (I_th = {:.3}) | NILS = {:.2}\nSigned EPE = {:+.2} nm [{}]",
                        m.id,
                        m.segment_id,
                        m.tag,
                        m.x_nm,
                        m.y_nm,
                        m.aerial_intensity,
                        m.threshold,
                        m.nils,
                        m.signed_epe_nm,
                        if m.is_violation { "VIOLATION" } else { "PASS" }
                    ),
                ));
            }
        }
    }

    // 10. Physical nm Scale Bar HUD (bottom-left)
    let bar_nm = nice_step(110.0 * cam.nm_per_px);
    let bar_px = (bar_nm / cam.nm_per_px) as f32;
    let bar_y = rect.bottom() - 18.0;
    let bar_x0 = rect.left() + 16.0;
    let bar_x1 = bar_x0 + bar_px;
    let bar_stroke = Stroke::new(2.2_f32, Color32::from_rgb(226, 232, 240));
    painter.line_segment(
        [Pos2::new(bar_x0, bar_y), Pos2::new(bar_x1, bar_y)],
        bar_stroke,
    );
    painter.line_segment(
        [
            Pos2::new(bar_x0, bar_y - 4.0),
            Pos2::new(bar_x0, bar_y + 4.0),
        ],
        bar_stroke,
    );
    painter.line_segment(
        [
            Pos2::new(bar_x1, bar_y - 4.0),
            Pos2::new(bar_x1, bar_y + 4.0),
        ],
        bar_stroke,
    );
    painter.text(
        Pos2::new(0.5 * (bar_x0 + bar_x1), bar_y - 8.0),
        Align2::CENTER_BOTTOM,
        format!("{bar_nm:.0} nm"),
        FontId::proportional(11.0),
        Color32::from_rgb(226, 232, 240),
    );

    // 11. Hover Tooltip Card
    if let Some((anchor, text)) = hovered_tooltip {
        let tip_pos = Pos2::new(
            (anchor.x + 14.0).min(rect.right() - 210.0),
            (anchor.y - 60.0).max(rect.top() + 8.0),
        );
        let galley = painter.layout_no_wrap(
            text,
            FontId::proportional(11.5),
            Color32::from_rgb(230, 237, 243),
        );
        let tip_rect = Rect::from_min_size(tip_pos, galley.size() + Vec2::new(14.0, 10.0));
        painter.rect_filled(
            tip_rect,
            5.0,
            Color32::from_rgba_unmultiplied(22, 27, 34, 240),
        );
        painter.rect_stroke(
            tip_rect,
            5.0,
            Stroke::new(1.0_f32, Color32::from_rgb(88, 166, 255)),
            egui::StrokeKind::Inside,
        );
        painter.galley(tip_pos + Vec2::new(7.0, 5.0), galley, Color32::WHITE);
    }

    ruler.draw(
        &painter,
        rect,
        |(x, y)| cam.world_to_screen(rect, x, y),
        ruler_target,
    );
    ViewportOutput {
        cursor_nm,
        clicked_marker,
        fit_requested,
    }
}
