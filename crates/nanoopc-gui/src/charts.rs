use egui::{Align2, Color32, FontId, Pos2, Rect, Sense, Stroke, Ui, Vec2};
use nanoopc_core::solvers::IterationRecord;

/// Draw convergence line chart (`L2 Error` & `Mean |EPE|`) vs iteration.
pub fn draw_convergence_chart(ui: &mut Ui, history: &[IterationRecord], height: f32) {
    let width = ui.available_width().max(200.0);
    let (rect, _) = ui.allocate_exact_size(Vec2::new(width, height), Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 4.0, Color32::from_rgb(13, 17, 23));
    painter.rect_stroke(
        rect,
        4.0,
        Stroke::new(1.0_f32, Color32::from_rgb(48, 54, 61)),
        egui::StrokeKind::Inside,
    );

    if history.len() < 2 {
        painter.text(
            rect.center(),
            Align2::CENTER_CENTER,
            "Run a solver to view convergence",
            FontId::proportional(11.5),
            Color32::from_rgb(139, 148, 158),
        );
        return;
    }

    let plot = Rect::from_min_max(
        Pos2::new(rect.left() + 34.0, rect.top() + 20.0),
        Pos2::new(rect.right() - 12.0, rect.bottom() - 20.0),
    );
    painter.rect_stroke(
        plot,
        0.0,
        Stroke::new(0.8_f32, Color32::from_rgb(55, 65, 81)),
        egui::StrokeKind::Inside,
    );

    let max_iter = history.last().map(|h| h.iteration).unwrap_or(1).max(1) as f32;
    let max_l2 = history
        .iter()
        .map(|h| h.l2_error_pixels)
        .fold(1.0f64, f64::max);
    let max_epe = history
        .iter()
        .map(|h| h.mean_abs_epe_nm)
        .fold(1.0f64, f64::max);

    let map_pt = |it: usize, norm_y: f64| -> Pos2 {
        let fx = (it as f32) / max_iter;
        let fy = (norm_y as f32).clamp(0.0, 1.0);
        Pos2::new(
            plot.left() + fx * plot.width(),
            plot.bottom() - fy * plot.height(),
        )
    };

    let l2_pts: Vec<Pos2> = history
        .iter()
        .map(|h| map_pt(h.iteration, h.l2_error_pixels / max_l2))
        .collect();
    let epe_pts: Vec<Pos2> = history
        .iter()
        .map(|h| map_pt(h.iteration, h.mean_abs_epe_nm / max_epe))
        .collect();

    painter.add(egui::Shape::line(
        l2_pts,
        Stroke::new(2.0_f32, Color32::from_rgb(56, 189, 248)),
    ));
    painter.add(egui::Shape::line(
        epe_pts,
        Stroke::new(2.0_f32, Color32::from_rgb(245, 158, 11)),
    ));

    // Legend & axis labels
    painter.text(
        Pos2::new(plot.left() + 4.0, rect.top() + 10.0),
        Align2::LEFT_CENTER,
        format!("— L2 (max {max_l2:.0} px)"),
        FontId::proportional(10.5),
        Color32::from_rgb(56, 189, 248),
    );
    painter.text(
        Pos2::new(plot.right() - 4.0, rect.top() + 10.0),
        Align2::RIGHT_CENTER,
        format!("— Mean |EPE| (max {max_epe:.1} nm)"),
        FontId::proportional(10.5),
        Color32::from_rgb(245, 158, 11),
    );
    painter.text(
        Pos2::new(plot.center().x, rect.bottom() - 9.0),
        Align2::CENTER_CENTER,
        format!("Iteration (0 .. {})", max_iter as usize),
        FontId::proportional(10.0),
        Color32::from_rgb(148, 163, 184),
    );
}

/// Draw SOCS kernel eigenvalue spectrum bar chart.
pub fn draw_socs_spectrum(ui: &mut Ui, eigenvalues: &[f64], energy_ratio: f64, height: f32) {
    let width = ui.available_width().max(200.0);
    let (rect, _) = ui.allocate_exact_size(Vec2::new(width, height), Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 4.0, Color32::from_rgb(13, 17, 23));
    painter.rect_stroke(
        rect,
        4.0,
        Stroke::new(1.0_f32, Color32::from_rgb(48, 54, 61)),
        egui::StrokeKind::Inside,
    );

    if eigenvalues.is_empty() {
        painter.text(
            rect.center(),
            Align2::CENTER_CENTER,
            "No SOCS spectrum yet",
            FontId::proportional(11.5),
            Color32::from_rgb(139, 148, 158),
        );
        return;
    }

    let plot = Rect::from_min_max(
        Pos2::new(rect.left() + 12.0, rect.top() + 20.0),
        Pos2::new(rect.right() - 12.0, rect.bottom() - 18.0),
    );
    let max_e = eigenvalues.iter().copied().fold(1e-9f64, f64::max);
    let n = eigenvalues.len();
    let step_w = plot.width() / n as f32;
    let bar_w = (step_w * 0.72).max(2.0);

    for (i, &ev) in eigenvalues.iter().enumerate() {
        let h = ((ev / max_e) as f32).clamp(0.0, 1.0) * plot.height();
        let x0 = plot.left() + i as f32 * step_w + 0.5 * (step_w - bar_w);
        let bar = Rect::from_min_max(
            Pos2::new(x0, plot.bottom() - h),
            Pos2::new(x0 + bar_w, plot.bottom()),
        );
        painter.rect_filled(bar, 2.0, Color32::from_rgb(52, 211, 153));
    }

    painter.text(
        Pos2::new(plot.left(), rect.top() + 10.0),
        Align2::LEFT_CENTER,
        format!(
            "SOCS Spectrum ({n} kernels, {:.1}% TCC energy)",
            energy_ratio * 100.0
        ),
        FontId::proportional(10.5),
        Color32::from_rgb(52, 211, 153),
    );
}
