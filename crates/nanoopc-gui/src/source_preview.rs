use egui::{
    Align2, Color32, ColorImage, ComboBox, FontId, Pos2, Rect, Sense, Stroke, TextureHandle,
    TextureOptions, Ui, Vec2,
};
use nanoopc_core::optics::{OpticalModelKind, OpticalParams, SourceShape};

const SOURCE_FILL: Color32 = Color32::from_rgb(24, 95, 133);
const SAMPLE_COLOR: Color32 = Color32::from_rgb(119, 222, 255);
const PUPIL_COLOR: Color32 = Color32::from_rgb(118, 137, 156);
const AXIS_COLOR: Color32 = Color32::from_rgb(52, 72, 89);

#[derive(Default)]
pub(crate) struct SourcePreview {
    mask: Option<SourceMask>,
}

struct SourceMask {
    shape: SourceShape,
    extent: f32,
    texture: TextureHandle,
}

impl SourcePreview {
    pub(crate) fn show(&mut self, ui: &mut Ui, params: &mut OpticalParams) {
        if params.model_kind == OpticalModelKind::Gaussian {
            ui.label("Gaussian point spread function");
            return;
        }

        Self::edit_shape(ui, &mut params.source);
        let shape = &params.source;
        if self.mask.as_ref().is_some_and(|mask| &mask.shape != shape) {
            self.mask = None;
        }
        let mask = self.mask.get_or_insert_with(|| {
            let extent = shape.max_sigma().max(1.0) as f32;
            let texture = ui.ctx().load_texture(
                "optical_source_mask",
                source_mask_image(shape, extent),
                TextureOptions::LINEAR,
            );
            SourceMask {
                shape: shape.clone(),
                extent,
                texture,
            }
        });
        let samples = params.sampled_illumination();

        ui.add_space(5.0);
        ui.horizontal(|ui| {
            ui.strong("Illumination source");
            ui.label(egui::RichText::new(shape_parameters(shape)).weak());
        });
        let size = ui.available_width().min(210.0);
        let (chart, _) = ui.allocate_exact_size(Vec2::splat(size), Sense::hover());
        let plot = chart.shrink((size * 0.11).min(23.0));
        let painter = ui.painter_at(chart);
        painter.rect_filled(chart, 6.0, Color32::from_rgb(13, 17, 23));
        let project = |sx: f32, sy: f32| {
            plot.center() + Vec2::new(sx, -sy) * (plot.width() / (2.0 * mask.extent))
        };

        painter.image(
            mask.texture.id(),
            plot,
            Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
            Color32::WHITE,
        );
        for (start, end) in [
            (project(-mask.extent, 0.0), project(mask.extent, 0.0)),
            (project(0.0, -mask.extent), project(0.0, mask.extent)),
        ] {
            painter.line_segment([start, end], Stroke::new(1.0_f32, AXIS_COLOR));
        }
        painter.circle_stroke(
            plot.center(),
            plot.width() / (2.0 * mask.extent),
            Stroke::new(1.0_f32, PUPIL_COLOR),
        );
        for &(sx, sy, _) in &samples {
            painter.circle_filled(project(sx as f32, sy as f32), 1.65, SAMPLE_COLOR);
        }

        for (position, align, label) in [
            (
                Pos2::new(plot.right() + 5.0, plot.center().y),
                Align2::LEFT_CENTER,
                "σx",
            ),
            (
                Pos2::new(plot.center().x, plot.top() - 5.0),
                Align2::CENTER_BOTTOM,
                "σy",
            ),
            (
                project(-1.0, 0.0) + Vec2::new(0.0, 6.0),
                Align2::CENTER_TOP,
                "−1",
            ),
            (
                project(1.0, 0.0) + Vec2::new(0.0, 6.0),
                Align2::CENTER_TOP,
                "1",
            ),
            (
                project(0.0, 1.0) + Vec2::new(-5.0, 0.0),
                Align2::RIGHT_CENTER,
                "1",
            ),
            (
                project(0.0, -1.0) + Vec2::new(-5.0, 0.0),
                Align2::RIGHT_CENTER,
                "−1",
            ),
        ] {
            painter.text(
                position,
                align,
                label,
                FontId::proportional(11.0),
                PUPIL_COLOR,
            );
        }
        ui.horizontal_wrapped(|ui| {
            ui.label(
                egui::RichText::new("■ Source shape")
                    .color(SOURCE_FILL.gamma_multiply(1.85))
                    .small(),
            );
            ui.label(
                egui::RichText::new(format!("• {} samples", samples.len()))
                    .color(SAMPLE_COLOR)
                    .small(),
            );
            ui.label(
                egui::RichText::new("○ σ = 1 pupil")
                    .color(PUPIL_COLOR)
                    .small(),
            );
        });
    }

    fn edit_shape(ui: &mut Ui, shape: &mut SourceShape) {
        let choices = [
            (
                "Annular",
                SourceShape::Annular {
                    sigma_in: 0.55,
                    sigma_out: 0.85,
                },
            ),
            ("Conventional", SourceShape::Conventional { sigma: 0.75 }),
            (
                "Dipole X",
                SourceShape::Dipole {
                    sigma_center: 0.72,
                    radius: 0.20,
                    horizontal: true,
                },
            ),
            (
                "Dipole Y",
                SourceShape::Dipole {
                    sigma_center: 0.72,
                    radius: 0.20,
                    horizontal: false,
                },
            ),
            (
                "Quasar",
                SourceShape::Quasar {
                    sigma_in: 0.55,
                    sigma_out: 0.85,
                    opening_angle_deg: 30.0,
                },
            ),
        ];

        ui.horizontal(|ui| {
            ui.label("Source");
            ComboBox::from_id_salt("source_combo")
                .selected_text(shape_name(shape))
                .width(165.0)
                .show_ui(ui, |ui| {
                    for (name, preset) in choices {
                        if ui
                            .selectable_label(shape_name(shape) == name, name)
                            .clicked()
                        {
                            *shape = preset;
                        }
                    }
                });
        });
    }
}

fn shape_name(shape: &SourceShape) -> &'static str {
    match shape {
        SourceShape::Annular { .. } => "Annular",
        SourceShape::Conventional { .. } => "Conventional",
        SourceShape::Dipole {
            horizontal: true, ..
        } => "Dipole X",
        SourceShape::Dipole {
            horizontal: false, ..
        } => "Dipole Y",
        SourceShape::Quasar { .. } => "Quasar",
    }
}

fn shape_parameters(shape: &SourceShape) -> String {
    match shape {
        SourceShape::Annular {
            sigma_in,
            sigma_out,
        } => format!("σ {sigma_in:.2}–{sigma_out:.2}"),
        SourceShape::Conventional { sigma } => format!("σ {sigma:.2}"),
        SourceShape::Dipole {
            sigma_center,
            radius,
            ..
        } => format!("σc {sigma_center:.2} · r {radius:.2}"),
        SourceShape::Quasar {
            sigma_in,
            sigma_out,
            opening_angle_deg,
        } => {
            format!("σ {sigma_in:.2}–{sigma_out:.2} · {opening_angle_deg}°")
        }
    }
}

/// The filled region follows the model's analytic support. The UI overlays its actual discrete samples.
fn source_mask_image(shape: &SourceShape, extent: f32) -> ColorImage {
    const SIZE: usize = 192;
    let extent = f64::from(extent);
    let step = 2.0 * extent / SIZE as f64;
    ColorImage::new(
        [SIZE, SIZE],
        (0..SIZE * SIZE)
            .map(|index| {
                let x = -extent + (index % SIZE) as f64 * step;
                let y = extent - (index / SIZE) as f64 * step;
                let covered = [(0.25, 0.25), (0.25, 0.75), (0.75, 0.25), (0.75, 0.75)]
                    .into_iter()
                    .filter(|&(dx, dy)| shape.contains(x + dx * step, y - dy * step))
                    .count();
                SOURCE_FILL.gamma_multiply(covered as f32 / 4.0)
            })
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn source_fill_retains_annular_hole_and_rotates_dipole() {
        let image = source_mask_image(
            &SourceShape::Annular {
                sigma_in: 0.55,
                sigma_out: 0.85,
            },
            1.0,
        );
        let pixel = |image: &ColorImage, sx: f64, sy: f64| {
            let [width, height] = image.size;
            let x = ((sx + 1.0) * 0.5 * width as f64) as usize;
            let y = ((1.0 - sy) * 0.5 * height as f64) as usize;
            image.pixels[y * width + x]
        };
        assert_eq!(pixel(&image, 0.0, 0.0), Color32::TRANSPARENT);
        assert_eq!(pixel(&image, 0.7, 0.0), SOURCE_FILL);
        assert_eq!(pixel(&image, 0.9, 0.0), Color32::TRANSPARENT);

        let dipole = |horizontal| {
            source_mask_image(
                &SourceShape::Dipole {
                    sigma_center: 0.72,
                    radius: 0.2,
                    horizontal,
                },
                1.0,
            )
        };
        let x_poles = dipole(true);
        let y_poles = dipole(false);
        assert_eq!(pixel(&x_poles, 0.72, 0.0), SOURCE_FILL);
        assert_eq!(pixel(&x_poles, 0.0, 0.72), Color32::TRANSPARENT);
        assert_eq!(pixel(&y_poles, 0.72, 0.0), Color32::TRANSPARENT);
        assert_eq!(pixel(&y_poles, 0.0, 0.72), SOURCE_FILL);
    }

    #[test]
    fn preview_draws_configured_samples_and_gaussian_has_no_pupil_plot() {
        let ctx = egui::Context::default();
        let mut preview = SourcePreview::default();
        let mut params = OpticalParams::arf_193_immersion();
        params.source_grid_half_samples = 4;
        for kind in [
            OpticalModelKind::HopkinsSocs,
            OpticalModelKind::Abbe,
            OpticalModelKind::Gaussian,
        ] {
            params.model_kind = kind;
            let frame = ctx.run(egui::RawInput::default(), |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| preview.show(ui, &mut params));
            });
            let sample_count = frame.shapes.iter().filter(|shape| {
                matches!(&shape.shape, egui::Shape::Circle(circle) if circle.fill == SAMPLE_COLOR)
            }).count();
            let expected = if kind == OpticalModelKind::Gaussian {
                0
            } else {
                params.sampled_illumination().len()
            };
            assert_eq!(sample_count, expected, "{kind:?}");
        }
    }
}
