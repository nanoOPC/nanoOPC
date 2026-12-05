use egui::{Color32, ColorImage};

/// Scientific Inferno perceptual colormap (piecewise linear stops in sRGB).
pub fn inferno_color(t: f64, alpha: u8) -> Color32 {
    const STOPS: [(f64, [u8; 3]); 7] = [
        (0.00, [4, 3, 14]),
        (0.18, [45, 17, 95]),
        (0.36, [114, 31, 129]),
        (0.55, [182, 54, 121]),
        (0.72, [231, 95, 76]),
        (0.87, [251, 164, 41]),
        (1.00, [252, 255, 164]),
    ];
    let x = t.clamp(0.0, 1.0);
    for w in STOPS.windows(2) {
        let (t0, c0) = w[0];
        let (t1, c1) = w[1];
        if x <= t1 {
            let f = ((x - t0) / (t1 - t0).max(1e-9)).clamp(0.0, 1.0);
            let r = (c0[0] as f64 + f * (c1[0] as f64 - c0[0] as f64)).round() as u8;
            let g = (c0[1] as f64 + f * (c1[1] as f64 - c0[1] as f64)).round() as u8;
            let b = (c0[2] as f64 + f * (c1[2] as f64 - c0[2] as f64)).round() as u8;
            return Color32::from_rgba_unmultiplied(r, g, b, alpha);
        }
    }
    Color32::from_rgba_unmultiplied(252, 255, 164, alpha)
}

/// Cyan/teal colormap for continuous ILT / level-set mask fields.
pub fn mask_field_color(t: f64, alpha: u8) -> Color32 {
    let x = t.clamp(0.0, 1.0);
    let r = (12.0 + 44.0 * x).round() as u8;
    let g = (24.0 + 195.0 * x).round() as u8;
    let b = (40.0 + 215.0 * x).round() as u8;
    Color32::from_rgba_unmultiplied(r, g, b, (alpha as f64 * (0.15 + 0.85 * x)).round() as u8)
}

/// Convert a row-major `(ny, nx)` aerial field (Y-up in physical coords) into an `egui::ColorImage`
/// (Y-down in screen texture coords), supporting optional Before/After split-wipe blending.
pub fn build_aerial_image(
    aerial_before: &[f64],
    aerial_after: &[f64],
    nx: usize,
    ny: usize,
    show_before: bool,
    wipe_fraction: f32,
    alpha: u8,
) -> ColorImage {
    let max_val = aerial_before
        .iter()
        .chain(aerial_after.iter())
        .copied()
        .fold(1.0f64, f64::max);
    let inv_max = 1.0 / max_val.max(1e-6);
    let split_col = ((nx as f32) * wipe_fraction.clamp(0.0, 1.0)).round() as usize;

    let mut pixels = vec![Color32::TRANSPARENT; nx * ny];
    for ty in 0..ny {
        // Flip Y so row 0 of texture corresponds to top (ny - 1 in physical Y-up grid)
        let py = ny - 1 - ty;
        let row_src = py * nx;
        let row_dst = ty * nx;
        for px in 0..nx {
            let v = if show_before || px >= split_col {
                aerial_before[row_src + px]
            } else {
                aerial_after[row_src + px]
            };
            pixels[row_dst + px] = inferno_color(v * inv_max, alpha);
        }
    }
    ColorImage {
        size: [nx, ny],
        source_size: egui::vec2(nx as f32, ny as f32),
        pixels,
    }
}

/// Convert a continuous `[0, 1]` ILT mask field into an `egui::ColorImage`.
pub fn build_mask_field_image(field: &[f64], nx: usize, ny: usize, alpha: u8) -> ColorImage {
    let mut pixels = vec![Color32::TRANSPARENT; nx * ny];
    for ty in 0..ny {
        let py = ny - 1 - ty;
        let row_src = py * nx;
        let row_dst = ty * nx;
        for px in 0..nx {
            pixels[row_dst + px] = mask_field_color(field[row_src + px], alpha);
        }
    }
    ColorImage {
        size: [nx, ny],
        source_size: egui::vec2(nx as f32, ny as f32),
        pixels,
    }
}
