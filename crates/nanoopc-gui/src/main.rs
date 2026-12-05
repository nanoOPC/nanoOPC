#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod charts;
mod colormap;
mod ruler;
mod solver_task;
mod source_preview;
mod viewport;

use std::path::PathBuf;

use app::NanoOpcApp;

/// Synthesize a crisp 64x64 RGBA window/taskbar icon matching the nanoOPC L-corner OPC emblem.
fn build_app_icon() -> egui::IconData {
    let size = 64usize;
    let mut rgba = vec![0u8; size * size * 4];
    let set_px = |buf: &mut [u8], x: usize, y: usize, c: [u8; 4]| {
        if x < size && y < size {
            let i = (y * size + x) * 4;
            buf[i..i + 4].copy_from_slice(&c);
        }
    };

    for y in 0..size {
        for x in 0..size {
            // Rounded dark silicon background
            let dx = (x as f32 - 31.5).abs();
            let dy = (y as f32 - 31.5).abs();
            let corner_x = (dx - 20.0).max(0.0);
            let corner_y = (dy - 20.0).max(0.0);
            let dist = corner_x.hypot(corner_y);
            if dist <= 11.5 {
                let is_border = dist > 9.8;
                let bg = if is_border {
                    [48, 54, 61, 255]
                } else {
                    [13, 18, 30, 255]
                };
                set_px(&mut rgba, x, y, bg);
            }
        }
    }

    // Amber OPC mask L-frame with hammerheads
    let fill_rect = |buf: &mut [u8], x0: usize, y0: usize, x1: usize, y1: usize, c: [u8; 4]| {
        for y in y0..=y1 {
            for x in x0..=x1 {
                set_px(buf, x, y, c);
            }
        }
    };
    let amber = [245, 158, 11, 255];
    let cyan = [56, 189, 248, 255];
    let emerald = [52, 211, 153, 255];
    let dark = [15, 23, 42, 255];

    fill_rect(&mut rgba, 12, 11, 29, 17, amber);
    fill_rect(&mut rgba, 14, 15, 27, 51, amber);
    fill_rect(&mut rgba, 12, 37, 52, 51, amber);
    fill_rect(&mut rgba, 46, 35, 52, 52, amber);
    fill_rect(&mut rgba, 16, 15, 25, 48, dark);
    fill_rect(&mut rgba, 16, 40, 49, 48, dark);

    // Cyan target L-corner
    fill_rect(&mut rgba, 17, 16, 24, 47, cyan);
    fill_rect(&mut rgba, 17, 41, 48, 47, cyan);
    fill_rect(&mut rgba, 19, 18, 22, 45, emerald);
    fill_rect(&mut rgba, 19, 43, 46, 45, emerald);

    egui::IconData {
        rgba,
        width: size as u32,
        height: size as u32,
    }
}

fn main() -> eframe::Result {
    let initial_file = std::env::args().nth(1).map(PathBuf::from);
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title(format!(
                "nanoOPC {} — Pure-Rust Computational Lithography Workbench",
                env!("CARGO_PKG_VERSION")
            ))
            .with_icon(std::sync::Arc::new(build_app_icon()))
            .with_inner_size([1460.0, 880.0])
            .with_min_inner_size([1024.0, 660.0]),
        ..Default::default()
    };

    eframe::run_native(
        "nanoOPC",
        options,
        Box::new(move |cc| {
            cc.egui_ctx.set_visuals(egui::Visuals::dark());
            Ok(Box::new(NanoOpcApp::new(initial_file)))
        }),
    )
}
