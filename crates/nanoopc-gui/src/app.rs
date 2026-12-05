use std::path::{Path, PathBuf};

use egui::{Color32, RichText, TextureHandle, TextureOptions, Ui};
use nanoopc_core::geometry::{
    FragmentationStrategy, MepPlacement, SegmentationResult, fragment_polygons,
};
use nanoopc_core::layout_io::{
    CanonicalPattern, ComparisonLayerMap, LayerSpec, LayoutInventory, LoadedLayoutClip, OpcReview,
    PrintedContourComparison, PrintedContourFields, export_comparison_layout,
    export_opc_review_layout, export_printed_contour_layout, export_replacement_layout,
    inspect_layout_file, load_layout_clip, write_canonical_pattern,
};
use nanoopc_core::optics::{OpticalModelKind, OpticalParams, ResistModel};
use nanoopc_core::solvers::{
    IterationRecord, RunResult, SolverConfig, SolverKind, SolverMetadata, all_solver_metadata,
};

use crate::charts::{draw_convergence_chart, draw_socs_spectrum};
use crate::colormap::{build_aerial_image, build_mask_field_image};
use crate::ruler::Ruler;
use crate::solver_task::{SolverEvent, SolverTask};
use crate::source_preview::SourcePreview;
use crate::viewport::{
    LayerVisibility, SelectedMarker, ViewportCamera, ViewportScene, render_viewport,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RightTab {
    Meps,
    SegPoints,
    Metrics,
}

const SAMPLE_NAMES: [&str; 8] = [
    "m1_benchmark",
    "l_corner",
    "iso_dense_lines",
    "t_junction",
    "sram_clip",
    "contact_array",
    "sky130_inv_1 (OASIS)",
    "sky130_fah_1 (OASIS)",
];

fn find_bundled_examples_dir() -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        // Windows .zip & Linux .tar.gz layout: <exe_dir>/examples/layouts
        candidates.push(dir.join("examples").join("layouts"));
        // macOS .app bundle layout: nanoOPC.app/Contents/MacOS/../Resources/examples/layouts
        if let Some(contents) = dir.parent() {
            candidates.push(contents.join("Resources").join("examples").join("layouts"));
        }
    }
    // Repo checkout working directory
    candidates.push(PathBuf::from("examples").join("layouts"));
    candidates.into_iter().find(|p| p.exists())
}

const OPTICAL_PRESET_NAMES: [&str; 4] = ["arf_193_immersion", "arf_193_dry", "krf_248", "gaussian"];

pub struct NanoOpcApp {
    // Layout state
    inventory: Option<LayoutInventory>,
    clip: Option<LoadedLayoutClip>,
    preview_seg: Option<SegmentationResult>,
    selected_cell_idx: usize,
    selected_layer_idx: usize,
    canonical_idx: usize,
    temp_dir: PathBuf,

    // Model & solver config
    preset_idx: usize,
    optical_params: OpticalParams,
    source_preview: SourcePreview,
    solver_kind: SolverKind,
    solver_config: SolverConfig,
    solvers_meta: Vec<SolverMetadata>,

    // Execution state
    result: Option<RunResult>,
    solver_task: Option<SolverTask>,
    progress_frac: f32,
    live_history: Vec<IterationRecord>,
    status_msg: String,

    // Viewport & review state
    camera: ViewportCamera,
    needs_fit: bool,
    visibility: LayerVisibility,
    show_before: bool,
    wipe_fraction: f32,
    last_tex_state: (bool, i32),
    aerial_tex: Option<TextureHandle>,
    cont_mask_tex: Option<TextureHandle>,
    cursor_nm: Option<(f64, f64)>,
    ruler: Ruler,
    selected_marker: SelectedMarker,
    right_tab: RightTab,
    only_violations: bool,
    embed_opc_review: bool,
}

impl NanoOpcApp {
    pub fn new(initial_file: Option<PathBuf>) -> Self {
        let temp_dir = std::env::temp_dir().join("nanoopc_rust_gui");
        let _ = std::fs::create_dir_all(&temp_dir);

        let mut app = Self {
            inventory: None,
            clip: None,
            preview_seg: None,
            selected_cell_idx: 0,
            selected_layer_idx: 0,
            canonical_idx: 0,
            temp_dir,
            preset_idx: 0,
            optical_params: OpticalParams::arf_193_immersion(),
            source_preview: SourcePreview::default(),
            solver_kind: SolverKind::MbopcIntensity,
            solver_config: SolverConfig {
                solver: SolverKind::MbopcIntensity,
                max_iters: 20,
                pixel_nm: 6.0,
                ..SolverConfig::default()
            },
            solvers_meta: all_solver_metadata(),
            result: None,
            solver_task: None,
            progress_frac: 0.0,
            live_history: Vec::new(),
            status_msg: "Ready — Pure-Rust Native Computational Lithography Workbench".into(),
            camera: ViewportCamera::default(),
            needs_fit: true,
            visibility: LayerVisibility::default(),
            show_before: false,
            wipe_fraction: 1.0,
            last_tex_state: (false, 100),
            aerial_tex: None,
            cont_mask_tex: None,
            cursor_nm: None,
            ruler: Ruler::default(),
            selected_marker: SelectedMarker::None,
            right_tab: RightTab::Meps,
            only_violations: false,
            embed_opc_review: false,
        };

        if let Some(p) = initial_file
            && p.exists()
        {
            app.load_file(&p);
        } else {
            app.load_sample(SAMPLE_NAMES[0]);
        }
        app
    }

    pub fn load_sample(&mut self, name: &str) {
        if let Some(dir) = find_bundled_examples_dir() {
            let bundled = match name {
                "sky130_inv_1 (OASIS)" => {
                    Some(dir.join("sky130").join("sky130_fd_sc_hd__inv_1.oas"))
                }
                "sky130_fah_1 (OASIS)" => {
                    Some(dir.join("sky130").join("sky130_fd_sc_hd__fah_1.oas"))
                }
                other => Some(dir.join("canonical").join(format!("{other}.oas"))),
            };
            if let Some(p) = bundled
                && p.exists()
            {
                if name.starts_with("sky130_") {
                    self.preset_idx = 2; // krf_248 matches SKY130 CD scale
                    self.optical_params = OpticalParams::krf_248();
                    self.solver_config.pixel_nm = 16.0;
                } else {
                    self.preset_idx = 0; // arf_193_immersion
                    self.optical_params = OpticalParams::arf_193_immersion();
                    self.solver_config.pixel_nm = 8.0;
                }
                self.load_file(&p);
                return;
            }
        }
        // Fallback: synthesize canonical OASIS on-the-fly in temp dir so the binary works even solo!
        let fallback_name = if name.starts_with("sky130_") {
            "m1_benchmark"
        } else {
            name
        };
        let out_path = self.temp_dir.join(format!("{fallback_name}.oas"));
        if let Ok(pat) = CanonicalPattern::from_name(fallback_name)
            && write_canonical_pattern(pat, &out_path, LayerSpec::new(1, 0)).is_ok()
        {
            self.load_file(&out_path);
        }
    }

    pub fn load_file(&mut self, path: &Path) {
        match inspect_layout_file(path) {
            Ok(inv) => {
                self.selected_cell_idx = 0;
                self.selected_layer_idx = inv
                    .layers
                    .iter()
                    .position(|l| *l == LayerSpec::new(1, 0) || *l == LayerSpec::new(67, 20))
                    .unwrap_or(0);
                self.inventory = Some(inv);
                self.reload_active_clip();
            }
            Err(err) => {
                self.status_msg = format!("Load error: {err}");
            }
        }
    }

    fn reload_active_clip(&mut self) {
        if let Some(task) = &mut self.solver_task {
            task.discard();
        }
        self.clip = None;
        self.preview_seg = None;
        self.result = None;
        self.aerial_tex = None;
        self.cont_mask_tex = None;
        self.progress_frac = 0.0;
        self.live_history.clear();
        self.selected_marker = SelectedMarker::None;
        self.ruler.enabled = false;
        self.ruler.clear();

        let Some(inv) = &self.inventory else {
            return;
        };
        let cells = if !inv.top_cells.is_empty() {
            &inv.top_cells
        } else {
            &inv.cells
        };
        let top_cell = cells.get(self.selected_cell_idx).map(|s| s.as_str());
        let Some(&layer) = inv.layers.get(self.selected_layer_idx) else {
            self.status_msg = "Layout has no selectable layer.".into();
            return;
        };
        match load_layout_clip(&inv.path, top_cell, layer, None, true) {
            Ok(clip) => {
                let seg =
                    fragment_polygons(&clip.target_polygons, &self.solver_config.segmentation).ok();
                let n_pts = seg
                    .as_ref()
                    .map(|s| s.segmentation_points.len())
                    .unwrap_or(0);
                let n_segs = seg.as_ref().map(|s| s.segments.len()).unwrap_or(0);
                self.status_msg = format!(
                    "Loaded {} ({}, DBU={} nm) | {} polygon(s), {} segments, {} segmentation points",
                    Path::new(&inv.path)
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("layout"),
                    inv.format,
                    inv.dbu_nm,
                    clip.target_polygons.len(),
                    n_segs,
                    n_pts
                );
                self.preview_seg = seg;
                self.clip = Some(clip);
                self.needs_fit = true;
            }
            Err(err) => {
                self.status_msg = format!("Layer load notice: {err}");
            }
        }
    }

    pub fn start_solver(&mut self, ctx: &egui::Context) {
        let Some(clip) = &self.clip else {
            return;
        };
        if self.solver_task.is_some() {
            return;
        }
        let mut config = self.solver_config.clone();
        config.solver = self.solver_kind;

        match SolverTask::start(ctx.clone(), clip, self.optical_params.clone(), config) {
            Ok(task) => {
                self.solver_task = Some(task);
                self.progress_frac = 0.0;
                self.live_history.clear();
                self.status_msg = format!("Running {}...", self.solver_kind.id());
            }
            Err(err) => self.status_msg = format!("Could not start solver: {err}"),
        }
    }

    fn poll_worker(&mut self, ctx: &egui::Context) {
        while let Some(event) = self.solver_task.as_ref().and_then(SolverTask::poll) {
            match event {
                SolverEvent::Progress(record, total) => {
                    self.progress_frac =
                        (record.iteration as f32 / total.max(1) as f32).clamp(0.0, 1.0);
                    self.status_msg = format!(
                        "Iter {}/{}: L2={:.0} px, Mean |EPE|={:.2} nm",
                        record.iteration, total, record.l2_error_pixels, record.mean_abs_epe_nm
                    );
                    self.live_history.push(record);
                }
                SolverEvent::Finished(result) => {
                    self.solver_task = None;
                    self.progress_frac = 1.0;
                    self.status_msg = format!(
                        "Completed {} in {:.1} ms | L2: {:.0}->{:.0} px | Mean |EPE|: {:.2}->{:.2} nm | Stop: {}",
                        result.solver_metadata.id,
                        result.total_runtime_ms,
                        result.metrics_before.l2_error_pixels,
                        result.metrics_after.l2_error_pixels,
                        result.metrics_before.mean_abs_epe_nm,
                        result.metrics_after.mean_abs_epe_nm,
                        result.stop_reason
                    );
                    self.live_history = result.history.clone();
                    self.result = Some(*result);
                    self.rebuild_textures(ctx);
                    self.needs_fit = true;
                }
                SolverEvent::Failed(message) => {
                    self.solver_task = None;
                    self.status_msg = format!("Solver error: {message}");
                }
                SolverEvent::Discarded => self.solver_task = None,
            }
        }
    }

    fn rebuild_textures(&mut self, ctx: &egui::Context) {
        let Some(res) = &self.result else {
            return;
        };
        let aerial_img = build_aerial_image(
            &res.aerial_before,
            &res.aerial_after,
            res.grid.nx,
            res.grid.ny,
            self.show_before,
            self.wipe_fraction,
            230,
        );
        self.aerial_tex =
            Some(ctx.load_texture("nanoopc_aerial", aerial_img, TextureOptions::LINEAR));

        let mask_img = build_mask_field_image(
            &res.optimized_mask_continuous,
            res.grid.nx,
            res.grid.ny,
            140,
        );
        self.cont_mask_tex =
            Some(ctx.load_texture("nanoopc_cont_mask", mask_img, TextureOptions::NEAREST));
        self.last_tex_state = (
            self.show_before,
            (self.wipe_fraction * 100.0).round() as i32,
        );
    }

    fn current_solver_meta(&self) -> &SolverMetadata {
        let id = self.solver_kind.id();
        self.solvers_meta
            .iter()
            .find(|m| m.id == id)
            .unwrap_or(&self.solvers_meta[0])
    }

    fn export_comparison_dialog(&mut self) {
        let Some(res) = &self.result else {
            return;
        };
        if let Some(path) = rfd::FileDialog::new()
            .set_file_name(format!("nanoopc_{}_compare.oas", res.solver_metadata.id))
            .add_filter("OASIS / GDSII", &["oas", "gds"])
            .save_file()
        {
            let seg_pts: Vec<(f64, f64)> = res
                .segmentation
                .segmentation_points
                .iter()
                .map(|p| (p.x_nm, p.y_nm))
                .collect();
            let mep_pts: Vec<(f64, f64)> =
                res.meps_after.iter().map(|m| (m.x_nm, m.y_nm)).collect();
            let dbu = self.clip.as_ref().map(|c| c.dbu_nm).unwrap_or(1.0);
            match export_comparison_layout(
                &path,
                "NANOOPC_COMPARE",
                dbu,
                ComparisonLayerMap::default(),
                &res.original_polygons,
                &res.optimized_polygons,
                &res.nominal_contour_after,
                &res.outer_contour_after,
                &res.inner_contour_after,
                &seg_pts,
                &mep_pts,
            ) {
                Ok(()) => {
                    self.status_msg = format!("Exported comparison OASIS -> {}", path.display())
                }
                Err(e) => self.status_msg = format!("Export failed: {e}"),
            }
        }
    }

    fn export_printed_contours_dialog(&mut self) {
        let (Some(result), Some(clip)) = (&self.result, &self.clip) else {
            return;
        };
        if let Some(path) = rfd::FileDialog::new()
            .set_file_name(format!(
                "nanoopc_{}_printed_contours.oas",
                result.solver_metadata.id
            ))
            .add_filter("OASIS / GDSII", &["oas", "gds"])
            .save_file()
        {
            let comparison = PrintedContourComparison {
                grid: result.grid,
                threshold: result.optical_params.resist.nominal_threshold(),
                target: &result.original_polygons,
                aerial_before: &result.aerial_before,
                aerial_after: &result.aerial_after,
            };
            match export_printed_contour_layout(&path, clip.dbu_nm, comparison) {
                Ok(()) => {
                    self.status_msg = format!("Exported printed contours to {}", path.display())
                }
                Err(err) => self.status_msg = format!("Export failed: {err}"),
            }
        }
    }

    fn export_replacement_dialog(&mut self) {
        let (Some(res), Some(clip)) = (&self.result, &self.clip) else {
            return;
        };
        let Some(src) = &clip.source_path else {
            return;
        };
        if let Some(path) = rfd::FileDialog::new()
            .set_file_name(format!("nanoopc_{}_full.oas", res.solver_metadata.id))
            .add_filter("OASIS / GDSII", &["oas", "gds"])
            .save_file()
        {
            let result = if self.embed_opc_review {
                let segmentation_points: Vec<_> = res
                    .segmentation
                    .segmentation_points
                    .iter()
                    .map(|point| (point.x_nm, point.y_nm))
                    .collect();
                let model_evaluation_points: Vec<_> = res
                    .meps_after
                    .iter()
                    .map(|point| (point.x_nm, point.y_nm))
                    .collect();
                export_opc_review_layout(
                    &path,
                    &clip.top_cell,
                    clip.target_layer,
                    &res.optimized_polygons,
                    clip.dbu_nm,
                    Some((Path::new(src), clip.roi_nm)),
                    OpcReview {
                        contours: PrintedContourFields {
                            grid: res.grid,
                            threshold: res.optical_params.resist.nominal_threshold(),
                            aerial_before: &res.aerial_before,
                            aerial_after: &res.aerial_after,
                        },
                        target: &res.original_polygons,
                        segmentation_points: &segmentation_points,
                        model_evaluation_points: &model_evaluation_points,
                        sraf_layers: &[],
                        srif_layers: &[],
                    },
                )
                .map(|layers| format!(" (OPC review on layer {})", layers.contour_before.number))
            } else {
                export_replacement_layout(
                    src,
                    &path,
                    &clip.top_cell,
                    clip.target_layer,
                    clip.roi_nm,
                    &res.optimized_polygons,
                )
                .map(|()| String::new())
            };
            self.status_msg = match result {
                Ok(layers) => format!("Exported full layout to {}{}", path.display(), layers),
                Err(err) => format!("Export failed: {err}"),
            };
        }
    }

    fn render_left_panel(&mut self, ui: &mut Ui, ctx: &egui::Context) {
        egui::ScrollArea::vertical().show(ui, |ui| {
            // 1. OASIS / GDSII Layout Section
            ui.heading(
                RichText::new("1. OASIS / GDSII Layout")
                    .color(Color32::from_rgb(121, 192, 255))
                    .size(14.0),
            );
            ui.horizontal(|ui| {
                if ui.button("Open OASIS / GDS...").clicked()
                    && let Some(path) = rfd::FileDialog::new()
                        .add_filter("IC Layouts", &["oas", "oasis", "gds", "gdsii"])
                        .pick_file()
                {
                    self.load_file(&path);
                }
                if ui.button("Fit View").clicked() {
                    self.needs_fit = true;
                }
            });

            ui.horizontal(|ui| {
                ui.label("Samples:");
                egui::ComboBox::from_id_salt("canonical_combo")
                    .selected_text(SAMPLE_NAMES[self.canonical_idx])
                    .width(155.0)
                    .show_ui(ui, |ui| {
                        for (i, &name) in SAMPLE_NAMES.iter().enumerate() {
                            ui.selectable_value(&mut self.canonical_idx, i, name);
                        }
                    });
                if ui.button("Load").clicked() {
                    self.load_sample(SAMPLE_NAMES[self.canonical_idx]);
                }
            });

            if let Some(inv) = self.inventory.clone() {
                ui.label(
                    RichText::new(format!(
                        "{} ({}, DBU={} nm)",
                        Path::new(&inv.path)
                            .file_name()
                            .and_then(|s| s.to_str())
                            .unwrap_or("layout"),
                        inv.format,
                        inv.dbu_nm
                    ))
                    .small()
                    .color(Color32::from_rgb(159, 177, 199)),
                );

                let cells = if !inv.top_cells.is_empty() {
                    &inv.top_cells
                } else {
                    &inv.cells
                };
                let mut changed = false;
                ui.horizontal(|ui| {
                    ui.label("Top Cell:");
                    let cur = cells
                        .get(self.selected_cell_idx)
                        .map(|s| s.as_str())
                        .unwrap_or("-");
                    egui::ComboBox::from_id_salt("cell_combo")
                        .selected_text(cur)
                        .width(190.0)
                        .show_ui(ui, |ui| {
                            for (i, c) in cells.iter().enumerate() {
                                if ui
                                    .selectable_value(&mut self.selected_cell_idx, i, c)
                                    .changed()
                                {
                                    changed = true;
                                }
                            }
                        });
                });

                ui.horizontal(|ui| {
                    ui.label("Layer/DT:");
                    let cur_l = inv
                        .layers
                        .get(self.selected_layer_idx)
                        .map(|l| format!("{}/{}", l.number, l.datatype))
                        .unwrap_or_else(|| "-".into());
                    egui::ComboBox::from_id_salt("layer_combo")
                        .selected_text(cur_l)
                        .width(190.0)
                        .show_ui(ui, |ui| {
                            for (i, l) in inv.layers.iter().enumerate() {
                                let label = format!("{}/{}", l.number, l.datatype);
                                if ui
                                    .selectable_value(&mut self.selected_layer_idx, i, label)
                                    .changed()
                                {
                                    changed = true;
                                }
                            }
                        });
                });
                if changed {
                    self.reload_active_clip();
                }
            }

            ui.separator();

            // 2. Optical & Resist Model Section
            ui.heading(
                RichText::new("2. Optical & Resist Model")
                    .color(Color32::from_rgb(121, 192, 255))
                    .size(14.0),
            );
            ui.horizontal(|ui| {
                ui.label("Preset:");
                let mut preset_changed = false;
                egui::ComboBox::from_id_salt("preset_combo")
                    .selected_text(OPTICAL_PRESET_NAMES[self.preset_idx])
                    .width(175.0)
                    .show_ui(ui, |ui| {
                        for (i, &name) in OPTICAL_PRESET_NAMES.iter().enumerate() {
                            if ui.selectable_value(&mut self.preset_idx, i, name).changed() {
                                preset_changed = true;
                            }
                        }
                    });
                if preset_changed
                    && let Ok(p) = OpticalParams::from_preset(OPTICAL_PRESET_NAMES[self.preset_idx])
                {
                    self.optical_params = p;
                }
            });

            ui.horizontal(|ui| {
                ui.label("Physics:");
                egui::ComboBox::from_id_salt("physics_combo")
                    .selected_text(format!("{:?}", self.optical_params.model_kind))
                    .width(175.0)
                    .show_ui(ui, |ui| {
                        ui.selectable_value(
                            &mut self.optical_params.model_kind,
                            OpticalModelKind::HopkinsSocs,
                            "Hopkins SOCS",
                        );
                        ui.selectable_value(
                            &mut self.optical_params.model_kind,
                            OpticalModelKind::Abbe,
                            "Abbe 2D Source",
                        );
                        ui.selectable_value(
                            &mut self.optical_params.model_kind,
                            OpticalModelKind::Gaussian,
                            "Gaussian PSF",
                        );
                    });
            });

            ui.horizontal_wrapped(|ui| {
                ui.label("NA");
                ui.add(
                    egui::DragValue::new(&mut self.optical_params.na)
                        .range(0.2..=1.44)
                        .speed(0.02),
                );
                if self.optical_params.na > self.optical_params.immersion_index {
                    self.optical_params.immersion_index = self.optical_params.na.max(1.44);
                }
                let mut threshold = self.optical_params.resist.nominal_threshold();
                ui.label("Resist threshold");
                if ui
                    .add(
                        egui::DragValue::new(&mut threshold)
                            .range(0.05..=0.90)
                            .speed(0.01),
                    )
                    .changed()
                {
                    self.optical_params.resist = ResistModel::ConstantThreshold { threshold };
                }
            });
            ui.horizontal_wrapped(|ui| {
                ui.label("SOCS K");
                ui.add(
                    egui::DragValue::new(&mut self.optical_params.num_socs_kernels).range(1..=48),
                );
                ui.label("Pixel (nm)");
                ui.add(
                    egui::DragValue::new(&mut self.solver_config.pixel_nm)
                        .range(2.0..=25.0)
                        .speed(0.5),
                );
            });
            self.source_preview.show(ui, &mut self.optical_params);

            ui.separator();

            // 3. Published OPC / ILT Solver & Academic Citation Card
            ui.heading(
                RichText::new("3. OPC / ILT Solver & Citations")
                    .color(Color32::from_rgb(121, 192, 255))
                    .size(14.0),
            );
            egui::ComboBox::from_id_salt("solver_combo")
                .selected_text(format!(
                    "{} — {}",
                    self.solver_kind.id(),
                    self.current_solver_meta().display_name
                ))
                .width(285.0)
                .show_ui(ui, |ui| {
                    for kind in SolverKind::all() {
                        let meta = self
                            .solvers_meta
                            .iter()
                            .find(|m| m.id == kind.id())
                            .unwrap();
                        ui.selectable_value(
                            &mut self.solver_kind,
                            kind,
                            format!("{} — {}", kind.id(), meta.display_name),
                        );
                    }
                });

            ui.horizontal(|ui| {
                ui.label("Max Iters:");
                ui.add(egui::DragValue::new(&mut self.solver_config.max_iters).range(1..=120));
                ui.label("EPE Tol (nm):");
                ui.add(
                    egui::DragValue::new(&mut self.solver_config.epe_tolerance_nm)
                        .range(0.5..=30.0)
                        .speed(0.5),
                );
            });

            self.render_segmentation_options(ui);

            // Formal Academic Citation Card
            let meta = self.current_solver_meta().clone();
            egui::Frame::group(ui.style())
                .fill(Color32::from_rgb(13, 17, 23))
                .show(ui, |ui| {
                    ui.label(RichText::new(&meta.display_name).strong());
                    ui.label(
                        RichText::new(&meta.summary_en)
                            .small()
                            .color(Color32::from_rgb(159, 177, 199)),
                    );
                    ui.label(
                        RichText::new(&meta.formulation)
                            .monospace()
                            .small()
                            .color(Color32::from_rgb(242, 204, 96)),
                    );
                    ui.add_space(4.0);
                    for c in &meta.citations {
                        ui.horizontal_wrapped(|ui| {
                            ui.label(RichText::new(format!("[{}] {}", c.key, c.to_ieee())).small());
                            if let Some(url) = &c.url {
                                ui.hyperlink_to(
                                    RichText::new("DOI")
                                        .small()
                                        .color(Color32::from_rgb(88, 166, 255)),
                                    url,
                                );
                            }
                        });
                    }
                    if ui.button("Copy BibTeX").clicked() {
                        let bib = meta
                            .citations
                            .iter()
                            .map(|c| c.bibtex.as_str())
                            .collect::<Vec<_>>()
                            .join("\n\n");
                        ctx.copy_text(bib);
                        self.status_msg = format!("Copied BibTeX for '{}' to clipboard.", meta.id);
                    }
                });

            ui.add_space(6.0);

            // Run / Cancel / Export Buttons
            let running = self.solver_task.is_some();
            ui.horizontal(|ui| {
                let run_btn =
                    egui::Button::new(RichText::new("Run Solver").strong().color(Color32::WHITE))
                        .fill(Color32::from_rgb(31, 111, 235));
                if ui
                    .add_enabled(!running && self.clip.is_some(), run_btn)
                    .clicked()
                {
                    self.start_solver(ctx);
                }
                let cancel_btn = egui::Button::new(RichText::new("Cancel").color(Color32::WHITE))
                    .fill(Color32::from_rgb(218, 54, 51));
                let task = self.solver_task.as_ref().filter(|task| task.can_cancel());
                if ui.add_enabled(task.is_some(), cancel_btn).clicked()
                    && let Some(task) = task
                {
                    task.cancel();
                    self.status_msg = "Cancellation requested...".into();
                }
            });

            ui.add(egui::ProgressBar::new(self.progress_frac).show_percentage());

            ui.horizontal(|ui| {
                let has_res = self.result.is_some();
                if ui
                    .add_enabled(has_res, egui::Button::new("Export Compare OASIS..."))
                    .clicked()
                {
                    self.export_comparison_dialog();
                }
                if ui
                    .add_enabled(has_res, egui::Button::new("Export Full OASIS..."))
                    .clicked()
                {
                    self.export_replacement_dialog();
                }
            });
            ui.checkbox(
                &mut self.embed_opc_review,
                "Include OPC review layers in full layout",
            );
            if ui
                .add_enabled(
                    self.result.is_some(),
                    egui::Button::new("Export Printed Contours..."),
                )
                .clicked()
            {
                self.export_printed_contours_dialog();
            }
        });
    }

    fn render_segmentation_options(&mut self, ui: &mut Ui) {
        let config = &mut self.solver_config.segmentation;
        let previous_geometry = (config.fragmentation, config.max_segment_len_nm);
        ui.collapsing("Segmentation and MEP placement", |ui| {
            ui.horizontal(|ui| {
                ui.label("Fragmentation");
                egui::ComboBox::from_id_salt("fragmentation_strategy")
                    .selected_text(match config.fragmentation {
                        FragmentationStrategy::CornerAware => "Corner-aware",
                        FragmentationStrategy::DiffOpc => "DiffOPC centered",
                    })
                    .show_ui(ui, |ui| {
                        ui.selectable_value(
                            &mut config.fragmentation,
                            FragmentationStrategy::CornerAware,
                            "Corner-aware",
                        );
                        ui.selectable_value(
                            &mut config.fragmentation,
                            FragmentationStrategy::DiffOpc,
                            "DiffOPC centered",
                        );
                    });
            });
            ui.horizontal(|ui| {
                ui.label(if config.fragmentation == FragmentationStrategy::DiffOpc {
                    "Fragment pitch (nm)"
                } else {
                    "Max main fragment (nm)"
                });
                ui.add(
                    egui::DragValue::new(&mut config.max_segment_len_nm)
                        .range(5.0..=2000.0)
                        .speed(1.0),
                );
            });
            ui.horizontal(|ui| {
                ui.label("MEP placement");
                egui::ComboBox::from_id_salt("mep_placement")
                    .selected_text(match config.mep_placement {
                        MepPlacement::UniformPerFragment => "Uniform per fragment",
                        MepPlacement::FragmentMidpoint => "Fragment midpoint",
                        MepPlacement::BaselineMaxEpe => "Max baseline EPE",
                    })
                    .show_ui(ui, |ui| {
                        ui.selectable_value(
                            &mut config.mep_placement,
                            MepPlacement::UniformPerFragment,
                            "Uniform per fragment",
                        );
                        ui.selectable_value(
                            &mut config.mep_placement,
                            MepPlacement::FragmentMidpoint,
                            "Fragment midpoint",
                        );
                        ui.selectable_value(
                            &mut config.mep_placement,
                            MepPlacement::BaselineMaxEpe,
                            "Max baseline EPE",
                        );
                    });
            });
        });
        if previous_geometry != (config.fragmentation, config.max_segment_len_nm)
            && let Some(clip) = &self.clip
        {
            self.preview_seg = fragment_polygons(&clip.target_polygons, config).ok();
        }
    }

    fn render_right_panel(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            ui.selectable_value(&mut self.right_tab, RightTab::Meps, "Model Eval Points");
            ui.selectable_value(&mut self.right_tab, RightTab::SegPoints, "Segmentation Pts");
            ui.selectable_value(&mut self.right_tab, RightTab::Metrics, "Metrics & SOCS");
        });
        ui.separator();

        match self.right_tab {
            RightTab::Meps => {
                let meps = self
                    .result
                    .as_ref()
                    .map(|r| {
                        if self.show_before {
                            r.meps_before.as_slice()
                        } else {
                            r.meps_after.as_slice()
                        }
                    })
                    .unwrap_or(&[]);
                let viols = meps.iter().filter(|m| m.is_violation).count();
                ui.horizontal(|ui| {
                    ui.label(format!("MEPs: {} | Violations: {viols}", meps.len()));
                    ui.checkbox(&mut self.only_violations, "Violations only");
                });
                ui.separator();
                egui::ScrollArea::vertical().show(ui, |ui| {
                    egui::Grid::new("mep_grid")
                        .striped(true)
                        .spacing([8.0, 4.0])
                        .show(ui, |ui| {
                            for h in ["MEP", "Seg", "X(nm)", "Y(nm)", "I", "NILS", "EPE(nm)"] {
                                ui.label(RichText::new(h).strong().small());
                            }
                            ui.end_row();
                            for m in meps {
                                if self.only_violations && !m.is_violation {
                                    continue;
                                }
                                let is_sel = self.selected_marker == SelectedMarker::Mep(m.id);
                                let color = if m.is_violation {
                                    Color32::from_rgb(248, 113, 113)
                                } else {
                                    Color32::from_rgb(214, 224, 236)
                                };
                                if ui
                                    .selectable_label(
                                        is_sel,
                                        RichText::new(format!("#{}", m.id)).color(color).small(),
                                    )
                                    .clicked()
                                {
                                    self.selected_marker = SelectedMarker::Mep(m.id);
                                    self.camera.focus_point(m.x_nm, m.y_nm, 160.0);
                                }
                                ui.label(
                                    RichText::new(format!("{}", m.segment_id))
                                        .color(color)
                                        .small(),
                                );
                                ui.label(
                                    RichText::new(format!("{:.1}", m.x_nm)).color(color).small(),
                                );
                                ui.label(
                                    RichText::new(format!("{:.1}", m.y_nm)).color(color).small(),
                                );
                                ui.label(
                                    RichText::new(format!("{:.3}", m.aerial_intensity))
                                        .color(color)
                                        .small(),
                                );
                                ui.label(
                                    RichText::new(format!("{:.2}", m.nils)).color(color).small(),
                                );
                                ui.label(
                                    RichText::new(format!("{:+.2}", m.signed_epe_nm))
                                        .color(color)
                                        .small(),
                                );
                                ui.end_row();
                            }
                        });
                });
            }
            RightTab::SegPoints => {
                let seg_opt = self
                    .result
                    .as_ref()
                    .map(|r| &r.segmentation)
                    .or(self.preview_seg.as_ref());
                if let Some(seg) = seg_opt {
                    ui.label(format!(
                        "Segmentation Points: {} | Segments: {} (click to zoom)",
                        seg.segmentation_points.len(),
                        seg.segments.len()
                    ));
                    ui.separator();
                    egui::ScrollArea::vertical().show(ui, |ui| {
                        egui::Grid::new("seg_grid")
                            .striped(true)
                            .spacing([8.0, 4.0])
                            .show(ui, |ui| {
                                for h in ["Pt", "Poly", "Kind", "X(nm)", "Y(nm)", "Segs"] {
                                    ui.label(RichText::new(h).strong().small());
                                }
                                ui.end_row();
                                for sp in &seg.segmentation_points {
                                    let is_sel =
                                        self.selected_marker == SelectedMarker::SegPoint(sp.id);
                                    if ui
                                        .selectable_label(
                                            is_sel,
                                            RichText::new(format!("#{}", sp.id)).small(),
                                        )
                                        .clicked()
                                    {
                                        self.selected_marker = SelectedMarker::SegPoint(sp.id);
                                        self.camera.focus_point(sp.x_nm, sp.y_nm, 160.0);
                                    }
                                    ui.label(RichText::new(format!("{}", sp.polygon_id)).small());
                                    ui.label(RichText::new(format!("{:?}", sp.kind)).small());
                                    ui.label(RichText::new(format!("{:.1}", sp.x_nm)).small());
                                    ui.label(RichText::new(format!("{:.1}", sp.y_nm)).small());
                                    ui.label(
                                        RichText::new(format!(
                                            "{}/{}",
                                            sp.prev_segment_id, sp.next_segment_id
                                        ))
                                        .small(),
                                    );
                                    ui.end_row();
                                }
                            });
                    });
                } else {
                    ui.label("Load an OASIS/GDSII layout to inspect segmentation points.");
                }
            }
            RightTab::Metrics => {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    if let Some(res) = &self.result {
                        let mb = &res.metrics_before;
                        let ma = &res.metrics_after;
                        ui.label(
                            RichText::new(format!(
                                "{} ({:.1} ms | best iter {} | MRC: {})",
                                res.solver_metadata.id,
                                res.total_runtime_ms,
                                res.best_iteration,
                                if res.mrc_report.passed {
                                    "PASS"
                                } else {
                                    "WARN"
                                }
                            ))
                            .strong(),
                        );
                        ui.add_space(4.0);
                        egui::Grid::new("metrics_grid")
                            .striped(true)
                            .spacing([14.0, 4.0])
                            .show(ui, |ui| {
                                ui.label(RichText::new("Metric").strong());
                                ui.label(RichText::new("Before").strong());
                                ui.label(RichText::new("After").strong());
                                ui.end_row();

                                let rows = [
                                    (
                                        "L2 Error (px)",
                                        format!("{:.0}", mb.l2_error_pixels),
                                        format!("{:.0}", ma.l2_error_pixels),
                                    ),
                                    (
                                        "PVBand (nm²)",
                                        format!("{:.0}", mb.pvband_nm2),
                                        format!("{:.0}", ma.pvband_nm2),
                                    ),
                                    (
                                        "Mean |EPE| (nm)",
                                        format!("{:.2}", mb.mean_abs_epe_nm),
                                        format!("{:.2}", ma.mean_abs_epe_nm),
                                    ),
                                    (
                                        "Max |EPE| (nm)",
                                        format!("{:.2}", mb.max_abs_epe_nm),
                                        format!("{:.2}", ma.max_abs_epe_nm),
                                    ),
                                    (
                                        "Violations",
                                        format!("{}/{}", mb.epe_violations, mb.total_meps),
                                        format!("{}/{}", ma.epe_violations, ma.total_meps),
                                    ),
                                    (
                                        "Mean NILS",
                                        format!("{:.2}", mb.mean_nils),
                                        format!("{:.2}", ma.mean_nils),
                                    ),
                                ];
                                for (label, b, a) in rows {
                                    ui.label(label);
                                    ui.label(b);
                                    ui.label(
                                        RichText::new(a)
                                            .strong()
                                            .color(Color32::from_rgb(52, 211, 153)),
                                    );
                                    ui.end_row();
                                }
                            });
                    } else {
                        ui.label("Run any OPC or ILT solver to view Before/After metrology.");
                    }

                    ui.add_space(10.0);
                    draw_convergence_chart(ui, &self.live_history, 170.0);
                    ui.add_space(10.0);
                    if let Some(res) = &self.result {
                        draw_socs_spectrum(
                            ui,
                            &res.socs_summary.eigenvalues,
                            res.socs_summary.energy_ratio,
                            150.0,
                        );
                    }
                });
            }
        }
    }
}

impl eframe::App for NanoOpcApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll_worker(ctx);
        if self.clip.is_some()
            && !ctx.wants_keyboard_input()
            && ctx.input(|input| input.key_pressed(egui::Key::R))
        {
            self.ruler.enabled = !self.ruler.enabled;
        }
        if ctx.input(|input| input.key_pressed(egui::Key::Escape)) {
            self.ruler.clear();
        }

        // Rebuild GPU aerial texture whenever Before/After or Wipe slider changes
        let cur_tex_state = (
            self.show_before,
            (self.wipe_fraction * 100.0).round() as i32,
        );
        if self.result.is_some() && cur_tex_state != self.last_tex_state {
            self.rebuild_textures(ctx);
        }

        // Top Layer Visibility & Compare Bar
        egui::TopBottomPanel::top("top_layer_bar").show(ctx, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new("Layers:")
                        .strong()
                        .color(Color32::from_rgb(121, 192, 255)),
                );
                ui.checkbox(&mut self.visibility.original, "Original OASIS");
                ui.checkbox(&mut self.visibility.context, "Context");
                ui.checkbox(&mut self.visibility.optimized, "Optimized Mask");
                ui.checkbox(&mut self.visibility.seg_points, "Seg Points");
                ui.checkbox(&mut self.visibility.seg_normals, "Normals");
                ui.checkbox(&mut self.visibility.meps, "MEPs");
                ui.checkbox(&mut self.visibility.epe_vectors, "EPE Vectors");
                ui.checkbox(&mut self.visibility.aerial, "Aerial Image");
                ui.checkbox(&mut self.visibility.nominal_contour, "Printed Contour");
                ui.checkbox(&mut self.visibility.pvband, "PVBand");
                ui.checkbox(&mut self.visibility.cont_mask, "ILT Field");
                ui.separator();
                ui.add_enabled_ui(self.clip.is_some(), |ui| {
                    ui.toggle_value(&mut self.ruler.enabled, "Ruler")
                        .on_hover_text("Click two points · Shift constrains to X or Y · R toggles");
                    ui.add_enabled(
                        self.ruler.enabled,
                        egui::Checkbox::new(&mut self.ruler.snap_to_segment, "Snap to segment"),
                    )
                    .on_hover_text("Snap ruler endpoints to nearby visible polygon edges");
                    if ui
                        .add_enabled(
                            self.ruler.has_measurement(),
                            egui::Button::new("Clear ruler"),
                        )
                        .clicked()
                    {
                        self.ruler.clear();
                    }
                });
            });
        });

        // Bottom Status & Before/After Wipe Bar
        egui::TopBottomPanel::bottom("bottom_status_bar").show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.checkbox(&mut self.show_before, "Show Before");
                ui.label("Wipe:");
                ui.add(egui::Slider::new(&mut self.wipe_fraction, 0.0..=1.0).show_value(false));
                ui.separator();
                if let Some((x, y)) = self.cursor_nm {
                    ui.label(RichText::new(format!("Cursor: ({x:.1}, {y:.1}) nm")).monospace());
                } else {
                    ui.label(RichText::new("Cursor: — nm").monospace());
                }
                ui.separator();
                ui.label(RichText::new(&self.status_msg).color(Color32::from_rgb(159, 177, 199)));
            });
        });

        // Left Control Dock
        egui::SidePanel::left("left_controls")
            .default_width(320.0)
            .resizable(true)
            .show(ctx, |ui| {
                self.render_left_panel(ui, ctx);
            });

        // Right Inspector Dock
        egui::SidePanel::right("right_inspector")
            .default_width(390.0)
            .resizable(true)
            .show(ctx, |ui| {
                self.render_right_panel(ui);
            });

        // Center Interactive CAD Viewport
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE)
            .show(ctx, |ui| {
                if self.needs_fit {
                    if let Some(res) = &self.result {
                        self.camera
                            .fit_bounds(&res.roi_nm, ui.available_rect_before_wrap());
                    } else if let Some(clip) = &self.clip {
                        self.camera
                            .fit_bounds(&clip.roi_nm, ui.available_rect_before_wrap());
                    }
                    self.needs_fit = false;
                }

                let empty_polys = Vec::new();
                let empty_ctx = std::collections::BTreeMap::new();
                let empty_meps = Vec::new();

                let scene = if let Some(res) = &self.result {
                    ViewportScene {
                        grid: Some(res.grid),
                        original_polygons: &res.original_polygons,
                        context_layers: self
                            .clip
                            .as_ref()
                            .map(|c| &c.context_layers)
                            .unwrap_or(&empty_ctx),
                        optimized_polygons: &res.optimized_polygons,
                        nominal_contour: if self.show_before {
                            &res.nominal_contour_before
                        } else {
                            &res.nominal_contour_after
                        },
                        outer_contour: &res.outer_contour_after,
                        inner_contour: &res.inner_contour_after,
                        segmentation: Some(&res.segmentation),
                        meps: if self.show_before {
                            &res.meps_before
                        } else {
                            &res.meps_after
                        },
                        aerial_tex: self.aerial_tex.as_ref(),
                        cont_mask_tex: self.cont_mask_tex.as_ref(),
                        show_before: self.show_before,
                        wipe_fraction: self.wipe_fraction,
                    }
                } else if let Some(clip) = &self.clip {
                    ViewportScene {
                        grid: None,
                        original_polygons: &clip.target_polygons,
                        context_layers: &clip.context_layers,
                        optimized_polygons: &empty_polys,
                        nominal_contour: &empty_polys,
                        outer_contour: &empty_polys,
                        inner_contour: &empty_polys,
                        segmentation: self.preview_seg.as_ref(),
                        meps: &empty_meps,
                        aerial_tex: None,
                        cont_mask_tex: None,
                        show_before: false,
                        wipe_fraction: 1.0,
                    }
                } else {
                    ViewportScene {
                        grid: None,
                        original_polygons: &empty_polys,
                        context_layers: &empty_ctx,
                        optimized_polygons: &empty_polys,
                        nominal_contour: &empty_polys,
                        outer_contour: &empty_polys,
                        inner_contour: &empty_polys,
                        segmentation: None,
                        meps: &empty_meps,
                        aerial_tex: None,
                        cont_mask_tex: None,
                        show_before: false,
                        wipe_fraction: 1.0,
                    }
                };

                let out = render_viewport(
                    ui,
                    &mut self.camera,
                    &self.visibility,
                    self.selected_marker,
                    &scene,
                    &mut self.ruler,
                );
                self.cursor_nm = out.cursor_nm;
                if let Some(m) = out.clicked_marker {
                    self.selected_marker = m;
                    match m {
                        SelectedMarker::Mep(_) => self.right_tab = RightTab::Meps,
                        SelectedMarker::SegPoint(_) => self.right_tab = RightTab::SegPoints,
                        SelectedMarker::None => {}
                    }
                }
                if out.fit_requested {
                    self.needs_fit = true;
                }
            });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    fn wait_for_solver(app: &mut NanoOpcApp, ctx: &egui::Context) {
        let deadline = Instant::now() + Duration::from_secs(10);
        while app.solver_task.is_some() {
            assert!(Instant::now() < deadline, "solver task did not finish");
            app.poll_worker(ctx);
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn switching_layout_drops_the_previous_solve() {
        let layouts =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/layouts/canonical");
        let mut app = NanoOpcApp::new(Some(layouts.join("l_corner.oas")));
        app.solver_kind = SolverKind::RuleOpc;
        app.optical_params = OpticalParams::gaussian_teaching();
        let ctx = egui::Context::default();

        app.start_solver(&ctx);
        assert!(app.solver_task.is_some());
        app.load_file(&layouts.join("t_junction.oas"));
        assert!(app.clip.is_some());
        assert!(!app.solver_task.as_ref().unwrap().can_cancel());
        let loaded_message = app.status_msg.clone();

        // Whether the old solve is still computing or its result is already queued,
        // polling it after the switch must leave the new clip untouched.
        wait_for_solver(&mut app, &ctx);
        assert!(app.result.is_none());
        assert!(app.live_history.is_empty());
        assert_eq!(app.progress_frac, 0.0);
        assert_eq!(app.status_msg, loaded_message);
    }

    #[test]
    fn headless_egui_app_loads_oasis_solves_and_renders_frame() {
        let mut app = NanoOpcApp::new(None);
        assert!(app.clip.is_some());
        assert!(app.preview_seg.is_some());

        app.solver_config.pixel_nm = 8.0;
        app.solver_config.max_iters = 10;
        let ctx = egui::Context::default();
        app.start_solver(&ctx);
        wait_for_solver(&mut app, &ctx);

        assert!(app.result.as_ref().unwrap().improved);
        assert!(app.aerial_tex.is_some());
        assert!(app.cont_mask_tex.is_some());

        // Execute a real headless egui frame across all panels & viewport
        let raw_input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(1440.0, 900.0),
            )),
            ..Default::default()
        };
        let mut frame_rendered = false;
        let _ = ctx.run(raw_input, |c| {
            // Render all three right-panel tabs cleanly
            egui::CentralPanel::default().show(c, |ui| {
                app.render_left_panel(ui, c);
                app.render_right_panel(ui);
                frame_rendered = true;
            });
        });
        assert!(frame_rendered);
    }
}
