use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use layouttk::geometry::{self, BooleanOp};
use layouttk::hierarchy::{DEFAULT_EXPANSION_LIMIT, element_outline};
use layouttk::{Element, Format, Interval, Layer, LayerName, Layout, Point};
use serde::{Deserialize, Serialize};

use crate::error::{NanoOpcError, Result};
use crate::geometry::PolygonNm;
use crate::raster::{GridSpec, trace_closed_contours};

// A GDSII XY record has a 16-bit length and repeats the first vertex.
const GDSII_MAX_POLYGON_POINTS: usize = 8190;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct LayerSpec {
    pub number: u32,
    pub datatype: u32,
}

impl LayerSpec {
    pub const fn new(number: u32, datatype: u32) -> Self {
        Self { number, datatype }
    }

    pub fn to_layouttk(self) -> Layer {
        Layer {
            number: self.number,
            datatype: self.datatype,
        }
    }

    pub fn from_layouttk(layer: Layer) -> Self {
        Self {
            number: layer.number,
            datatype: layer.datatype,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BoundsNm {
    pub min_x: f64,
    pub min_y: f64,
    pub max_x: f64,
    pub max_y: f64,
}

impl BoundsNm {
    pub fn width(&self) -> f64 {
        (self.max_x - self.min_x).max(0.0)
    }

    pub fn height(&self) -> f64 {
        (self.max_y - self.min_y).max(0.0)
    }

    pub fn expand(&self, margin_nm: f64) -> Self {
        Self {
            min_x: self.min_x - margin_nm,
            min_y: self.min_y - margin_nm,
            max_x: self.max_x + margin_nm,
            max_y: self.max_y + margin_nm,
        }
    }

    pub fn from_polygons(polygons: &[PolygonNm]) -> Option<Self> {
        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        let mut any = false;
        for poly in polygons {
            for &(x, y) in &poly.points {
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x);
                max_y = max_y.max(y);
                any = true;
            }
        }
        if any {
            Some(Self {
                min_x,
                min_y,
                max_x,
                max_y,
            })
        } else {
            None
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayoutInventory {
    pub path: String,
    pub format: String,
    pub library_name: String,
    pub dbu_nm: f64,
    pub dbu_meters: f64,
    pub cell_count: usize,
    pub cells: Vec<String>,
    pub top_cells: Vec<String>,
    pub layers: Vec<LayerSpec>,
    pub bounds_by_layer_nm: BTreeMap<String, BoundsNm>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoadedLayoutClip {
    pub source_path: Option<String>,
    pub top_cell: String,
    pub target_layer: LayerSpec,
    pub dbu_nm: f64,
    pub dbu_meters: f64,
    pub target_polygons: Vec<PolygonNm>,
    pub context_layers: BTreeMap<String, Vec<PolygonNm>>,
    pub roi_nm: BoundsNm,
}

#[derive(Debug, Serialize)]
pub struct ReviewLayer {
    pub layer: LayerSpec,
    pub name: Option<String>,
    pub polygons: Vec<PolygonNm>,
}

#[derive(Debug, Serialize)]
pub struct LayoutReview {
    pub cell: String,
    pub cells: Vec<String>,
    pub top_cells: Vec<String>,
    pub dbu_nm: f64,
    pub layers: Vec<ReviewLayer>,
}

/// Read the placed geometry of one cell for a read-only layout viewer.
pub fn read_layout_review(path: impl AsRef<Path>, cell: Option<&str>) -> Result<LayoutReview> {
    let layout = layouttk::read(path, None)?;
    let summary = layout.summary();
    let cells: Vec<_> = layout.cells.iter().map(|cell| cell.name.clone()).collect();
    let cell = cell
        .or_else(|| summary.top_cells.first().map(String::as_str))
        .or_else(|| cells.first().map(String::as_str))
        .ok_or_else(|| NanoOpcError::InvalidGeometry("layout contains no cells".into()))?
        .to_owned();
    if !cells.contains(&cell) {
        return Err(NanoOpcError::InvalidParameter(format!(
            "cell '{cell}' not found in layout"
        )));
    }

    let mut layers = Vec::new();
    for raw_layer in summary.layers {
        let layer = LayerSpec::from_layouttk(raw_layer);
        let polygons = extract_layer_polygons_nm(&layout, &cell, layer, None)?;
        if !polygons.is_empty() {
            let name = layout.layer_names.iter().find(|name| {
                interval_contains(name.layers, layer.number)
                    && interval_contains(name.datatypes, layer.datatype)
            });
            layers.push(ReviewLayer {
                layer,
                name: name.map(|name| name.name.clone()),
                polygons,
            });
        }
    }
    Ok(LayoutReview {
        cell,
        cells,
        top_cells: summary.top_cells,
        dbu_nm: summary.dbu_meters * 1e9,
        layers,
    })
}

/// Inspect an OASIS or GDSII layout file and report its cells, layers, DBU, and layer bounds.
pub fn inspect_layout_file(path: impl AsRef<Path>) -> Result<LayoutInventory> {
    let path_ref = path.as_ref();
    let format = Format::from_path(path_ref)
        .map(|f| match f {
            Format::Gdsii => "gds".to_string(),
            Format::Oasis => "oasis".to_string(),
        })
        .unwrap_or_else(|_| "unknown".to_string());
    let layout = layouttk::read(path_ref, None)?;
    let summary = layout.summary();
    let dbu_nm = summary.dbu_meters * 1e9;
    let cells: Vec<String> = layout.cells.iter().map(|c| c.name.clone()).collect();
    let layers: Vec<LayerSpec> = summary
        .layers
        .iter()
        .copied()
        .map(LayerSpec::from_layouttk)
        .collect();

    let mut bounds_by_layer_nm = BTreeMap::new();
    if let Some(root) = summary.top_cells.first().or_else(|| cells.first()) {
        for &layer in &layers {
            if let Ok(polys) = extract_layer_polygons_nm(&layout, root, layer, None)
                && let Some(bounds) = BoundsNm::from_polygons(&polys)
            {
                bounds_by_layer_nm.insert(format!("{}/{}", layer.number, layer.datatype), bounds);
            }
        }
    }

    Ok(LayoutInventory {
        path: path_ref.display().to_string(),
        format,
        library_name: summary.name,
        dbu_nm,
        dbu_meters: summary.dbu_meters,
        cell_count: summary.cell_count,
        cells,
        top_cells: summary.top_cells,
        layers,
        bounds_by_layer_nm,
    })
}

/// Extract placed polygons on a given layer from a `layouttk::Layout` in nanometre coordinates,
/// optionally clipping to an ROI using exact integer-DBU polygon boolean intersection.
pub fn extract_layer_polygons_nm(
    layout: &Layout,
    top_cell: &str,
    layer: LayerSpec,
    roi_nm: Option<BoundsNm>,
) -> Result<Vec<PolygonNm>> {
    extract_placed_layer(layout, top_cell, layer, roi_nm, DEFAULT_EXPANSION_LIMIT)
}

fn extract_placed_layer(
    layout: &Layout,
    top_cell: &str,
    layer: LayerSpec,
    roi_nm: Option<BoundsNm>,
    expansion_limit: usize,
) -> Result<Vec<PolygonNm>> {
    let dbu_nm = layout.dbu_meters * 1e9;
    let elements =
        layout.placed_shapes(top_cell, None, Some(layer.to_layouttk()), expansion_limit)?;

    let mut rings: Vec<Vec<Point>> = Vec::new();
    for elem in &elements {
        if let Ok(outline) = element_outline(elem, 0.25)
            && outline.len() >= 3
            && let Ok(norm) = geometry::normalize_ring(outline)
        {
            rings.extend(norm);
        }
    }
    if rings.is_empty() {
        return Ok(Vec::new());
    }

    // Union overlapping shapes into clean normalized rings on the integer DBU grid.
    let mut region = geometry::boolean(&rings, &[], BooleanOp::Union)?;

    if let Some(roi) = roi_nm {
        let min_x = (roi.min_x / dbu_nm).floor() as i64;
        let min_y = (roi.min_y / dbu_nm).floor() as i64;
        let max_x = (roi.max_x / dbu_nm).ceil() as i64;
        let max_y = (roi.max_y / dbu_nm).ceil() as i64;
        if max_x <= min_x || max_y <= min_y {
            return Err(NanoOpcError::InvalidParameter(
                "ROI must have strictly positive width and height".into(),
            ));
        }
        let clip_ring = vec![
            Point { x: min_x, y: min_y },
            Point { x: max_x, y: min_y },
            Point { x: max_x, y: max_y },
            Point { x: min_x, y: max_y },
        ];
        region = geometry::boolean(&region, &[clip_ring], BooleanOp::Intersection)?;
    }

    // Fracture rings containing holes into independent simple polygons when necessary.
    let fractured = geometry::fracture(&region, usize::MAX)?;
    Ok(fractured
        .into_iter()
        .map(|ring| PolygonNm::from_dbu_face(ring, dbu_nm))
        .collect())
}

/// Geometry and output hierarchy for a tiled run on one selected root cell.
pub struct TiledLayout {
    layout: Layout,
    root: String,
    layer: LayerSpec,
    pub polygons: Vec<PolygonNm>,
}

impl TiledLayout {
    pub fn read(path: impl AsRef<Path>, cell: Option<&str>, layer: LayerSpec) -> Result<Self> {
        let source = layouttk::read(path, None)?;
        let summary = source.summary();
        let root = cell
            .or_else(|| summary.top_cells.first().map(String::as_str))
            .or_else(|| source.cells.first().map(|cell| cell.name.as_str()))
            .ok_or_else(|| NanoOpcError::InvalidGeometry("layout contains no cells".into()))?
            .to_owned();
        let layout = source.extract_cells(std::slice::from_ref(&root))?;
        let polygons = extract_placed_layer(&layout, &root, layer, None, usize::MAX)?;
        Ok(Self {
            layout,
            root,
            layer,
            polygons,
        })
    }

    pub fn dbu_nm(&self) -> f64 {
        self.layout.dbu_meters * 1e9
    }

    pub fn root(&self) -> &str {
        &self.root
    }

    /// Replace the selected material layer. Other layers retain their cell hierarchy.
    pub fn write_mask(mut self, path: impl AsRef<Path>, mask: &[PolygonNm]) -> Result<()> {
        let layer = self.layer.to_layouttk();
        for cell in &mut self.layout.cells {
            cell.elements.retain(|element| {
                let material = match element.unadorned() {
                    Element::Repeated { element, .. } => element.unadorned(),
                    element => element,
                };
                material.layer() != Some(layer) || matches!(material, Element::Text { .. })
            });
        }
        add_polygons(&mut self.layout, &self.root, self.layer, mask)?;
        let path = path.as_ref();
        layouttk::check_write(&self.layout, Format::from_path(path)?)?;
        layouttk::write(&self.layout, path)?;
        Ok(())
    }
}

/// Load a target layer (and optional context layers) from an OASIS or GDSII file.
pub fn load_layout_clip(
    path: impl AsRef<Path>,
    top_cell: Option<&str>,
    target_layer: LayerSpec,
    roi_nm: Option<BoundsNm>,
    include_context: bool,
) -> Result<LoadedLayoutClip> {
    let path_ref = path.as_ref();
    let layout = layouttk::read(path_ref, None)?;
    let summary = layout.summary();
    let dbu_nm = summary.dbu_meters * 1e9;

    let resolved_top = match top_cell {
        Some(name) => {
            if !layout.cells.iter().any(|c| c.name == name) {
                return Err(NanoOpcError::InvalidParameter(format!(
                    "top cell '{name}' not found in layout"
                )));
            }
            name.to_string()
        }
        None => summary
            .top_cells
            .first()
            .or_else(|| layout.cells.first().map(|c| &c.name))
            .cloned()
            .ok_or_else(|| NanoOpcError::InvalidGeometry("layout contains no cells".into()))?,
    };

    let target_polygons = extract_layer_polygons_nm(&layout, &resolved_top, target_layer, roi_nm)?;
    if target_polygons.is_empty() {
        return Err(NanoOpcError::InvalidGeometry(format!(
            "no geometry found on layer {}/{} in cell '{}'",
            target_layer.number, target_layer.datatype, resolved_top
        )));
    }

    let resolved_roi = roi_nm
        .or_else(|| BoundsNm::from_polygons(&target_polygons))
        .ok_or_else(|| NanoOpcError::InvalidGeometry("empty target bounds".into()))?;

    let mut context_layers = BTreeMap::new();
    if include_context {
        let context_roi = Some(resolved_roi.expand(200.0));
        for &layer in &summary.layers {
            let spec = LayerSpec::from_layouttk(layer);
            if spec == target_layer {
                continue;
            }
            if let Ok(polys) = extract_layer_polygons_nm(&layout, &resolved_top, spec, context_roi)
                && !polys.is_empty()
            {
                context_layers.insert(format!("{}/{}", spec.number, spec.datatype), polys);
            }
        }
    }

    Ok(LoadedLayoutClip {
        source_path: Some(path_ref.display().to_string()),
        top_cell: resolved_top,
        target_layer,
        dbu_nm,
        dbu_meters: summary.dbu_meters,
        target_polygons,
        context_layers,
        roi_nm: resolved_roi,
    })
}

fn polygon_nm_to_dbu_ring(poly: &PolygonNm, dbu_nm: f64) -> Option<Vec<Point>> {
    let mut points: Vec<Point> = poly
        .points
        .iter()
        .map(|&(x, y)| Point {
            x: (x / dbu_nm).round() as i64,
            y: (y / dbu_nm).round() as i64,
        })
        .collect();
    points.dedup();
    if points.len() >= 2 && points.first() == points.last() {
        points.pop();
    }
    if points.len() < 3 {
        return None;
    }
    Some(points)
}

fn contour_faces(
    field: &[f64],
    grid: &GridSpec,
    threshold: f64,
    dbu_nm: f64,
    max_points: usize,
) -> Result<Vec<Vec<Point>>> {
    let rings: Vec<_> = trace_closed_contours(field, grid, threshold)
        .iter()
        .filter_map(|polygon| polygon_nm_to_dbu_ring(polygon, dbu_nm))
        .collect();
    if rings.is_empty() {
        return Ok(Vec::new());
    }
    Ok(geometry::fracture(&rings, max_points)?)
}

/// Vectorize a raster mask on the layout grid while preserving interior holes.
pub fn mask_polygons_nm(field: &[f64], grid: &GridSpec, dbu_nm: f64) -> Result<Vec<PolygonNm>> {
    if !dbu_nm.is_finite() || dbu_nm <= 0.0 {
        return Err(NanoOpcError::InvalidParameter(
            "mask export DBU must be positive and finite".into(),
        ));
    }
    if grid.nx.checked_mul(grid.ny) != Some(field.len()) {
        return Err(NanoOpcError::InvalidParameter(
            "mask must match the simulation grid".into(),
        ));
    }
    Ok(
        contour_faces(field, grid, 0.5, dbu_nm, GDSII_MAX_POLYGON_POINTS)?
            .into_iter()
            .map(|ring| PolygonNm::from_dbu_face(ring, dbu_nm))
            .collect(),
    )
}

fn polygon_nm_to_element(poly: &PolygonNm, layer: LayerSpec, dbu_nm: f64) -> Option<Element> {
    polygon_nm_to_dbu_ring(poly, dbu_nm).map(|points| Element::Polygon {
        layer: layer.to_layouttk(),
        points,
    })
}

fn marker_diamond_element(
    x_nm: f64,
    y_nm: f64,
    half_size_nm: f64,
    layer: LayerSpec,
    dbu_nm: f64,
) -> Element {
    let cx = (x_nm / dbu_nm).round() as i64;
    let cy = (y_nm / dbu_nm).round() as i64;
    let r = (half_size_nm / dbu_nm).round().max(1.0) as i64;
    Element::Polygon {
        layer: layer.to_layouttk(),
        points: vec![
            Point { x: cx, y: cy - r },
            Point { x: cx + r, y: cy },
            Point { x: cx, y: cy + r },
            Point { x: cx - r, y: cy },
        ],
    }
}

/// Layer map for exporting rich comparison OASIS/GDSII files containing original, optimized mask,
/// segmentation points, model evaluation points, nominal contour, and process-window contours.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ComparisonLayerMap {
    pub original: LayerSpec,
    pub optimized_mask: LayerSpec,
    pub nominal_contour: LayerSpec,
    pub outer_contour: LayerSpec,
    pub inner_contour: LayerSpec,
    pub segmentation_points: LayerSpec,
    pub model_eval_points: LayerSpec,
}

impl Default for ComparisonLayerMap {
    fn default() -> Self {
        Self {
            original: LayerSpec::new(1, 0),
            optimized_mask: LayerSpec::new(2, 0),
            nominal_contour: LayerSpec::new(10, 0),
            outer_contour: LayerSpec::new(11, 0),
            inner_contour: LayerSpec::new(12, 0),
            segmentation_points: LayerSpec::new(20, 0),
            model_eval_points: LayerSpec::new(21, 0),
        }
    }
}

/// Write a standalone OASIS or GDSII layout containing a single cell with the provided polygons.
pub fn write_polygons_layout(
    path: impl AsRef<Path>,
    cell_name: &str,
    layer: LayerSpec,
    polygons: &[PolygonNm],
    dbu_nm: f64,
) -> Result<()> {
    let mut layout = Layout::new(cell_name, dbu_nm * 1e-9)?;
    layout.add_cell(cell_name)?;
    for poly in polygons {
        if let Some(elem) = polygon_nm_to_element(poly, layer, dbu_nm) {
            layout.add_element(cell_name, elem)?;
        }
    }
    layouttk::write(&layout, path)?;
    Ok(())
}

/// Write a full comparison OASIS/GDSII file combining original target, optimized mask,
/// simulated contours, segmentation point markers, and model evaluation point markers.
#[allow(clippy::too_many_arguments)]
pub fn export_comparison_layout(
    path: impl AsRef<Path>,
    cell_name: &str,
    dbu_nm: f64,
    layer_map: ComparisonLayerMap,
    original: &[PolygonNm],
    optimized_mask: &[PolygonNm],
    nominal_contour: &[PolygonNm],
    outer_contour: &[PolygonNm],
    inner_contour: &[PolygonNm],
    segmentation_points: &[(f64, f64)],
    model_eval_points: &[(f64, f64)],
) -> Result<()> {
    let mut layout = Layout::new(cell_name, dbu_nm * 1e-9)?;
    layout.add_cell(cell_name)?;

    for (polys, layer) in [
        (original, layer_map.original),
        (optimized_mask, layer_map.optimized_mask),
        (nominal_contour, layer_map.nominal_contour),
        (outer_contour, layer_map.outer_contour),
        (inner_contour, layer_map.inner_contour),
    ] {
        for poly in polys {
            if let Some(elem) = polygon_nm_to_element(poly, layer, dbu_nm) {
                layout.add_element(cell_name, elem)?;
            }
        }
    }

    let marker_r = (3.0 * dbu_nm).max(3.0);
    for &(x, y) in segmentation_points {
        layout.add_element(
            cell_name,
            marker_diamond_element(x, y, marker_r, layer_map.segmentation_points, dbu_nm),
        )?;
    }
    for &(x, y) in model_eval_points {
        layout.add_element(
            cell_name,
            marker_diamond_element(x, y, marker_r * 0.8, layer_map.model_eval_points, dbu_nm),
        )?;
    }

    layouttk::write(&layout, path)?;
    Ok(())
}

/// Simulated nominal-corner aerial fields for the uncorrected and corrected masks.
pub struct PrintedContourComparison<'a> {
    pub grid: GridSpec,
    pub threshold: f64,
    pub target: &'a [PolygonNm],
    pub aerial_before: &'a [f64],
    pub aerial_after: &'a [f64],
}

/// Aerial fields and settings needed to write nominal printed contours.
pub struct PrintedContourFields<'a> {
    pub grid: GridSpec,
    pub threshold: f64,
    pub aerial_before: &'a [f64],
    pub aerial_after: &'a [f64],
}

impl PrintedContourFields<'_> {
    fn add_layers(
        &self,
        layout: &mut Layout,
        cell: &str,
        format: Format,
        before: LayerSpec,
        after: LayerSpec,
    ) -> Result<()> {
        let dbu_nm = layout.dbu_meters * 1e9;
        if !dbu_nm.is_finite()
            || dbu_nm <= 0.0
            || !self.threshold.is_finite()
            || self.threshold <= 0.0
        {
            return Err(NanoOpcError::InvalidParameter(
                "contour export DBU and intensity threshold must be positive and finite".into(),
            ));
        }
        let pixels = self.grid.nx.checked_mul(self.grid.ny);
        if pixels != Some(self.aerial_before.len()) || pixels != Some(self.aerial_after.len()) {
            return Err(NanoOpcError::InvalidParameter(
                "aerial fields must match the simulation grid".into(),
            ));
        }
        let max_points = match format {
            Format::Gdsii => GDSII_MAX_POLYGON_POINTS,
            Format::Oasis => usize::MAX,
        };

        for (field, layer) in [(self.aerial_before, before), (self.aerial_after, after)] {
            for points in contour_faces(field, &self.grid, self.threshold, dbu_nm, max_points)? {
                layout.add_element(
                    cell,
                    Element::Polygon {
                        layer: layer.to_layouttk(),
                        points,
                    },
                )?;
            }
        }
        Ok(())
    }
}

/// Export the target (1/0), before (9/0) and after (10/0) in the simulation's layout coordinates.
/// The fields are contoured without simplification. Hole winding is preserved until the
/// filled regions are fractured into polygons that OASIS and GDSII can encode.
pub fn export_printed_contour_layout(
    path: impl AsRef<Path>,
    dbu_nm: f64,
    comparison: PrintedContourComparison<'_>,
) -> Result<()> {
    let path = path.as_ref();
    let format = Format::from_path(path)?;
    const CELL: &str = "NANOOPC_PRINTED_CONTOURS";
    let mut layout = Layout::new(CELL, dbu_nm * 1e-9)?;
    layout.add_cell(CELL)?;
    for poly in comparison.target {
        if let Some(element) = polygon_nm_to_element(poly, LayerSpec::new(1, 0), dbu_nm) {
            layout.add_element(CELL, element)?;
        }
    }
    let fields = PrintedContourFields {
        grid: comparison.grid,
        threshold: comparison.threshold,
        aerial_before: comparison.aerial_before,
        aerial_after: comparison.aerial_after,
    };
    fields.add_layers(
        &mut layout,
        CELL,
        format,
        LayerSpec::new(9, 0),
        LayerSpec::new(10, 0),
    )?;
    layouttk::write(&layout, path)?;
    Ok(())
}

/// Export a replacement layout that preserves non-target layers from the source OASIS/GDSII file
/// and replaces the ROI portion of the target layer with the optimized mask polygons.
pub fn export_replacement_layout(
    source_path: impl AsRef<Path>,
    output_path: impl AsRef<Path>,
    top_cell: &str,
    target_layer: LayerSpec,
    roi_nm: BoundsNm,
    optimized_mask: &[PolygonNm],
) -> Result<()> {
    let output_path = output_path.as_ref();
    let format = Format::from_path(output_path)?;
    let mut out =
        build_replacement_layout(source_path.as_ref(), top_cell, target_layer, roi_nm)?.layout;
    add_polygons(&mut out, top_cell, target_layer, optimized_mask)?;
    layouttk::check_write(&out, format)?;
    layouttk::write(&out, output_path)?;
    Ok(())
}

/// Data to overlay on the corrected mask, in the same layout coordinates.
pub struct OpcReview<'a> {
    pub contours: PrintedContourFields<'a>,
    pub target: &'a [PolygonNm],
    pub segmentation_points: &'a [(f64, f64)],
    pub model_evaluation_points: &'a [(f64, f64)],
    pub sraf_layers: &'a [LayerSpec],
    pub srif_layers: &'a [LayerSpec],
}

/// The layer pairs in an OPC review file. Assist features retain their source layers.
#[derive(Serialize)]
pub struct OpcReviewLayers {
    pub original_target: LayerSpec,
    pub original_sraf: Vec<LayerSpec>,
    pub original_srif: Vec<LayerSpec>,
    pub optimized_mask: LayerSpec,
    pub segmentation_points: Option<LayerSpec>,
    pub model_evaluation_points: Option<LayerSpec>,
    pub contour_before: LayerSpec,
    pub contour_after: LayerSpec,
}

/// Export the mask and nominal printed contours in the same top cell.
pub fn export_mask_with_printed_contours(
    output_path: impl AsRef<Path>,
    top_cell: &str,
    mask_layer: LayerSpec,
    optimized_mask: &[PolygonNm],
    dbu_nm: f64,
    source: Option<(&Path, BoundsNm)>,
    contours: PrintedContourFields<'_>,
) -> Result<u32> {
    write_mask_review(
        output_path.as_ref(),
        top_cell,
        mask_layer,
        optimized_mask,
        dbu_nm,
        source,
        &contours,
        None,
    )
    .map(|layers| layers.contour_before.number)
}

/// Export the mask, original geometry, metrology markers, and nominal contours together.
/// Explicit assist layer assignments override names found in the source OASIS file.
pub fn export_opc_review_layout(
    output_path: impl AsRef<Path>,
    top_cell: &str,
    mask_layer: LayerSpec,
    optimized_mask: &[PolygonNm],
    dbu_nm: f64,
    source: Option<(&Path, BoundsNm)>,
    review: OpcReview<'_>,
) -> Result<OpcReviewLayers> {
    write_mask_review(
        output_path.as_ref(),
        top_cell,
        mask_layer,
        optimized_mask,
        dbu_nm,
        source,
        &review.contours,
        Some(&review),
    )
}

struct ReplacementLayout {
    layout: Layout,
    source_layers: Vec<Layer>,
    source_names: Vec<LayerName>,
    original_target: Vec<PolygonNm>,
}

#[allow(clippy::too_many_arguments)]
fn write_mask_review(
    output_path: &Path,
    top_cell: &str,
    mask_layer: LayerSpec,
    optimized_mask: &[PolygonNm],
    dbu_nm: f64,
    source: Option<(&Path, BoundsNm)>,
    contours: &PrintedContourFields<'_>,
    review: Option<&OpcReview<'_>>,
) -> Result<OpcReviewLayers> {
    let format = Format::from_path(output_path)?;
    let ReplacementLayout {
        layout: mut out,
        source_layers,
        source_names,
        original_target,
    } = match source {
        Some((path, roi_nm)) => build_replacement_layout(path, top_cell, mask_layer, roi_nm)?,
        None => {
            let mut layout = Layout::new(top_cell, dbu_nm * 1e-9)?;
            layout.add_cell(top_cell)?;
            ReplacementLayout {
                layout,
                source_layers: Vec::new(),
                source_names: Vec::new(),
                original_target: Vec::new(),
            }
        }
    };
    let occupied: BTreeSet<_> = source_layers
        .into_iter()
        .map(|layer| layer.number)
        .collect();
    let layer = (900..=32767)
        .find(|number| *number != mask_layer.number && !occupied.contains(number))
        .ok_or_else(|| {
            NanoOpcError::InvalidParameter("no free layer number for OPC review".into())
        })?;

    let mut layers = OpcReviewLayers {
        original_target: LayerSpec::new(layer, 2),
        original_sraf: Vec::new(),
        original_srif: Vec::new(),
        optimized_mask: mask_layer,
        segmentation_points: None,
        model_evaluation_points: None,
        contour_before: LayerSpec::new(layer, 0),
        contour_after: LayerSpec::new(layer, 1),
    };
    let dbu_nm = out.dbu_meters * 1e9;
    if let Some(review) = review {
        let copied_layers: Vec<_> = out
            .summary()
            .layers
            .into_iter()
            .map(LayerSpec::from_layouttk)
            .filter(|layer| *layer != mask_layer)
            .collect();
        (layers.original_sraf, layers.original_srif) = assist_layers(
            &copied_layers,
            &source_names,
            review.sraf_layers,
            review.srif_layers,
        )?;
        let target = if source.is_some() {
            &original_target
        } else {
            review.target
        };
        add_polygons(&mut out, top_cell, layers.original_target, target)?;

        let marker_size = (3.0 * dbu_nm).max(3.0);
        for (points, datatype, size, role) in [
            (
                review.segmentation_points,
                3,
                marker_size,
                &mut layers.segmentation_points,
            ),
            (
                review.model_evaluation_points,
                4,
                marker_size * 0.8,
                &mut layers.model_evaluation_points,
            ),
        ] {
            if points.is_empty() {
                continue;
            }
            let layer = LayerSpec::new(layer, datatype);
            *role = Some(layer);
            for &(x, y) in points {
                out.add_element(top_cell, marker_diamond_element(x, y, size, layer, dbu_nm))?;
            }
        }
        if matches!(format, Format::Oasis) {
            name_review_layers(&mut out, &layers);
        }
    }
    add_polygons(&mut out, top_cell, mask_layer, optimized_mask)?;
    contours.add_layers(
        &mut out,
        top_cell,
        format,
        layers.contour_before,
        layers.contour_after,
    )?;
    layouttk::check_write(&out, format)?;
    layouttk::write(&out, output_path)?;
    Ok(layers)
}

fn interval_contains(interval: Interval, value: u32) -> bool {
    match interval {
        Interval::All => true,
        Interval::AtMost(max) => value <= max,
        Interval::AtLeast(min) => value >= min,
        Interval::Exactly(exact) => value == exact,
        Interval::Range(min, max) => (min..=max).contains(&value),
    }
}

fn assist_layers(
    copied_layers: &[LayerSpec],
    names: &[LayerName],
    explicit_sraf: &[LayerSpec],
    explicit_srif: &[LayerSpec],
) -> Result<(Vec<LayerSpec>, Vec<LayerSpec>)> {
    for layer in explicit_sraf.iter().chain(explicit_srif) {
        if !copied_layers.contains(layer) {
            return Err(NanoOpcError::InvalidParameter(format!(
                "assist layer {}/{} must contain source polygons on a non-target layer of the selected cell",
                layer.number, layer.datatype
            )));
        }
    }

    let mut sraf = Vec::new();
    let mut srif = Vec::new();
    for &layer in copied_layers {
        let has_name = |role: &str| {
            names.iter().any(|entry| {
                !entry.text
                    && interval_contains(entry.layers, layer.number)
                    && interval_contains(entry.datatypes, layer.datatype)
                    && entry
                        .name
                        .split(|c: char| !c.is_ascii_alphanumeric())
                        .any(|token| token.eq_ignore_ascii_case(role))
            })
        };
        let is_explicit = explicit_sraf.contains(&layer) || explicit_srif.contains(&layer);
        let is_sraf = explicit_sraf.contains(&layer) || (!is_explicit && has_name("SRAF"));
        let is_srif = explicit_srif.contains(&layer) || (!is_explicit && has_name("SRIF"));
        match (is_sraf, is_srif) {
            (true, false) => sraf.push(layer),
            (false, true) => srif.push(layer),
            (true, true) => {
                return Err(NanoOpcError::InvalidParameter(format!(
                    "ambiguous SRAF/SRIF assignment for layer {}/{}",
                    layer.number, layer.datatype
                )));
            }
            _ => {}
        }
    }
    Ok((sraf, srif))
}

fn name_review_layers(layout: &mut Layout, layers: &OpcReviewLayers) {
    let mut add = |layer: LayerSpec, name: &str| {
        layout.layer_names.push(LayerName {
            name: name.into(),
            text: false,
            layers: Interval::Exactly(layer.number),
            datatypes: Interval::Exactly(layer.datatype),
            properties: Vec::new(),
        });
    };
    add(layers.original_target, "TARGET_ORIGINAL");
    add(layers.optimized_mask, "OPC_MASK");
    add(layers.contour_before, "CONTOUR_BEFORE_OPC");
    add(layers.contour_after, "CONTOUR_AFTER_OPC");
    for &layer in &layers.original_sraf {
        add(layer, "SRAF_ORIGINAL");
    }
    for &layer in &layers.original_srif {
        add(layer, "SRIF_ORIGINAL");
    }
    if let Some(layer) = layers.segmentation_points {
        add(layer, "SEGMENTATION_POINTS");
    }
    if let Some(layer) = layers.model_evaluation_points {
        add(layer, "MODEL_EVALUATION_POINTS");
    }
}

fn build_replacement_layout(
    source_path: &Path,
    top_cell: &str,
    target_layer: LayerSpec,
    roi_nm: BoundsNm,
) -> Result<ReplacementLayout> {
    let source = layouttk::read(source_path, None)?;
    let dbu_nm = source.dbu_meters * 1e9;
    let summary = source.summary();

    let mut out = Layout::new(&source.name, source.dbu_meters)?;
    out.add_cell(top_cell)?;

    // Copy non-target geometry placed in top_cell (cleanly skipping GDS-only text if writing OASIS).
    for &layer in &summary.layers {
        let spec = LayerSpec::from_layouttk(layer);
        if spec == target_layer {
            continue;
        }
        let polys = extract_layer_polygons_nm(&source, top_cell, spec, None)?;
        for poly in &polys {
            if let Some(elem) = polygon_nm_to_element(poly, spec, dbu_nm) {
                out.add_element(top_cell, elem)?;
            }
        }
    }

    // Preserve target layer outside ROI via exact boolean difference.
    let all_target = extract_layer_polygons_nm(&source, top_cell, target_layer, None)?;
    let to_ring = |p: &PolygonNm| -> Vec<Point> {
        p.points
            .iter()
            .map(|&(x, y)| Point {
                x: (x / dbu_nm).round() as i64,
                y: (y / dbu_nm).round() as i64,
            })
            .collect()
    };
    let all_rings: Vec<Vec<Point>> = all_target.iter().map(to_ring).collect();
    let roi_ring = vec![
        Point {
            x: (roi_nm.min_x / dbu_nm).floor() as i64,
            y: (roi_nm.min_y / dbu_nm).floor() as i64,
        },
        Point {
            x: (roi_nm.max_x / dbu_nm).ceil() as i64,
            y: (roi_nm.min_y / dbu_nm).floor() as i64,
        },
        Point {
            x: (roi_nm.max_x / dbu_nm).ceil() as i64,
            y: (roi_nm.max_y / dbu_nm).ceil() as i64,
        },
        Point {
            x: (roi_nm.min_x / dbu_nm).floor() as i64,
            y: (roi_nm.max_y / dbu_nm).ceil() as i64,
        },
    ];
    let outside = geometry::boolean(&all_rings, &[roi_ring], BooleanOp::Difference)?;
    let outside_frac = geometry::fracture(&outside, usize::MAX)?;
    for ring in outside_frac {
        if ring.len() >= 3 {
            out.add_element(
                top_cell,
                Element::Polygon {
                    layer: target_layer.to_layouttk(),
                    points: ring,
                },
            )?;
        }
    }

    Ok(ReplacementLayout {
        layout: out,
        source_layers: summary.layers,
        source_names: source.layer_names,
        original_target: all_target,
    })
}

fn add_polygons(
    layout: &mut Layout,
    top_cell: &str,
    target_layer: LayerSpec,
    optimized_mask: &[PolygonNm],
) -> Result<()> {
    let dbu_nm = layout.dbu_meters * 1e9;
    for poly in optimized_mask {
        if let Some(elem) = polygon_nm_to_element(poly, target_layer, dbu_nm) {
            layout.add_element(top_cell, elem)?;
        }
    }
    Ok(())
}

/// Built-in canonical computational lithography teaching & benchmark patterns.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CanonicalPattern {
    IsoDenseLines,
    LCorner,
    TJunction,
    SramClip,
    ContactArray,
    M1Benchmark,
}

impl CanonicalPattern {
    pub fn from_name(name: &str) -> Result<Self> {
        match name.to_ascii_lowercase().as_str() {
            "iso_dense_lines" | "iso_dense" => Ok(Self::IsoDenseLines),
            "l_corner" | "lcorner" => Ok(Self::LCorner),
            "t_junction" | "tjunction" => Ok(Self::TJunction),
            "sram_clip" | "sram" => Ok(Self::SramClip),
            "contact_array" | "contacts" => Ok(Self::ContactArray),
            "m1_benchmark" | "m1" => Ok(Self::M1Benchmark),
            _ => Err(NanoOpcError::InvalidParameter(format!(
                "unknown canonical pattern '{name}'. Expected one of: iso_dense_lines, l_corner, t_junction, sram_clip, contact_array, m1_benchmark"
            ))),
        }
    }

    pub fn polygons_nm(self) -> Vec<PolygonNm> {
        match self {
            Self::IsoDenseLines => vec![
                // Isolated 90 nm line
                PolygonNm::rect(0.0, 0.0, 90.0, 480.0),
                // Three 80 nm dense lines at 160 nm pitch
                PolygonNm::rect(240.0, 0.0, 320.0, 480.0),
                PolygonNm::rect(400.0, 0.0, 480.0, 480.0),
                PolygonNm::rect(560.0, 0.0, 640.0, 480.0),
            ],
            Self::LCorner => vec![PolygonNm::new(vec![
                (0.0, 0.0),
                (380.0, 0.0),
                (380.0, 90.0),
                (90.0, 90.0),
                (90.0, 380.0),
                (0.0, 380.0),
            ])],
            Self::TJunction => vec![
                PolygonNm::new(vec![
                    (0.0, 260.0),
                    (440.0, 260.0),
                    (440.0, 350.0),
                    (0.0, 350.0),
                ])
                .union_rect_fallback(PolygonNm::rect(175.0, 0.0, 265.0, 260.0)),
            ],
            Self::SramClip => vec![
                // Two coupled U/L metal interconnects + island (classic 2D proximity hotspot)
                PolygonNm::new(vec![
                    (0.0, 0.0),
                    (360.0, 0.0),
                    (360.0, 80.0),
                    (80.0, 80.0),
                    (80.0, 280.0),
                    (0.0, 280.0),
                ]),
                PolygonNm::new(vec![
                    (170.0, 170.0),
                    (530.0, 170.0),
                    (530.0, 450.0),
                    (450.0, 450.0),
                    (450.0, 250.0),
                    (170.0, 250.0),
                ]),
                PolygonNm::rect(0.0, 370.0, 260.0, 450.0),
            ],
            Self::ContactArray => vec![
                PolygonNm::rect(0.0, 0.0, 90.0, 90.0),
                PolygonNm::rect(180.0, 0.0, 270.0, 90.0),
                PolygonNm::rect(360.0, 0.0, 450.0, 90.0),
                PolygonNm::rect(0.0, 180.0, 90.0, 270.0),
                PolygonNm::rect(180.0, 180.0, 270.0, 270.0),
                PolygonNm::rect(360.0, 180.0, 450.0, 270.0),
            ],
            Self::M1Benchmark => vec![
                // ICCAD-2013-inspired multi-feature M1 test clip (original clean-room geometry)
                PolygonNm::new(vec![
                    (0.0, 0.0),
                    (100.0, 0.0),
                    (100.0, 240.0),
                    (280.0, 240.0),
                    (280.0, 330.0),
                    (0.0, 330.0),
                ]),
                PolygonNm::rect(200.0, 0.0, 290.0, 150.0),
                PolygonNm::new(vec![
                    (380.0, 40.0),
                    (620.0, 40.0),
                    (620.0, 130.0),
                    (470.0, 130.0),
                    (470.0, 420.0),
                    (380.0, 420.0),
                ]),
                PolygonNm::rect(0.0, 420.0, 290.0, 510.0),
                PolygonNm::rect(560.0, 240.0, 650.0, 510.0),
            ],
        }
    }
}

/// Generate a canonical teaching/benchmark OASIS or GDSII layout file using `layouttk`.
pub fn write_canonical_pattern(
    pattern: CanonicalPattern,
    path: impl AsRef<Path>,
    layer: LayerSpec,
) -> Result<()> {
    let cell_name = format!("{:?}", pattern).to_ascii_uppercase();
    let polys = pattern.polygons_nm();
    let mut layout = Layout::new(&cell_name, 1e-9)?; // 1 nm DBU
    layout.add_cell(&cell_name)?;
    for poly in &polys {
        if let Some(elem) = polygon_nm_to_element(poly, layer, 1.0) {
            layout.add_element(&cell_name, elem)?;
        }
    }
    // Add an unobtrusive boundary frame on context layer 100/0 for teaching context-layer review.
    if let Some(bounds) = BoundsNm::from_polygons(&polys) {
        let frame = bounds.expand(120.0);
        let border = LayerSpec::new(100, 0);
        let t = 12.0;
        for rect in [
            PolygonNm::rect(frame.min_x, frame.min_y, frame.max_x, frame.min_y + t),
            PolygonNm::rect(frame.min_x, frame.max_y - t, frame.max_x, frame.max_y),
            PolygonNm::rect(frame.min_x, frame.min_y, frame.min_x + t, frame.max_y),
            PolygonNm::rect(frame.max_x - t, frame.min_y, frame.max_x, frame.max_y),
        ] {
            if let Some(elem) = polygon_nm_to_element(&rect, border, 1.0) {
                layout.add_element(&cell_name, elem)?;
            }
        }
    }
    layouttk::write(&layout, path)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::raster::rasterize_polygons;

    #[test]
    fn review_layout_preserves_source_roles_and_skips_occupied_layer_numbers() {
        let temp = std::env::temp_dir();
        let pid = std::process::id();
        let source_path = temp.join(format!("nanoopc_source_embed_{pid}.oas"));
        let output_path = temp.join(format!("nanoopc_mask_embed_{pid}.oas"));
        let mask_layer = LayerSpec::new(1, 0);
        let srif_layer = LayerSpec::new(31, 0);
        let context_layer = LayerSpec::new(900, 7);
        let inside = PolygonNm::rect(0.0, 0.0, 8.0, 8.0);
        let outside = PolygonNm::rect(12.0, 0.0, 16.0, 4.0);
        let corrected = PolygonNm::rect(1.0, 1.0, 7.0, 7.0);
        let context = PolygonNm::rect(0.0, 10.0, 4.0, 14.0);

        let mut source = Layout::new("SOURCE", 1e-9).unwrap();
        source.add_cell("TOP").unwrap();
        source.layer_names.push(LayerName {
            name: "ORIGINAL_SRAF".into(),
            text: false,
            layers: Interval::Exactly(context_layer.number),
            datatypes: Interval::Exactly(context_layer.datatype),
            properties: Vec::new(),
        });
        for (polygon, layer) in [
            (&inside, mask_layer),
            (&outside, mask_layer),
            (&context, context_layer),
            (&context, srif_layer),
        ] {
            source
                .add_element("TOP", polygon_nm_to_element(polygon, layer, 1.0).unwrap())
                .unwrap();
        }
        layouttk::write(&source, &source_path).unwrap();

        let grid = GridSpec {
            origin_x_nm: 0.0,
            origin_y_nm: 0.0,
            nx: 4,
            ny: 4,
            pixel_nm: 4.0,
            halo_nm: 0.0,
        };
        let before = rasterize_polygons(std::slice::from_ref(&inside), &grid, 1);
        let after = rasterize_polygons(std::slice::from_ref(&corrected), &grid, 1);
        let roi = BoundsNm {
            min_x: 0.0,
            min_y: 0.0,
            max_x: 8.0,
            max_y: 8.0,
        };
        let layers = export_opc_review_layout(
            &output_path,
            "TOP",
            mask_layer,
            std::slice::from_ref(&corrected),
            1.0,
            Some((&source_path, roi)),
            OpcReview {
                contours: PrintedContourFields {
                    grid,
                    threshold: 0.5,
                    aerial_before: &before,
                    aerial_after: &after,
                },
                target: &[],
                segmentation_points: &[(2.0, 2.0)],
                model_evaluation_points: &[],
                sraf_layers: &[],
                srif_layers: &[srif_layer],
            },
        )
        .unwrap();
        assert_eq!(layers.contour_before.number, 901);
        assert_eq!(layers.original_sraf, [context_layer]);
        assert_eq!(layers.original_srif, [srif_layer]);
        assert_eq!(layers.segmentation_points, Some(LayerSpec::new(901, 3)));
        assert_eq!(layers.model_evaluation_points, None);

        let result = layouttk::read(&output_path, None).unwrap();
        std::fs::remove_file(&source_path).unwrap();
        std::fs::remove_file(&output_path).unwrap();
        let mask = extract_layer_polygons_nm(&result, "TOP", mask_layer, None).unwrap();
        assert_eq!(mask.iter().map(PolygonNm::signed_area).sum::<f64>(), 52.0);
        assert_eq!(
            rasterize_polygons(&mask, &grid, 1),
            rasterize_polygons(&[corrected, outside], &grid, 1),
        );
        let saved_context = extract_layer_polygons_nm(&result, "TOP", context_layer, None).unwrap();
        assert_eq!(saved_context.len(), 1);
        assert_eq!(saved_context[0].signed_area(), context.signed_area());
        assert!(
            context
                .points
                .iter()
                .all(|point| saved_context[0].points.contains(point))
        );
        let original_target =
            extract_layer_polygons_nm(&result, "TOP", layers.original_target, None).unwrap();
        assert_eq!(
            original_target
                .iter()
                .map(PolygonNm::signed_area)
                .sum::<f64>(),
            80.0
        );
        let marker_layer = layers.segmentation_points.unwrap();
        assert_eq!(
            extract_layer_polygons_nm(&result, "TOP", marker_layer, None)
                .unwrap()
                .len(),
            1
        );
        assert!(
            result
                .layer_names
                .iter()
                .any(|name| name.name == "SRAF_ORIGINAL"
                    && name.layers == Interval::Exactly(context_layer.number)
                    && name.datatypes == Interval::Exactly(context_layer.datatype))
        );
        for (layer, expected) in [
            (layers.contour_before, before),
            (layers.contour_after, after),
        ] {
            let contour = extract_layer_polygons_nm(&result, "TOP", layer, None).unwrap();
            assert_eq!(rasterize_polygons(&contour, &grid, 1), expected);
        }
    }

    #[test]
    fn printed_contour_round_trip_keeps_holes_and_small_features() {
        let grid = GridSpec {
            origin_x_nm: -20.0,
            origin_y_nm: -40.0,
            pixel_nm: 4.0,
            nx: 24,
            ny: 24,
            halo_nm: 0.0,
        };
        let target = [PolygonNm::rect(-8.0, -28.0, 64.0, 44.0)];
        let mut before = vec![0.0; grid.len()];
        before[6 * grid.nx + 6] = 1.0;

        let mut after = vec![0.0; grid.len()];
        for y in 3..21 {
            for x in 3..21 {
                let in_hole = (8..16).contains(&x) && (8..16).contains(&y);
                let in_nested_island = (11..13).contains(&x) && (11..13).contains(&y);
                if !in_hole || in_nested_island {
                    after[y * grid.nx + x] = 1.0;
                }
            }
        }

        for ext in ["oas", "gds"] {
            let path = std::env::temp_dir().join(format!(
                "nanoopc_printed_contours_{}.{ext}",
                std::process::id()
            ));
            export_printed_contour_layout(
                &path,
                0.25,
                PrintedContourComparison {
                    grid,
                    threshold: 0.5,
                    target: &target,
                    aerial_before: &before,
                    aerial_after: &after,
                },
            )
            .unwrap();

            let layout = layouttk::read(&path, None).unwrap();
            std::fs::remove_file(&path).unwrap();
            for (layer, expected) in [(9, &before), (10, &after)] {
                let polygons = extract_layer_polygons_nm(
                    &layout,
                    "NANOOPC_PRINTED_CONTOURS",
                    LayerSpec::new(layer, 0),
                    None,
                )
                .unwrap();
                assert_eq!(
                    rasterize_polygons(&polygons, &grid, 1),
                    *expected,
                    "{ext} layer {layer}"
                );
            }
        }
    }
}
