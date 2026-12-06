use nanoopc_core::citation::{all_citations, citations_by_keys, export_bibtex};
use nanoopc_core::geometry::{
    PolygonNm, SegmentationConfig, SegmentationResult, check_mrc, reconstruct_shifted_polygons,
    segment_polygons,
};
use nanoopc_core::layout_io::{
    BoundsNm, CanonicalPattern, ComparisonLayerMap, LayerSpec, OpcReview, PrintedContourComparison,
    PrintedContourFields, TiledLayout, export_comparison_layout, export_opc_review_layout,
    export_printed_contour_layout, export_replacement_layout, inspect_layout_file,
    load_layout_clip, mask_polygons_nm, read_layout_review, write_canonical_pattern,
    write_polygons_layout,
};
use nanoopc_core::metrology::{ModelEvaluationPoint, evaluate_mask_full, prepare_segmented_target};
use nanoopc_core::ops as core_ops;
use nanoopc_core::optics::{ForwardCache, OpticalParams, OpticalSimulator};
use nanoopc_core::raster::{GridSpec, extract_contours, rasterize_polygons};
use nanoopc_core::solvers::{
    RunResult, SolverConfig, all_solver_metadata, run_solver_with_progress,
};
use nanoopc_core::tiling::{TILING_REFERENCE, TilingConfig, run_tiled_solver};
use numpy::{IntoPyArray, PyArray2, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

type PolyList = Vec<Vec<(f64, f64)>>;
type PyRasterPair<'py> = (Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>);
type PyMorphExtremum<'py> = (Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<u32>>);
type TiledLayoutSource<'a> = (&'a str, Option<&'a str>, (u32, u32));
type LithoLossGradPy<'py> = (
    f64,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Option<Bound<'py, PyArray2<f64>>>,
    Option<Bound<'py, PyArray2<f64>>>,
);

fn map_err(err: nanoopc_core::error::NanoOpcError) -> PyErr {
    PyValueError::new_err(err.to_string())
}

fn to_polygons(raw: PolyList) -> Vec<PolygonNm> {
    raw.into_iter().map(PolygonNm::new).collect()
}

fn from_polygons(polys: &[PolygonNm]) -> PolyList {
    polys.iter().map(|p| p.points.clone()).collect()
}

fn vec_to_pyarray2<'py>(
    py: Python<'py>,
    data: &[f64],
    ny: usize,
    nx: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let arr = numpy::ndarray::Array2::from_shape_vec((ny, nx), data.to_vec())
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py))
}

fn owned_vec_to_pyarray2<'py>(
    py: Python<'py>,
    data: Vec<f64>,
    ny: usize,
    nx: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let arr = numpy::ndarray::Array2::from_shape_vec((ny, nx), data)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py))
}

fn pyarray2_to_vec(
    arr: PyReadonlyArray2<'_, f64>,
    expected_ny: usize,
    expected_nx: usize,
) -> PyResult<Vec<f64>> {
    let shape = arr.shape();
    if shape != [expected_ny, expected_nx] {
        return Err(PyValueError::new_err(format!(
            "expected array of shape ({expected_ny}, {expected_nx}), got ({}, {})",
            shape[0], shape[1]
        )));
    }
    if let Ok(slice) = arr.as_slice() {
        return Ok(slice.to_vec());
    }
    let view = arr.as_array();
    Ok(view.iter().copied().collect())
}

fn pyarray2_any_to_vec(arr: PyReadonlyArray2<'_, f64>) -> (Vec<f64>, usize, usize) {
    let shape = arr.shape();
    let (ny, nx) = (shape[0], shape[1]);
    let data = if let Ok(slice) = arr.as_slice() {
        slice.to_vec()
    } else {
        arr.as_array().iter().copied().collect()
    };
    (data, ny, nx)
}

/// Opaque cached coherent optical fields for zero-recomputation exact SOCS adjoints.
#[pyclass(name = "ForwardCache")]
struct PyForwardCache {
    inner: ForwardCache,
    corner_idx: usize,
    ny: usize,
    nx: usize,
    num_kernels: usize,
}

/// Compiled high-performance Rust optical simulator (Hopkins/SOCS, Abbe, Gaussian)
/// with exact analytical adjoint (VJP) for custom Python OPC/ILT solvers and PyTorch bridges.
#[pyclass(name = "OpticalSimulator")]
struct PyOpticalSimulator {
    inner: OpticalSimulator,
}

#[pymethods]
impl PyOpticalSimulator {
    #[new]
    #[pyo3(signature = (roi, pixel_nm=6.0, halo_nm=140.0, optical_json=None))]
    fn new(
        roi: (f64, f64, f64, f64),
        pixel_nm: f64,
        halo_nm: f64,
        optical_json: Option<&str>,
    ) -> PyResult<Self> {
        let bounds = BoundsNm {
            min_x: roi.0,
            min_y: roi.1,
            max_x: roi.2,
            max_y: roi.3,
        };
        let grid = GridSpec::from_roi(bounds, pixel_nm, halo_nm).map_err(map_err)?;
        let params: OpticalParams = match optical_json {
            Some(s) => serde_json::from_str(s).map_err(|e| PyValueError::new_err(e.to_string()))?,
            None => OpticalParams::default(),
        };
        let inner = OpticalSimulator::new(grid, params).map_err(map_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn nx(&self) -> usize {
        self.inner.grid.nx
    }

    #[getter]
    fn ny(&self) -> usize {
        self.inner.grid.ny
    }

    #[getter]
    fn pixel_nm(&self) -> f64 {
        self.inner.grid.pixel_nm
    }

    #[getter]
    fn nominal_threshold(&self) -> f64 {
        self.inner.params.resist.nominal_threshold()
    }

    #[pyo3(signature = (aerial, steepness=35.0))]
    fn resist_response<'py>(
        &self,
        py: Python<'py>,
        aerial: PyReadonlyArray2<'py, f64>,
        steepness: f64,
    ) -> PyResult<PyRasterPair<'py>> {
        if !steepness.is_finite() || steepness <= 0.0 {
            return Err(PyValueError::new_err(
                "resist steepness must be positive and finite",
            ));
        }
        let grid = self.inner.grid;
        let field = pyarray2_to_vec(aerial, grid.ny, grid.nx)?;
        let (image, derivative) =
            py.detach(|| self.inner.params.resist.apply_sigmoid(&field, steepness));
        Ok((
            vec_to_pyarray2(py, &image, grid.ny, grid.nx)?,
            vec_to_pyarray2(py, &derivative, grid.ny, grid.nx)?,
        ))
    }

    fn mask_polygons(
        &self,
        py: Python<'_>,
        mask: PyReadonlyArray2<'_, f64>,
        dbu_nm: f64,
    ) -> PyResult<PolyList> {
        let grid = self.inner.grid;
        let field = pyarray2_to_vec(mask, grid.ny, grid.nx)?;
        let polygons = py
            .detach(|| mask_polygons_nm(&field, &grid, dbu_nm))
            .map_err(map_err)?;
        Ok(from_polygons(&polygons))
    }

    fn grid_json(&self) -> PyResult<String> {
        serde_json::to_string(&self.inner.grid).map_err(|e| PyValueError::new_err(e.to_string()))
    }

    fn optical_params_json(&self) -> PyResult<String> {
        serde_json::to_string(&self.inner.params).map_err(|e| PyValueError::new_err(e.to_string()))
    }

    #[pyo3(signature = (corner_idx=0))]
    fn socs_summary_json(&self, corner_idx: usize) -> PyResult<String> {
        if corner_idx >= self.inner.corners.len() {
            return Err(PyValueError::new_err("corner_idx out of range"));
        }
        serde_json::to_string(&self.inner.socs_summary(corner_idx))
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    #[pyo3(signature = (polygons, supersample=2))]
    fn rasterize<'py>(
        &self,
        py: Python<'py>,
        polygons: PolyList,
        supersample: usize,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let polys = to_polygons(polygons);
        let grid = self.inner.grid;
        let data = py.detach(|| rasterize_polygons(&polys, &grid, supersample));
        vec_to_pyarray2(py, &data, grid.ny, grid.nx)
    }

    #[pyo3(signature = (mask, corner_idx=0))]
    fn simulate<'py>(
        &self,
        py: Python<'py>,
        mask: PyReadonlyArray2<'py, f64>,
        corner_idx: usize,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        if corner_idx >= self.inner.corners.len() {
            return Err(PyValueError::new_err("corner_idx out of range"));
        }
        let grid = self.inner.grid;
        let mask_vec = pyarray2_to_vec(mask, grid.ny, grid.nx)?;
        let aerial = py.detach(|| self.inner.simulate_corner(&mask_vec, corner_idx));
        owned_vec_to_pyarray2(py, aerial, grid.ny, grid.nx)
    }

    fn simulate_all_corners<'py>(
        &self,
        py: Python<'py>,
        mask: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Vec<Bound<'py, PyArray2<f64>>>> {
        let grid = self.inner.grid;
        let mask_vec = pyarray2_to_vec(mask, grid.ny, grid.nx)?;
        let aerials = py.detach(|| self.inner.simulate_all_corners(&mask_vec));
        aerials
            .into_iter()
            .map(|a| owned_vec_to_pyarray2(py, a, grid.ny, grid.nx))
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (mask, target, resist_steepness=35.0, nominal_weight=1.0, pvb_weight=0.0, corner_weight=0.0, power=2.0, spatial_weight=None))]
    fn litho_loss_and_grad<'py>(
        &self,
        py: Python<'py>,
        mask: PyReadonlyArray2<'py, f64>,
        target: PyReadonlyArray2<'py, f64>,
        resist_steepness: f64,
        nominal_weight: f64,
        pvb_weight: f64,
        corner_weight: f64,
        power: f64,
        spatial_weight: Option<PyReadonlyArray2<'py, f64>>,
    ) -> PyResult<LithoLossGradPy<'py>> {
        if !resist_steepness.is_finite() || resist_steepness <= 0.0 {
            return Err(PyValueError::new_err(
                "resist steepness must be positive and finite",
            ));
        }
        let grid = self.inner.grid;
        let mask_vec = pyarray2_to_vec(mask, grid.ny, grid.nx)?;
        let target_vec = pyarray2_to_vec(target, grid.ny, grid.nx)?;
        let sw_vec = match spatial_weight {
            Some(sw) => {
                let v = pyarray2_to_vec(sw, grid.ny, grid.nx)?;
                if !v.iter().all(|x| x.is_finite()) {
                    return Err(PyValueError::new_err("spatial_weight must be finite"));
                }
                Some(v)
            }
            None => None,
        };
        let out = py.detach(|| {
            self.inner.litho_loss_and_grad(
                &mask_vec,
                &target_vec,
                resist_steepness,
                nominal_weight,
                pvb_weight,
                corner_weight,
                power,
                sw_vec.as_deref(),
            )
        });
        let z_out = match out.outer_resist {
            Some(v) => Some(owned_vec_to_pyarray2(py, v, grid.ny, grid.nx)?),
            None => None,
        };
        let z_in = match out.inner_resist {
            Some(v) => Some(owned_vec_to_pyarray2(py, v, grid.ny, grid.nx)?),
            None => None,
        };
        Ok((
            out.loss,
            owned_vec_to_pyarray2(py, out.grad_mask, grid.ny, grid.nx)?,
            owned_vec_to_pyarray2(py, out.nominal_intensity, grid.ny, grid.nx)?,
            owned_vec_to_pyarray2(py, out.nominal_resist, grid.ny, grid.nx)?,
            owned_vec_to_pyarray2(py, out.nominal_resist_derivative, grid.ny, grid.nx)?,
            z_out,
            z_in,
        ))
    }

    #[pyo3(signature = (mask, grad_aerial, corner_idx=0))]
    fn adjoint<'py>(
        &self,
        py: Python<'py>,
        mask: PyReadonlyArray2<'py, f64>,
        grad_aerial: PyReadonlyArray2<'py, f64>,
        corner_idx: usize,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        if corner_idx >= self.inner.corners.len() {
            return Err(PyValueError::new_err("corner_idx out of range"));
        }
        let grid = self.inner.grid;
        let mask_vec = pyarray2_to_vec(mask, grid.ny, grid.nx)?;
        let g_vec = pyarray2_to_vec(grad_aerial, grid.ny, grid.nx)?;
        let grad_m = py.detach(|| self.inner.adjoint_corner(&mask_vec, corner_idx, &g_vec));
        vec_to_pyarray2(py, &grad_m, grid.ny, grid.nx)
    }

    #[pyo3(signature = (mask, corner_idx=0))]
    fn forward_cached<'py>(
        &self,
        py: Python<'py>,
        mask: PyReadonlyArray2<'py, f64>,
        corner_idx: usize,
    ) -> PyResult<(Bound<'py, PyArray2<f64>>, PyForwardCache)> {
        if corner_idx >= self.inner.corners.len() {
            return Err(PyValueError::new_err("corner_idx out of range"));
        }
        let grid = self.inner.grid;
        let mask_vec = pyarray2_to_vec(mask, grid.ny, grid.nx)?;
        let cache = py.detach(|| self.inner.forward_corner_cached(&mask_vec, corner_idx));
        let aerial = vec_to_pyarray2(py, &cache.aerial_image, grid.ny, grid.nx)?;
        let num_kernels = cache.coherent_fields.len();
        Ok((
            aerial,
            PyForwardCache {
                inner: cache,
                corner_idx,
                ny: grid.ny,
                nx: grid.nx,
                num_kernels,
            },
        ))
    }

    fn adjoint_cached<'py>(
        &self,
        py: Python<'py>,
        cache: &PyForwardCache,
        grad_aerial: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let grid = self.inner.grid;
        if cache.ny != grid.ny
            || cache.nx != grid.nx
            || cache.corner_idx >= self.inner.corners.len()
        {
            return Err(PyValueError::new_err(
                "ForwardCache does not match this OpticalSimulator grid or corners",
            ));
        }
        let expected_kernels = match self.inner.corners[cache.corner_idx].model_kind {
            nanoopc_core::optics::OpticalModelKind::Gaussian => 1,
            _ => self.inner.corners[cache.corner_idx].kernels.len(),
        };
        if cache.num_kernels != expected_kernels {
            return Err(PyValueError::new_err(
                "ForwardCache kernel count does not match this OpticalSimulator",
            ));
        }
        let g_vec = pyarray2_to_vec(grad_aerial, grid.ny, grid.nx)?;
        let grad_m = py.detach(|| {
            self.inner
                .adjoint_from_cache(cache.corner_idx, &cache.inner, &g_vec)
        });
        owned_vec_to_pyarray2(py, grad_m, grid.ny, grid.nx)
    }

    #[pyo3(signature = (field, threshold, simplify_tol_nm=1.5))]
    fn extract_contours(
        &self,
        py: Python<'_>,
        field: PyReadonlyArray2<'_, f64>,
        threshold: f64,
        simplify_tol_nm: f64,
    ) -> PyResult<PolyList> {
        let grid = self.inner.grid;
        let data = pyarray2_to_vec(field, grid.ny, grid.nx)?;
        let polys = py.detach(|| extract_contours(&data, &grid, threshold, simplify_tol_nm));
        Ok(from_polygons(&polys))
    }

    #[pyo3(signature = (polygons, config_json=None, epe_tolerance_nm=4.0, reference_cd_nm=90.0))]
    fn prepare_target<'py>(
        &self,
        py: Python<'py>,
        polygons: PolyList,
        config_json: Option<&str>,
        epe_tolerance_nm: f64,
        reference_cd_nm: f64,
    ) -> PyResult<(String, Bound<'py, PyArray2<f64>>)> {
        let polygons = to_polygons(polygons);
        let config = match config_json {
            Some(json) => {
                serde_json::from_str(json).map_err(|err| PyValueError::new_err(err.to_string()))?
            }
            None => SegmentationConfig::default(),
        };
        let (segmentation, target) = py
            .detach(|| {
                prepare_segmented_target(
                    &self.inner,
                    &polygons,
                    &config,
                    epe_tolerance_nm,
                    reference_cd_nm,
                )
            })
            .map_err(map_err)?;
        let segmentation = serde_json::to_string(&segmentation)
            .map_err(|err| PyValueError::new_err(err.to_string()))?;
        let grid = self.inner.grid;
        Ok((
            segmentation,
            vec_to_pyarray2(py, &target, grid.ny, grid.nx)?,
        ))
    }

    #[pyo3(signature = (mask, target_binary, segmentation_json, epe_tolerance_nm=4.0, reference_cd_nm=90.0))]
    fn evaluate_mask<'py>(
        &self,
        py: Python<'py>,
        mask: PyReadonlyArray2<'py, f64>,
        target_binary: PyReadonlyArray2<'py, f64>,
        segmentation_json: &str,
        epe_tolerance_nm: f64,
        reference_cd_nm: f64,
    ) -> PyResult<(String, String, Bound<'py, PyArray2<f64>>)> {
        let grid = self.inner.grid;
        let m_vec = pyarray2_to_vec(mask, grid.ny, grid.nx)?;
        let t_vec = pyarray2_to_vec(target_binary, grid.ny, grid.nx)?;
        let seg: SegmentationResult = serde_json::from_str(segmentation_json)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;

        let (summary, aerials, meps): (_, _, Vec<ModelEvaluationPoint>) = py.detach(|| {
            evaluate_mask_full(
                &self.inner,
                &m_vec,
                &t_vec,
                &seg.mep_sites,
                epe_tolerance_nm,
                reference_cd_nm,
            )
        });
        let summary_json =
            serde_json::to_string(&summary).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let meps_json =
            serde_json::to_string(&meps).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let nom_arr = vec_to_pyarray2(py, &aerials[0], grid.ny, grid.nx)?;
        Ok((summary_json, meps_json, nom_arr))
    }
}

/// Complete native OPC/ILT result holding zero-copy-ready 2D raster arrays and structured JSON metadata.
#[pyclass(name = "NativeRunResult")]
struct PyRunResult {
    inner: RunResult,
}

#[pymethods]
impl PyRunResult {
    fn summary_json(&self) -> PyResult<String> {
        let payload = serde_json::json!({
            "solver_metadata": self.inner.solver_metadata,
            "optical_params": self.inner.optical_params,
            "solver_config": self.inner.solver_config,
            "grid": self.inner.grid,
            "roi_nm": self.inner.roi_nm,
            "socs_summary": self.inner.socs_summary,
            "metrics_before": self.inner.metrics_before,
            "metrics_after": self.inner.metrics_after,
            "mrc_report": self.inner.mrc_report,
            "history": self.inner.history,
            "best_iteration": self.inner.best_iteration,
            "total_runtime_ms": self.inner.total_runtime_ms,
            "improved": self.inner.improved,
            "stop_reason": self.inner.stop_reason,
        });
        serde_json::to_string(&payload).map_err(|e| PyValueError::new_err(e.to_string()))
    }

    fn segmentation_json(&self) -> PyResult<String> {
        serde_json::to_string(&self.inner.segmentation)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    fn meps_before_json(&self) -> PyResult<String> {
        serde_json::to_string(&self.inner.meps_before)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    fn meps_after_json(&self) -> PyResult<String> {
        serde_json::to_string(&self.inner.meps_after)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    fn original_polygons(&self) -> PolyList {
        from_polygons(&self.inner.original_polygons)
    }

    fn optimized_polygons(&self) -> PolyList {
        from_polygons(&self.inner.optimized_polygons)
    }

    fn nominal_contour_before(&self) -> PolyList {
        from_polygons(&self.inner.nominal_contour_before)
    }

    fn nominal_contour_after(&self) -> PolyList {
        from_polygons(&self.inner.nominal_contour_after)
    }

    fn outer_contour_after(&self) -> PolyList {
        from_polygons(&self.inner.outer_contour_after)
    }

    fn inner_contour_after(&self) -> PolyList {
        from_polygons(&self.inner.inner_contour_after)
    }

    fn target_raster<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        vec_to_pyarray2(
            py,
            &self.inner.target_raster,
            self.inner.grid.ny,
            self.inner.grid.nx,
        )
    }

    fn optimized_mask_continuous<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        vec_to_pyarray2(
            py,
            &self.inner.optimized_mask_continuous,
            self.inner.grid.ny,
            self.inner.grid.nx,
        )
    }

    fn optimized_mask_binary<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        vec_to_pyarray2(
            py,
            &self.inner.optimized_mask_binary,
            self.inner.grid.ny,
            self.inner.grid.nx,
        )
    }

    fn aerial_before<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        vec_to_pyarray2(
            py,
            &self.inner.aerial_before,
            self.inner.grid.ny,
            self.inner.grid.nx,
        )
    }

    fn aerial_after<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        vec_to_pyarray2(
            py,
            &self.inner.aerial_after,
            self.inner.grid.ny,
            self.inner.grid.nx,
        )
    }

    fn aerial_corners_after<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Vec<Bound<'py, PyArray2<f64>>>> {
        let mut out = Vec::with_capacity(self.inner.aerial_corners_after.len());
        for field in &self.inner.aerial_corners_after {
            out.push(vec_to_pyarray2(
                py,
                field,
                self.inner.grid.ny,
                self.inner.grid.nx,
            )?);
        }
        Ok(out)
    }
}

#[pyfunction]
fn list_citations_json() -> PyResult<String> {
    serde_json::to_string(&all_citations()).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(signature = (keys=None))]
fn export_bibtex_str(keys: Option<Vec<String>>) -> String {
    match keys {
        Some(list) => {
            let refs: Vec<&str> = list.iter().map(|s| s.as_str()).collect();
            export_bibtex(Some(&refs))
        }
        None => export_bibtex(None),
    }
}

#[pyfunction]
fn list_solvers_json() -> PyResult<String> {
    serde_json::to_string(&all_solver_metadata()).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
fn optical_preset_json(name: &str) -> PyResult<String> {
    let params = OpticalParams::from_preset(name).map_err(map_err)?;
    serde_json::to_string(&params).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
fn default_solver_config_json(solver_id: &str) -> PyResult<String> {
    let kind = nanoopc_core::solvers::SolverKind::from_id(solver_id).map_err(map_err)?;
    let cfg = SolverConfig {
        solver: kind,
        ..SolverConfig::default()
    };
    serde_json::to_string(&cfg).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
fn inspect_layout_json(path: &str) -> PyResult<String> {
    let inv = inspect_layout_file(path).map_err(map_err)?;
    serde_json::to_string(&inv).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(signature = (path, cell=None))]
fn read_layout_review_json(py: Python<'_>, path: &str, cell: Option<&str>) -> PyResult<String> {
    let review = py
        .detach(|| read_layout_review(path, cell))
        .map_err(map_err)?;
    serde_json::to_string(&review).map_err(|err| PyValueError::new_err(err.to_string()))
}

#[pyfunction]
#[pyo3(signature = (path, top_cell=None, layer=1, datatype=0, roi=None, include_context=true))]
fn load_layout_clip_json(
    path: &str,
    top_cell: Option<&str>,
    layer: u32,
    datatype: u32,
    roi: Option<(f64, f64, f64, f64)>,
    include_context: bool,
) -> PyResult<String> {
    let roi_bounds = roi.map(|(min_x, min_y, max_x, max_y)| BoundsNm {
        min_x,
        min_y,
        max_x,
        max_y,
    });
    let clip = load_layout_clip(
        path,
        top_cell,
        LayerSpec::new(layer, datatype),
        roi_bounds,
        include_context,
    )
    .map_err(map_err)?;
    serde_json::to_string(&clip).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(signature = (pattern, path, layer=1, datatype=0))]
fn create_canonical_layout(pattern: &str, path: &str, layer: u32, datatype: u32) -> PyResult<()> {
    let pat = CanonicalPattern::from_name(pattern).map_err(map_err)?;
    write_canonical_pattern(pat, path, LayerSpec::new(layer, datatype)).map_err(map_err)
}

#[pyfunction]
#[pyo3(signature = (path, cell_name, layer, datatype, polygons, dbu_nm=1.0))]
fn save_polygons_layout(
    path: &str,
    cell_name: &str,
    layer: u32,
    datatype: u32,
    polygons: PolyList,
    dbu_nm: f64,
) -> PyResult<()> {
    let polys = to_polygons(polygons);
    write_polygons_layout(
        path,
        cell_name,
        LayerSpec::new(layer, datatype),
        &polys,
        dbu_nm,
    )
    .map_err(map_err)
}

#[pyfunction]
#[pyo3(signature = (
    path,
    cell_name,
    dbu_nm,
    original,
    optimized_mask,
    nominal_contour,
    outer_contour,
    inner_contour,
    segmentation_points,
    model_eval_points,
    layer_map_json=None
))]
#[allow(clippy::too_many_arguments)]
fn save_comparison_layout(
    path: &str,
    cell_name: &str,
    dbu_nm: f64,
    original: PolyList,
    optimized_mask: PolyList,
    nominal_contour: PolyList,
    outer_contour: PolyList,
    inner_contour: PolyList,
    segmentation_points: Vec<(f64, f64)>,
    model_eval_points: Vec<(f64, f64)>,
    layer_map_json: Option<&str>,
) -> PyResult<()> {
    let layer_map: ComparisonLayerMap = match layer_map_json {
        Some(s) => serde_json::from_str(s).map_err(|e| PyValueError::new_err(e.to_string()))?,
        None => ComparisonLayerMap::default(),
    };
    export_comparison_layout(
        path,
        cell_name,
        dbu_nm,
        layer_map,
        &to_polygons(original),
        &to_polygons(optimized_mask),
        &to_polygons(nominal_contour),
        &to_polygons(outer_contour),
        &to_polygons(inner_contour),
        &segmentation_points,
        &model_eval_points,
    )
    .map_err(map_err)
}

fn with_printed_contour_fields<T: Send>(
    py: Python<'_>,
    grid_json: &str,
    optical_json: &str,
    aerial_before: PyReadonlyArray2<'_, f64>,
    aerial_after: PyReadonlyArray2<'_, f64>,
    export: impl FnOnce(PrintedContourFields<'_>) -> nanoopc_core::error::Result<T> + Send,
) -> PyResult<T> {
    let grid: GridSpec =
        serde_json::from_str(grid_json).map_err(|err| PyValueError::new_err(err.to_string()))?;
    let optical: OpticalParams =
        serde_json::from_str(optical_json).map_err(|err| PyValueError::new_err(err.to_string()))?;
    let aerial_before = pyarray2_to_vec(aerial_before, grid.ny, grid.nx)?;
    let aerial_after = pyarray2_to_vec(aerial_after, grid.ny, grid.nx)?;
    py.detach(|| {
        export(PrintedContourFields {
            grid,
            threshold: optical.resist.nominal_threshold(),
            aerial_before: &aerial_before,
            aerial_after: &aerial_after,
        })
    })
    .map_err(map_err)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn save_printed_contour_layout(
    py: Python<'_>,
    path: &str,
    dbu_nm: f64,
    target: PolyList,
    grid_json: &str,
    optical_json: &str,
    aerial_before: PyReadonlyArray2<'_, f64>,
    aerial_after: PyReadonlyArray2<'_, f64>,
) -> PyResult<()> {
    let target = to_polygons(target);
    with_printed_contour_fields(
        py,
        grid_json,
        optical_json,
        aerial_before,
        aerial_after,
        |fields| {
            export_printed_contour_layout(
                path,
                dbu_nm,
                PrintedContourComparison {
                    grid: fields.grid,
                    threshold: fields.threshold,
                    target: &target,
                    aerial_before: fields.aerial_before,
                    aerial_after: fields.aerial_after,
                },
            )
        },
    )
}

type ReviewGeometry = (PolyList, Vec<(f64, f64)>, Vec<(f64, f64)>);
type SourceAssistLayers = (Vec<(u32, u32)>, Vec<(u32, u32)>);
type SourceLayoutRoi<'a> = (&'a str, (f64, f64, f64, f64));

#[pyfunction]
#[pyo3(signature = (path, cell_name, layer, dbu_nm, mask, grid_json, optical_json, aerial_before, aerial_after, review_geometry, assist_layers, source=None))]
#[allow(clippy::too_many_arguments)]
fn save_opc_review_layout(
    py: Python<'_>,
    path: &str,
    cell_name: &str,
    layer: (u32, u32),
    dbu_nm: f64,
    mask: PolyList,
    grid_json: &str,
    optical_json: &str,
    aerial_before: PyReadonlyArray2<'_, f64>,
    aerial_after: PyReadonlyArray2<'_, f64>,
    review_geometry: ReviewGeometry,
    assist_layers: SourceAssistLayers,
    source: Option<SourceLayoutRoi<'_>>,
) -> PyResult<String> {
    let source = source.map(|(path, (min_x, min_y, max_x, max_y))| {
        (
            std::path::Path::new(path),
            BoundsNm {
                min_x,
                min_y,
                max_x,
                max_y,
            },
        )
    });
    let mask = to_polygons(mask);
    let (target, segmentation_points, model_evaluation_points) = review_geometry;
    let target = to_polygons(target);
    let layer_specs = |layers: Vec<(u32, u32)>| {
        layers
            .into_iter()
            .map(|(number, datatype)| LayerSpec::new(number, datatype))
            .collect::<Vec<_>>()
    };
    let sraf_layers = layer_specs(assist_layers.0);
    let srif_layers = layer_specs(assist_layers.1);
    with_printed_contour_fields(
        py,
        grid_json,
        optical_json,
        aerial_before,
        aerial_after,
        |fields| {
            let layers = export_opc_review_layout(
                path,
                cell_name,
                LayerSpec::new(layer.0, layer.1),
                &mask,
                dbu_nm,
                source,
                OpcReview {
                    contours: fields,
                    target: &target,
                    segmentation_points: &segmentation_points,
                    model_evaluation_points: &model_evaluation_points,
                    sraf_layers: &sraf_layers,
                    srif_layers: &srif_layers,
                },
            )?;
            Ok(serde_json::to_string(&layers)?)
        },
    )
}

#[pyfunction]
#[pyo3(signature = (source_path, output_path, top_cell, layer, datatype, roi, optimized_mask))]
fn save_replacement_layout(
    source_path: &str,
    output_path: &str,
    top_cell: &str,
    layer: u32,
    datatype: u32,
    roi: (f64, f64, f64, f64),
    optimized_mask: PolyList,
) -> PyResult<()> {
    let bounds = BoundsNm {
        min_x: roi.0,
        min_y: roi.1,
        max_x: roi.2,
        max_y: roi.3,
    };
    export_replacement_layout(
        source_path,
        output_path,
        top_cell,
        LayerSpec::new(layer, datatype),
        bounds,
        &to_polygons(optimized_mask),
    )
    .map_err(map_err)
}

#[pyfunction]
#[pyo3(signature = (polygons, config_json=None))]
fn segment_polygons_json(polygons: PolyList, config_json: Option<&str>) -> PyResult<String> {
    let cfg: SegmentationConfig = match config_json {
        Some(s) => serde_json::from_str(s).map_err(|e| PyValueError::new_err(e.to_string()))?,
        None => SegmentationConfig::default(),
    };
    let res = segment_polygons(&to_polygons(polygons), &cfg).map_err(map_err)?;
    serde_json::to_string(&res).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
fn check_mask_rules_json(
    py: Python<'_>,
    polygons: PolyList,
    min_width_nm: f64,
    min_space_nm: f64,
    target_polygon_count: usize,
) -> PyResult<String> {
    let polygons = to_polygons(polygons);
    let report =
        py.detach(|| check_mrc(&polygons, min_width_nm, min_space_nm, target_polygon_count));
    serde_json::to_string(&report).map_err(|err| PyValueError::new_err(err.to_string()))
}

#[pyfunction]
#[pyo3(signature = (segmentation_json, shifts_nm, grid_snap_nm=1.0))]
fn reconstruct_polygons(
    segmentation_json: &str,
    shifts_nm: Vec<f64>,
    grid_snap_nm: f64,
) -> PyResult<PolyList> {
    let seg: SegmentationResult = serde_json::from_str(segmentation_json)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let polys = reconstruct_shifted_polygons(&seg, &shifts_nm, grid_snap_nm).map_err(map_err)?;
    Ok(from_polygons(&polys))
}

#[pyfunction]
#[pyo3(signature = (polygons, optical_json=None, solver_json=None, roi=None, progress_cb=None))]
fn run_solver_native(
    py: Python<'_>,
    polygons: PolyList,
    optical_json: Option<&str>,
    solver_json: Option<&str>,
    roi: Option<(f64, f64, f64, f64)>,
    progress_cb: Option<Py<PyAny>>,
) -> PyResult<PyRunResult> {
    let polys = to_polygons(polygons);
    let optical: OpticalParams = match optical_json {
        Some(s) => serde_json::from_str(s).map_err(|e| PyValueError::new_err(e.to_string()))?,
        None => OpticalParams::default(),
    };
    let solver: SolverConfig = match solver_json {
        Some(s) => serde_json::from_str(s).map_err(|e| PyValueError::new_err(e.to_string()))?,
        None => SolverConfig::default(),
    };
    let roi_bounds = roi.map(|(min_x, min_y, max_x, max_y)| BoundsNm {
        min_x,
        min_y,
        max_x,
        max_y,
    });

    let res = py
        .detach(|| {
            run_solver_with_progress(&polys, &optical, &solver, roi_bounds, |rec, total| {
                if let Some(cb) = &progress_cb {
                    Python::attach(|py_inner| {
                        let rec_json = serde_json::to_string(rec).unwrap_or_default();
                        match cb.call1(py_inner, (rec_json, total)) {
                            Ok(val) => val.is_truthy(py_inner).unwrap_or(true),
                            Err(_) => false,
                        }
                    })
                } else {
                    true
                }
            })
        })
        .map_err(map_err)?;

    Ok(PyRunResult { inner: res })
}

#[pyfunction]
fn run_tiled_layout_json(
    py: Python<'_>,
    source: TiledLayoutSource<'_>,
    output_path: &str,
    optical_json: &str,
    solver_json: &str,
    tiling_json: &str,
) -> PyResult<String> {
    let optical: OpticalParams =
        serde_json::from_str(optical_json).map_err(|err| PyValueError::new_err(err.to_string()))?;
    let solver: SolverConfig =
        serde_json::from_str(solver_json).map_err(|err| PyValueError::new_err(err.to_string()))?;
    let config: TilingConfig =
        serde_json::from_str(tiling_json).map_err(|err| PyValueError::new_err(err.to_string()))?;
    let (path, cell, (number, datatype)) = source;
    let report = py
        .detach(|| {
            let layout = TiledLayout::read(path, cell, LayerSpec::new(number, datatype))?;
            let result = run_tiled_solver(
                &layout.polygons,
                layout.dbu_nm(),
                &optical,
                &solver,
                &config,
            )?;
            let root = layout.root().to_owned();
            layout.write_mask(output_path, &result.optimized_polygons)?;
            Ok::<_, nanoopc_core::error::NanoOpcError>(serde_json::json!({
                "top_cell": root,
                "layer": format!("{number}/{datatype}"),
                "solver": solver.solver.id(),
                "optical_params": optical,
                "solver_config": solver,
                "optimized_polygon_count": result.optimized_polygons.len(),
                "tiling_config": config,
                "tiling": result.report,
                "citations": citations_by_keys(&[TILING_REFERENCE]),
            }))
        })
        .map_err(map_err)?;
    serde_json::to_string(&report).map_err(|err| PyValueError::new_err(err.to_string()))
}

#[pyfunction]
fn ops_signed_distance_field<'py>(
    py: Python<'py>,
    binary_mask: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let (data, ny, nx) = pyarray2_any_to_vec(binary_mask);
    let out = py.detach(|| core_ops::signed_distance_field(&data, nx, ny));
    owned_vec_to_pyarray2(py, out, ny, nx)
}

#[pyfunction]
#[pyo3(signature = (phi, steps=4, dt=0.35, clamp_px=25.0))]
fn ops_reinitialize_sdf<'py>(
    py: Python<'py>,
    phi: PyReadonlyArray2<'py, f64>,
    steps: usize,
    dt: f64,
    clamp_px: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let (data, ny, nx) = pyarray2_any_to_vec(phi);
    let out = py.detach(|| core_ops::reinitialize_sdf(&data, nx, ny, steps, dt, clamp_px));
    owned_vec_to_pyarray2(py, out, ny, nx)
}

#[pyfunction]
#[pyo3(signature = (phi, clamp=2.0))]
fn ops_mean_curvature_flow<'py>(
    py: Python<'py>,
    phi: PyReadonlyArray2<'py, f64>,
    clamp: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let (data, ny, nx) = pyarray2_any_to_vec(phi);
    let out = py.detach(|| core_ops::mean_curvature_flow(&data, nx, ny, clamp));
    owned_vec_to_pyarray2(py, out, ny, nx)
}

#[pyfunction]
#[pyo3(signature = (mask, eps=1e-4))]
fn ops_tv_loss_and_grad<'py>(
    py: Python<'py>,
    mask: PyReadonlyArray2<'py, f64>,
    eps: f64,
) -> PyResult<(f64, Bound<'py, PyArray2<f64>>)> {
    let (data, ny, nx) = pyarray2_any_to_vec(mask);
    let (loss, grad) = py.detach(|| core_ops::tv_loss_and_grad(&data, nx, ny, eps));
    Ok((loss, owned_vec_to_pyarray2(py, grad, ny, nx)?))
}

#[pyfunction]
fn ops_morph_extremum<'py>(
    py: Python<'py>,
    field: PyReadonlyArray2<'py, f64>,
    offsets_yx: Vec<(isize, isize)>,
    is_max: bool,
) -> PyResult<PyMorphExtremum<'py>> {
    let (data, ny, nx) = pyarray2_any_to_vec(field);
    let (out, arg_idx) = py.detach(|| core_ops::morph_extremum(&data, nx, ny, &offsets_yx, is_max));
    let arg_arr = numpy::ndarray::Array2::from_shape_vec((ny, nx), arg_idx)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((
        owned_vec_to_pyarray2(py, out, ny, nx)?,
        arg_arr.into_pyarray(py),
    ))
}

#[pyfunction]
fn ops_morph_extremum_vjp<'py>(
    py: Python<'py>,
    grad_out: PyReadonlyArray2<'py, f64>,
    arg_idx: PyReadonlyArray2<'py, u32>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let (g_data, ny, nx) = pyarray2_any_to_vec(grad_out);
    if arg_idx.shape() != [ny, nx] {
        return Err(PyValueError::new_err(
            "arg_idx shape does not match grad_out",
        ));
    }
    let idx_data: Vec<u32> = if let Ok(s) = arg_idx.as_slice() {
        s.to_vec()
    } else {
        arg_idx.as_array().iter().copied().collect()
    };
    let grad_in = py.detach(|| core_ops::morph_extremum_vjp(&g_data, &idx_data));
    owned_vec_to_pyarray2(py, grad_in, ny, nx)
}

#[pyfunction]
fn ops_box_filter<'py>(
    py: Python<'py>,
    field: PyReadonlyArray2<'py, f64>,
    kernel_size: usize,
    edge_pad: bool,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let (data, ny, nx) = pyarray2_any_to_vec(field);
    let out = py.detach(|| core_ops::box_filter(&data, nx, ny, kernel_size, edge_pad));
    owned_vec_to_pyarray2(py, out, ny, nx)
}

#[pyfunction]
fn ops_box_filter_vjp<'py>(
    py: Python<'py>,
    grad_out: PyReadonlyArray2<'py, f64>,
    kernel_size: usize,
    edge_pad: bool,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let (data, ny, nx) = pyarray2_any_to_vec(grad_out);
    let out = py.detach(|| core_ops::box_filter_vjp(&data, nx, ny, kernel_size, edge_pad));
    owned_vec_to_pyarray2(py, out, ny, nx)
}

#[pyfunction]
fn ops_mask_complexity_json(
    py: Python<'_>,
    mask: PyReadonlyArray2<'_, f64>,
    pixel_nm: f64,
) -> PyResult<String> {
    let (data, ny, nx) = pyarray2_any_to_vec(mask);
    let m = py.detach(|| core_ops::mask_complexity(&data, nx, ny, pixel_nm));
    serde_json::to_string(&serde_json::json!({
        "island_count": m.island_count,
        "min_shape_area_nm2": m.min_shape_area_nm2,
        "min_shape_distance_nm": m.min_shape_distance_nm,
        "shot_count": m.shot_count,
        "area_nm2": m.area_nm2,
        "perimeter_nm": m.perimeter_nm,
    }))
    .map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_class::<PyForwardCache>()?;
    m.add_class::<PyOpticalSimulator>()?;
    m.add_class::<PyRunResult>()?;
    m.add_function(wrap_pyfunction!(list_citations_json, m)?)?;
    m.add_function(wrap_pyfunction!(export_bibtex_str, m)?)?;
    m.add_function(wrap_pyfunction!(list_solvers_json, m)?)?;
    m.add_function(wrap_pyfunction!(optical_preset_json, m)?)?;
    m.add_function(wrap_pyfunction!(default_solver_config_json, m)?)?;
    m.add_function(wrap_pyfunction!(inspect_layout_json, m)?)?;
    m.add_function(wrap_pyfunction!(read_layout_review_json, m)?)?;
    m.add_function(wrap_pyfunction!(run_tiled_layout_json, m)?)?;
    m.add_function(wrap_pyfunction!(load_layout_clip_json, m)?)?;
    m.add_function(wrap_pyfunction!(create_canonical_layout, m)?)?;
    m.add_function(wrap_pyfunction!(save_polygons_layout, m)?)?;
    m.add_function(wrap_pyfunction!(save_comparison_layout, m)?)?;
    m.add_function(wrap_pyfunction!(save_printed_contour_layout, m)?)?;
    m.add_function(wrap_pyfunction!(save_opc_review_layout, m)?)?;
    m.add_function(wrap_pyfunction!(save_replacement_layout, m)?)?;
    m.add_function(wrap_pyfunction!(segment_polygons_json, m)?)?;
    m.add_function(wrap_pyfunction!(reconstruct_polygons, m)?)?;
    m.add_function(wrap_pyfunction!(check_mask_rules_json, m)?)?;
    m.add_function(wrap_pyfunction!(run_solver_native, m)?)?;
    m.add_function(wrap_pyfunction!(ops_signed_distance_field, m)?)?;
    m.add_function(wrap_pyfunction!(ops_reinitialize_sdf, m)?)?;
    m.add_function(wrap_pyfunction!(ops_mean_curvature_flow, m)?)?;
    m.add_function(wrap_pyfunction!(ops_tv_loss_and_grad, m)?)?;
    m.add_function(wrap_pyfunction!(ops_morph_extremum, m)?)?;
    m.add_function(wrap_pyfunction!(ops_morph_extremum_vjp, m)?)?;
    m.add_function(wrap_pyfunction!(ops_box_filter, m)?)?;
    m.add_function(wrap_pyfunction!(ops_box_filter_vjp, m)?)?;
    m.add_function(wrap_pyfunction!(ops_mask_complexity_json, m)?)?;
    Ok(())
}
