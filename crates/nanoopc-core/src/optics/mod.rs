pub mod fft2d;

use std::f64::consts::PI;

use nalgebra::DMatrix;
use num_complex::Complex64;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::error::{NanoOpcError, Result};
use crate::optics::fft2d::{Fft2dEngine, fft_freq_index};
use crate::raster::GridSpec;

/// Illumination source shape in normalized pupil coordinates ($\sigma = f / (\text{NA}/\lambda)$).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum SourceShape {
    Conventional {
        sigma: f64,
    },
    Annular {
        sigma_in: f64,
        sigma_out: f64,
    },
    Dipole {
        sigma_center: f64,
        radius: f64,
        horizontal: bool,
    },
    Quasar {
        sigma_in: f64,
        sigma_out: f64,
        opening_angle_deg: f64,
    },
}

impl Default for SourceShape {
    fn default() -> Self {
        Self::Annular {
            sigma_in: 0.55,
            sigma_out: 0.85,
        }
    }
}

impl SourceShape {
    pub fn contains(&self, sx: f64, sy: f64) -> bool {
        let r = sx.hypot(sy);
        match *self {
            Self::Conventional { sigma } => r <= sigma + 1e-12,
            Self::Annular {
                sigma_in,
                sigma_out,
            } => r >= sigma_in - 1e-12 && r <= sigma_out + 1e-12,
            Self::Dipole {
                sigma_center,
                radius,
                horizontal,
            } => {
                if horizontal {
                    (sx - sigma_center).hypot(sy) <= radius
                        || (sx + sigma_center).hypot(sy) <= radius
                } else {
                    sx.hypot(sy - sigma_center) <= radius || sx.hypot(sy + sigma_center) <= radius
                }
            }
            Self::Quasar {
                sigma_in,
                sigma_out,
                opening_angle_deg,
            } => {
                if r < sigma_in - 1e-12 || r > sigma_out + 1e-12 {
                    return false;
                }
                let half = (0.5 * opening_angle_deg).to_radians();
                let ang = sy.atan2(sx);
                let poles = [PI * 0.25, PI * 0.75, -PI * 0.25, -PI * 0.75];
                poles.iter().any(|&p| {
                    let mut d = (ang - p).abs();
                    if d > PI {
                        d = 2.0 * PI - d;
                    }
                    d <= half
                })
            }
        }
    }

    pub fn max_sigma(&self) -> f64 {
        match *self {
            Self::Conventional { sigma } => sigma,
            Self::Annular { sigma_out, .. } => sigma_out,
            Self::Dipole {
                sigma_center,
                radius,
                ..
            } => sigma_center + radius,
            Self::Quasar { sigma_out, .. } => sigma_out,
        }
    }

    /// Generate discrete normalized 2D source points `(sx, sy, weight)` in sigma coordinates.
    pub fn sample_points(&self, grid_half_samples: usize) -> Vec<(f64, f64, f64)> {
        let m = grid_half_samples.clamp(3, 14);
        let max_s = self.max_sigma().clamp(0.05, 1.0);
        let step = max_s / m as f64;
        let mut pts = Vec::new();
        for iy in -(m as isize)..=(m as isize) {
            let sy = iy as f64 * step;
            for ix in -(m as isize)..=(m as isize) {
                let sx = ix as f64 * step;
                if self.contains(sx, sy) {
                    pts.push((sx, sy, 1.0));
                }
            }
        }
        if pts.is_empty() {
            pts.push((0.0, 0.0, 1.0));
        }
        let inv = 1.0 / pts.len() as f64;
        for p in &mut pts {
            p.2 = inv;
        }
        pts
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OpticalModelKind {
    HopkinsSocs,
    Abbe,
    Gaussian,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ResistModel {
    ConstantThreshold {
        threshold: f64,
    },
    Sigmoid {
        threshold: f64,
        steepness: f64,
    },
    /// Variable-Threshold Resist model (Cobb et al., Proc. SPIE 3051, 1997):
    /// $I_{\text{th}}(x,y) = c_0 + c_1 (I_{\max} - 0.5) + c_2 |\nabla I|$.
    VariableThreshold {
        base_threshold: f64,
        imax_coeff: f64,
        slope_coeff: f64,
    },
}

impl Default for ResistModel {
    fn default() -> Self {
        Self::ConstantThreshold { threshold: 0.30 }
    }
}

impl ResistModel {
    pub fn nominal_threshold(&self) -> f64 {
        match *self {
            Self::ConstantThreshold { threshold } => threshold,
            Self::Sigmoid { threshold, .. } => threshold,
            Self::VariableThreshold { base_threshold, .. } => base_threshold,
        }
    }

    pub fn effective_threshold_at(&self, local_imax: f64, grad_mag: f64) -> f64 {
        match *self {
            Self::ConstantThreshold { threshold } => threshold,
            Self::Sigmoid { threshold, .. } => threshold,
            Self::VariableThreshold {
                base_threshold,
                imax_coeff,
                slope_coeff,
            } => (base_threshold + imax_coeff * (local_imax - 0.5) + slope_coeff * grad_mag)
                .clamp(0.05, 0.95),
        }
    }

    /// Apply hard binary thresholding (`0.0` or `1.0`) to an aerial image.
    pub fn apply_binary(&self, aerial: &[f64]) -> Vec<f64> {
        let th = self.nominal_threshold();
        aerial
            .iter()
            .map(|&v| if v >= th { 1.0 } else { 0.0 })
            .collect()
    }

    /// Apply differentiable sigmoid resist `sigmoid(steepness * (I - th))` and return `(Z, dZ/dI)`.
    pub fn apply_sigmoid(&self, aerial: &[f64], default_steepness: f64) -> (Vec<f64>, Vec<f64>) {
        let (th, beta) = match *self {
            Self::Sigmoid {
                threshold,
                steepness,
            } => (threshold, steepness),
            _ => (self.nominal_threshold(), default_steepness),
        };
        let mut z = Vec::with_capacity(aerial.len());
        let mut dz = Vec::with_capacity(aerial.len());
        for &i_val in aerial {
            let arg = (beta * (i_val - th)).clamp(-40.0, 40.0);
            let s = 1.0 / (1.0 + (-arg).exp());
            z.push(s);
            dz.push(beta * s * (1.0 - s));
        }
        (z, dz)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ProcessCorner {
    pub name: String,
    pub dose_scale: f64,
    pub defocus_nm: f64,
}

impl ProcessCorner {
    pub fn nominal() -> Self {
        Self {
            name: "nominal".into(),
            dose_scale: 1.0,
            defocus_nm: 0.0,
        }
    }

    pub fn default_window() -> Vec<Self> {
        vec![
            Self::nominal(),
            Self {
                name: "outer_overdose".into(),
                dose_scale: 1.05,
                defocus_nm: 0.0,
            },
            Self {
                name: "inner_defocus_underdose".into(),
                dose_scale: 0.95,
                defocus_nm: 45.0,
            },
        ]
    }
}

/// Complete physical configuration for computational lithography optical & resist simulation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpticalParams {
    pub model_kind: OpticalModelKind,
    pub wavelength_nm: f64,
    pub na: f64,
    pub immersion_index: f64,
    pub source: SourceShape,
    pub source_grid_half_samples: usize,
    pub num_socs_kernels: usize,
    pub gaussian_sigma_nm: f64,
    pub resist: ResistModel,
    pub process_corners: Vec<ProcessCorner>,
}

impl Default for OpticalParams {
    fn default() -> Self {
        Self::arf_193_immersion()
    }
}

impl OpticalParams {
    /// ArF 193 nm immersion (NA 1.35, annular illumination) — modern sub-45nm DUV teaching preset.
    pub fn arf_193_immersion() -> Self {
        Self {
            model_kind: OpticalModelKind::HopkinsSocs,
            wavelength_nm: 193.0,
            na: 1.35,
            immersion_index: 1.44,
            source: SourceShape::Annular {
                sigma_in: 0.55,
                sigma_out: 0.85,
            },
            source_grid_half_samples: 6,
            num_socs_kernels: 12,
            gaussian_sigma_nm: 28.0,
            resist: ResistModel::ConstantThreshold { threshold: 0.30 },
            process_corners: ProcessCorner::default_window(),
        }
    }

    /// ArF 193 nm dry lithography (NA 0.85, conventional illumination) — SKY130 / 65-130nm preset.
    pub fn arf_193_dry() -> Self {
        Self {
            model_kind: OpticalModelKind::HopkinsSocs,
            wavelength_nm: 193.0,
            na: 0.85,
            immersion_index: 1.0,
            source: SourceShape::Conventional { sigma: 0.75 },
            source_grid_half_samples: 6,
            num_socs_kernels: 10,
            gaussian_sigma_nm: 38.0,
            resist: ResistModel::ConstantThreshold { threshold: 0.25 },
            process_corners: vec![
                ProcessCorner::nominal(),
                ProcessCorner {
                    name: "outer_overdose".into(),
                    dose_scale: 1.05,
                    defocus_nm: 0.0,
                },
                ProcessCorner {
                    name: "inner_defocus_underdose".into(),
                    dose_scale: 0.95,
                    defocus_nm: 80.0,
                },
            ],
        }
    }

    /// KrF 248 nm (NA 0.70) preset — matches classic 130-180nm SKY130 node scale.
    pub fn krf_248() -> Self {
        Self {
            model_kind: OpticalModelKind::HopkinsSocs,
            wavelength_nm: 248.0,
            na: 0.70,
            immersion_index: 1.0,
            source: SourceShape::Conventional { sigma: 0.70 },
            source_grid_half_samples: 5,
            num_socs_kernels: 10,
            gaussian_sigma_nm: 55.0,
            resist: ResistModel::ConstantThreshold { threshold: 0.28 },
            process_corners: vec![
                ProcessCorner::nominal(),
                ProcessCorner {
                    name: "outer_overdose".into(),
                    dose_scale: 1.05,
                    defocus_nm: 0.0,
                },
                ProcessCorner {
                    name: "inner_defocus_underdose".into(),
                    dose_scale: 0.95,
                    defocus_nm: 120.0,
                },
            ],
        }
    }

    /// Fast Gaussian PSF teaching preset for instant classroom experiments.
    pub fn gaussian_teaching() -> Self {
        Self {
            model_kind: OpticalModelKind::Gaussian,
            wavelength_nm: 193.0,
            na: 1.35,
            immersion_index: 1.44,
            source: SourceShape::Conventional { sigma: 0.75 },
            source_grid_half_samples: 4,
            num_socs_kernels: 1,
            gaussian_sigma_nm: 32.0,
            resist: ResistModel::ConstantThreshold { threshold: 0.45 },
            process_corners: vec![
                ProcessCorner::nominal(),
                ProcessCorner {
                    name: "outer_overdose".into(),
                    dose_scale: 1.06,
                    defocus_nm: 0.0,
                },
                ProcessCorner {
                    name: "inner_underdose".into(),
                    dose_scale: 0.94,
                    defocus_nm: 0.0,
                },
            ],
        }
    }

    pub fn from_preset(name: &str) -> Result<Self> {
        match name.to_ascii_lowercase().as_str() {
            "arf_193_immersion" | "193i" | "duv_immersion" => Ok(Self::arf_193_immersion()),
            "arf_193_dry" | "193dry" => Ok(Self::arf_193_dry()),
            "krf_248" | "248" | "sky130" => Ok(Self::krf_248()),
            "gaussian" | "gaussian_teaching" => Ok(Self::gaussian_teaching()),
            _ => Err(NanoOpcError::InvalidParameter(format!(
                "unknown optical preset '{name}'. Expected: arf_193_immersion, arf_193_dry, krf_248, gaussian"
            ))),
        }
    }

    /// Discrete illumination coordinates and weights used by the Abbe and Hopkins/SOCS models.
    pub fn sampled_illumination(&self) -> Vec<(f64, f64, f64)> {
        self.source.sample_points(self.source_grid_half_samples)
    }

    pub fn validate(&self) -> Result<()> {
        if !self.wavelength_nm.is_finite() || self.wavelength_nm <= 0.0 {
            return Err(NanoOpcError::InvalidParameter(
                "wavelength_nm must be positive".into(),
            ));
        }
        if !self.na.is_finite() || self.na <= 0.0 {
            return Err(NanoOpcError::InvalidParameter("na must be positive".into()));
        }
        if self.na > self.immersion_index + 1e-6 {
            return Err(NanoOpcError::InvalidParameter(format!(
                "NA ({}) cannot exceed immersion_index ({})",
                self.na, self.immersion_index
            )));
        }
        if self.num_socs_kernels == 0 {
            return Err(NanoOpcError::InvalidParameter(
                "num_socs_kernels must be >= 1".into(),
            ));
        }
        Ok(())
    }
}

/// Sparse Fourier-domain coherent kernel $\hat{\Phi}_k$ stored only on non-zero pupil bins.
#[derive(Debug, Clone)]
pub struct SparseFreqKernel {
    pub eigenvalue: f64,
    /// `(flat_fft_index, complex_value)`
    pub entries: Vec<(usize, Complex64)>,
}

/// Precomputed optical operator for a specific `(GridSpec, defocus_nm, dose_scale)`.
/// Supports blazing-fast SOCS, Abbe, and Gaussian forward simulation AND exact analytical adjoint (VJP).
pub struct CompiledOpticalCorner {
    pub corner: ProcessCorner,
    pub model_kind: OpticalModelKind,
    pub kernels: Vec<SparseFreqKernel>,
    pub total_energy: f64,
    pub retained_energy: f64,
    pub eigenvalues: Vec<f64>,
    /// Source preview points `(sx, sy, weight)` for GUI pupil/source visualization.
    pub source_points: Vec<(f64, f64, f64)>,
}

/// Complete compiled optical simulator bound to a `GridSpec`, caching FFT plans & per-corner kernels.
pub struct OpticalSimulator {
    pub grid: GridSpec,
    pub params: OpticalParams,
    pub fft: Fft2dEngine,
    pub corners: Vec<CompiledOpticalCorner>,
}

fn pupil_value(
    fx: f64,
    fy: f64,
    fc: f64,
    wavelength_nm: f64,
    n_imm: f64,
    defocus_nm: f64,
) -> Option<Complex64> {
    let f = fx.hypot(fy);
    if f > fc + 1e-12 {
        return None;
    }
    if defocus_nm.abs() < 1e-9 {
        return Some(Complex64::new(1.0, 0.0));
    }
    let sin_theta = (wavelength_nm * f / n_imm).min(0.999999);
    let cos_theta = (1.0 - sin_theta * sin_theta).sqrt();
    let opd = n_imm * defocus_nm * (1.0 - cos_theta);
    let phase = 2.0 * PI * opd / wavelength_nm;
    Some(Complex64::from_polar(1.0, phase))
}

/// Hermitian eigen-decomposition of $G \in \mathbb{C}^{S \times S}$ via its exact $2S \times 2S$
/// real symmetric embedding, returning `(eigenvalue, unit_complex_eigenvector)` sorted descending.
fn hermitian_eigen_top_k(gram: &[Complex64], s: usize, max_k: usize) -> Vec<(f64, Vec<Complex64>)> {
    if s == 0 {
        return Vec::new();
    }
    let dim = 2 * s;
    let mut h_real = DMatrix::<f64>::zeros(dim, dim);
    for r in 0..s {
        for c in 0..s {
            let g = gram[r * s + c];
            h_real[(r, c)] = g.re;
            h_real[(r, s + c)] = -g.im;
            h_real[(s + r, c)] = g.im;
            h_real[(s + r, s + c)] = g.re;
        }
    }
    let sym = h_real.symmetric_eigen();
    let mut order: Vec<usize> = (0..dim).collect();
    order.sort_by(|&a, &b| sym.eigenvalues[b].total_cmp(&sym.eigenvalues[a]));

    let mut accepted_vals: Vec<f64> = Vec::with_capacity(max_k.min(s));
    let mut accepted_vecs: Vec<Vec<Complex64>> = Vec::with_capacity(max_k.min(s));

    for idx in order {
        let lam = sym.eigenvalues[idx];
        if lam <= 1e-12 || accepted_vals.len() >= max_k.min(s) {
            break;
        }
        let mut v: Vec<Complex64> = (0..s)
            .map(|i| Complex64::new(sym.eigenvectors[(i, idx)], sym.eigenvectors[(s + i, idx)]))
            .collect();

        // Modified Gram-Schmidt against previously accepted complex eigenvectors to deduplicate pairs
        for prev in &accepted_vecs {
            let dot: Complex64 = prev.iter().zip(v.iter()).map(|(p, x)| p.conj() * x).sum();
            for (x, p) in v.iter_mut().zip(prev.iter()) {
                *x -= dot * p;
            }
        }
        let norm = v.iter().map(|c| c.norm_sqr()).sum::<f64>().sqrt();
        if norm > 0.35 {
            for c in &mut v {
                *c /= norm;
            }
            accepted_vals.push(lam);
            accepted_vecs.push(v);
        }
    }

    accepted_vals.into_iter().zip(accepted_vecs).collect()
}

/// Compile a single process corner into exact Fourier-domain coherent kernels.
fn compile_corner(
    grid: &GridSpec,
    params: &OpticalParams,
    corner: &ProcessCorner,
) -> CompiledOpticalCorner {
    let nx = grid.nx;
    let ny = grid.ny;
    let df_x = 1.0 / (nx as f64 * grid.pixel_nm);
    let df_y = 1.0 / (ny as f64 * grid.pixel_nm);

    match params.model_kind {
        OpticalModelKind::Gaussian => {
            // Exact continuous Gaussian PSF in Fourier domain: H(f) = exp(-2 * pi^2 * sigma^2 * |f|^2)
            // Note: we store a single coherent-like linear kernel evaluated linearly in `simulate_corner`.
            let sigma = params.gaussian_sigma_nm.max(1.0);
            let factor = -2.0 * PI * PI * sigma * sigma;
            let mut entries = Vec::new();
            for iy in 0..ny {
                let fy = fft_freq_index(iy, ny) * df_y;
                for ix in 0..nx {
                    let fx = fft_freq_index(ix, nx) * df_x;
                    let w = (factor * (fx * fx + fy * fy)).exp();
                    if w > 1e-6 {
                        entries.push((iy * nx + ix, Complex64::new(w, 0.0)));
                    }
                }
            }
            CompiledOpticalCorner {
                corner: corner.clone(),
                model_kind: OpticalModelKind::Gaussian,
                kernels: vec![SparseFreqKernel {
                    eigenvalue: 1.0,
                    entries,
                }],
                total_energy: 1.0,
                retained_energy: 1.0,
                eigenvalues: vec![1.0],
                source_points: vec![(0.0, 0.0, 1.0)],
            }
        }
        OpticalModelKind::Abbe => {
            let fc = params.na / params.wavelength_nm;
            let source_pts = params.sampled_illumination();
            let mut kernels = Vec::with_capacity(source_pts.len());
            let mut eigenvalues = Vec::with_capacity(source_pts.len());
            let mut total_e = 0.0;

            for &(sx, sy, w) in &source_pts {
                let sfx = sx * fc;
                let sfy = sy * fc;
                let mut entries = Vec::new();
                for iy in 0..ny {
                    let fy = fft_freq_index(iy, ny) * df_y;
                    for ix in 0..nx {
                        let fx = fft_freq_index(ix, nx) * df_x;
                        if let Some(p) = pupil_value(
                            fx + sfx,
                            fy + sfy,
                            fc,
                            params.wavelength_nm,
                            params.immersion_index,
                            corner.defocus_nm,
                        ) {
                            entries.push((iy * nx + ix, p));
                        }
                    }
                }
                total_e += w;
                eigenvalues.push(w);
                kernels.push(SparseFreqKernel {
                    eigenvalue: w,
                    entries,
                });
            }

            CompiledOpticalCorner {
                corner: corner.clone(),
                model_kind: OpticalModelKind::Abbe,
                kernels,
                total_energy: total_e,
                retained_energy: total_e,
                eigenvalues,
                source_points: source_pts,
            }
        }
        OpticalModelKind::HopkinsSocs => {
            // Dual-space exact Hopkins TCC SVD:
            // Columns of A are sqrt(w_m) * P(f + s_m) on active frequency bins.
            // Eigen-decomposition of SxS Gram matrix G = A^H A recovers the exact SOCS kernels!
            let fc = params.na / params.wavelength_nm;
            let f_max = fc * (1.0 + params.source.max_sigma()) + 1e-12;
            let source_pts = params.sampled_illumination();
            let s = source_pts.len();

            // Collect active frequency bins within (1 + sigma_max) * fc
            let mut active_bins: Vec<(usize, f64, f64)> = Vec::new();
            for iy in 0..ny {
                let fy = fft_freq_index(iy, ny) * df_y;
                if fy.abs() > f_max {
                    continue;
                }
                for ix in 0..nx {
                    let fx = fft_freq_index(ix, nx) * df_x;
                    if fx.hypot(fy) <= f_max {
                        active_bins.push((iy * nx + ix, fx, fy));
                    }
                }
            }
            let mf = active_bins.len();
            if mf == 0 {
                return CompiledOpticalCorner {
                    corner: corner.clone(),
                    model_kind: OpticalModelKind::HopkinsSocs,
                    kernels: vec![SparseFreqKernel {
                        eigenvalue: 1.0,
                        entries: vec![(0, Complex64::new(1.0, 0.0))],
                    }],
                    total_energy: 1.0,
                    retained_energy: 1.0,
                    eigenvalues: vec![1.0],
                    source_points: source_pts,
                };
            }

            // Build A (mf x s) stored column-major: col[m] has length mf.
            let cols: Vec<Vec<Complex64>> = source_pts
                .par_iter()
                .map(|&(sx, sy, w)| {
                    let sw = w.sqrt();
                    let sfx = sx * fc;
                    let sfy = sy * fc;
                    active_bins
                        .iter()
                        .map(|&(_, fx, fy)| {
                            pupil_value(
                                fx + sfx,
                                fy + sfy,
                                fc,
                                params.wavelength_nm,
                                params.immersion_index,
                                corner.defocus_nm,
                            )
                            .map(|p| p * sw)
                            .unwrap_or_else(|| Complex64::new(0.0, 0.0))
                        })
                        .collect()
                })
                .collect();

            // Build Hermitian Gram matrix G = A^H A (s x s)
            let mut gram = vec![Complex64::new(0.0, 0.0); s * s];
            let mut total_energy = 0.0;
            for r in 0..s {
                for c in r..s {
                    let dot: Complex64 = cols[r]
                        .iter()
                        .zip(cols[c].iter())
                        .map(|(a, b)| a.conj() * b)
                        .sum();
                    gram[r * s + c] = dot;
                    gram[c * s + r] = dot.conj();
                    if r == c {
                        total_energy += dot.re;
                    }
                }
            }

            let eigenpairs = hermitian_eigen_top_k(&gram, s, params.num_socs_kernels);
            let mut kernels = Vec::with_capacity(eigenpairs.len());
            let mut eigenvalues = Vec::with_capacity(eigenpairs.len());
            let mut retained_energy = 0.0;

            for (lam, v) in eigenpairs {
                retained_energy += lam;
                eigenvalues.push(lam);
                let inv_sqrt_lam = 1.0 / lam.sqrt();
                let mut entries = Vec::with_capacity(mf);
                for (row_idx, &(fft_idx, _, _)) in active_bins.iter().enumerate() {
                    let mut sum = Complex64::new(0.0, 0.0);
                    for m in 0..s {
                        sum += cols[m][row_idx] * v[m];
                    }
                    let val = sum * inv_sqrt_lam;
                    if val.norm_sqr() > 1e-18 {
                        entries.push((fft_idx, val));
                    }
                }
                kernels.push(SparseFreqKernel {
                    eigenvalue: lam,
                    entries,
                });
            }

            CompiledOpticalCorner {
                corner: corner.clone(),
                model_kind: OpticalModelKind::HopkinsSocs,
                kernels,
                total_energy,
                retained_energy,
                eigenvalues,
                source_points: source_pts,
            }
        }
    }
}

/// Cached forward outputs for a corner, enabling zero-recomputation exact analytical adjoint VJP.
pub struct ForwardCache {
    pub aerial_image: Vec<f64>,
    pub coherent_fields: Vec<Vec<Complex64>>,
}

impl OpticalSimulator {
    pub fn new(grid: GridSpec, params: OpticalParams) -> Result<Self> {
        params.validate()?;
        let corners_spec = if params.process_corners.is_empty() {
            vec![ProcessCorner::nominal()]
        } else {
            params.process_corners.clone()
        };
        let fft = Fft2dEngine::new(grid.nx, grid.ny);
        let corners: Vec<CompiledOpticalCorner> = corners_spec
            .iter()
            .map(|c| compile_corner(&grid, &params, c))
            .collect();
        Ok(Self {
            grid,
            params,
            fft,
            corners,
        })
    }

    pub fn nominal_corner(&self) -> &CompiledOpticalCorner {
        self.corners
            .iter()
            .find(|c| c.corner.name == "nominal")
            .unwrap_or(&self.corners[0])
    }

    /// Compute aerial image AND coherent fields for a specific compiled corner.
    pub fn forward_corner_cached(&self, mask: &[f64], corner_idx: usize) -> ForwardCache {
        let compiled = &self.corners[corner_idx];
        let n = self.grid.len();
        debug_assert_eq!(mask.len(), n);
        let mask_fft = self.fft.forward_real(mask);
        let dose = compiled.corner.dose_scale;

        match compiled.model_kind {
            OpticalModelKind::Gaussian => {
                let mut filtered = vec![Complex64::new(0.0, 0.0); n];
                for &(idx, w) in &compiled.kernels[0].entries {
                    filtered[idx] = mask_fft[idx] * w;
                }
                let spatial = self.fft.inverse_complex(&filtered);
                let aerial_image: Vec<f64> =
                    spatial.iter().map(|c| (c.re * dose).max(0.0)).collect();
                ForwardCache {
                    aerial_image,
                    coherent_fields: vec![spatial],
                }
            }
            OpticalModelKind::HopkinsSocs | OpticalModelKind::Abbe => {
                let coherent_fields: Vec<Vec<Complex64>> = compiled
                    .kernels
                    .par_iter()
                    .map(|k| {
                        let mut filtered = vec![Complex64::new(0.0, 0.0); n];
                        for &(idx, phi) in &k.entries {
                            filtered[idx] = mask_fft[idx] * phi;
                        }
                        self.fft.inverse_complex(&filtered)
                    })
                    .collect();

                let mut aerial_image = vec![0.0f64; n];
                for (k, field) in compiled.kernels.iter().zip(coherent_fields.iter()) {
                    let w = k.eigenvalue * dose;
                    for (acc, c) in aerial_image.iter_mut().zip(field.iter()) {
                        *acc += w * c.norm_sqr();
                    }
                }
                ForwardCache {
                    aerial_image,
                    coherent_fields,
                }
            }
        }
    }

    /// Forward aerial image simulation for a specific corner index.
    pub fn simulate_corner(&self, mask: &[f64], corner_idx: usize) -> Vec<f64> {
        self.forward_corner_cached(mask, corner_idx).aerial_image
    }

    /// Forward aerial image simulation at the nominal process corner.
    pub fn simulate_nominal(&self, mask: &[f64]) -> Vec<f64> {
        self.simulate_corner(mask, 0)
    }

    /// Exact analytical adjoint (Vector-Jacobian Product):
    /// Given `grad_aerial = dL / dI` and `cache` from `forward_corner_cached`, computes `dL / dM`
    /// in $O(K N \log N)$ via multi-threaded FFTs.
    pub fn adjoint_from_cache(
        &self,
        corner_idx: usize,
        cache: &ForwardCache,
        grad_aerial: &[f64],
    ) -> Vec<f64> {
        let compiled = &self.corners[corner_idx];
        let n = self.grid.len();
        let dose = compiled.corner.dose_scale;

        match compiled.model_kind {
            OpticalModelKind::Gaussian => {
                let g_fft = self.fft.forward_real(grad_aerial);
                let mut acc = vec![Complex64::new(0.0, 0.0); n];
                for &(idx, w) in &compiled.kernels[0].entries {
                    acc[idx] = g_fft[idx] * w.conj() * dose;
                }
                let spatial = self.fft.inverse_complex(&acc);
                spatial.into_iter().map(|c| c.re).collect()
            }
            OpticalModelKind::HopkinsSocs | OpticalModelKind::Abbe => {
                // Exact VJP: dL/dM = Re( IFFT( sum_k 2 * dose * mu_k * conj(Phi_k) * FFT(g_I * E_k) ) )
                let partial_spectra: Vec<Vec<(usize, Complex64)>> = compiled
                    .kernels
                    .par_iter()
                    .zip(cache.coherent_fields.par_iter())
                    .map(|(k, e_k)| {
                        let weighted: Vec<Complex64> = grad_aerial
                            .iter()
                            .zip(e_k.iter())
                            .map(|(&g, &e)| e * g)
                            .collect();
                        let w_fft = self.fft.forward_complex(&weighted);
                        let scale = 2.0 * dose * k.eigenvalue;
                        k.entries
                            .iter()
                            .map(|&(idx, phi)| (idx, w_fft[idx] * phi.conj() * scale))
                            .collect()
                    })
                    .collect();

                let mut total_spec = vec![Complex64::new(0.0, 0.0); n];
                for entries in partial_spectra {
                    for (idx, val) in entries {
                        total_spec[idx] += val;
                    }
                }
                let spatial = self.fft.inverse_complex(&total_spec);
                spatial.into_iter().map(|c| c.re).collect()
            }
        }
    }

    /// Convenience helper combining forward + exact adjoint for custom optimizers / Python SDK.
    pub fn adjoint_corner(&self, mask: &[f64], corner_idx: usize, grad_aerial: &[f64]) -> Vec<f64> {
        let cache = self.forward_corner_cached(mask, corner_idx);
        self.adjoint_from_cache(corner_idx, &cache, grad_aerial)
    }

    /// Export compiled SOCS kernels for inspection or JSON interchange.
    pub fn socs_summary(&self, corner_idx: usize) -> SocsSummary {
        let c = &self.corners[corner_idx];
        SocsSummary {
            corner_name: c.corner.name.clone(),
            model_kind: c.model_kind,
            num_kernels: c.kernels.len(),
            total_energy: c.total_energy,
            retained_energy: c.retained_energy,
            energy_ratio: if c.total_energy > 0.0 {
                c.retained_energy / c.total_energy
            } else {
                1.0
            },
            eigenvalues: c.eigenvalues.clone(),
            source_points: c.source_points.clone(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SocsSummary {
    pub corner_name: String,
    pub model_kind: OpticalModelKind,
    pub num_kernels: usize,
    pub total_energy: f64,
    pub retained_energy: f64,
    pub energy_ratio: f64,
    pub eigenvalues: Vec<f64>,
    pub source_points: Vec<(f64, f64, f64)>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::PolygonNm;
    use crate::layout_io::BoundsNm;
    use crate::raster::rasterize_polygons;

    #[test]
    fn clear_field_intensity_equals_one_and_socs_matches_abbe() {
        let roi = BoundsNm {
            min_x: 0.0,
            min_y: 0.0,
            max_x: 240.0,
            max_y: 240.0,
        };
        let grid = GridSpec::from_roi(roi, 8.0, 80.0).unwrap();
        let clear_mask = vec![1.0; grid.len()];

        let mut p_abbe = OpticalParams::arf_193_immersion();
        p_abbe.model_kind = OpticalModelKind::Abbe;
        p_abbe.source_grid_half_samples = 4;

        let mut p_socs = p_abbe.clone();
        p_socs.model_kind = OpticalModelKind::HopkinsSocs;
        p_socs.num_socs_kernels = 64; // full rank

        let sim_abbe = OpticalSimulator::new(grid, p_abbe).unwrap();
        let sim_socs = OpticalSimulator::new(grid, p_socs).unwrap();
        let samples = sim_socs.params.sampled_illumination();
        assert_eq!(sim_abbe.socs_summary(0).source_points, samples);
        assert_eq!(sim_socs.socs_summary(0).source_points, samples);

        let i_clear = sim_socs.simulate_nominal(&clear_mask);
        assert!(
            (i_clear[0] - 1.0).abs() < 1e-9,
            "clear field = {}",
            i_clear[0]
        );

        let poly = vec![PolygonNm::rect(60.0, 40.0, 160.0, 200.0)];
        let mask = rasterize_polygons(&poly, &grid, 2);

        // Compare both nominal (0 nm) and defocused corner (index 2, 45 nm defocus)!
        for corner_idx in [0, 2] {
            let a = sim_abbe.simulate_corner(&mask, corner_idx);
            let s = sim_socs.simulate_corner(&mask, corner_idx);
            let max_diff = a
                .iter()
                .zip(s.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f64, f64::max);
            assert!(
                max_diff < 1e-9,
                "corner {corner_idx}: SOCS full-rank vs Abbe max_diff = {max_diff}"
            );
        }
    }

    #[test]
    fn analytical_adjoint_matches_finite_differences() {
        let roi = BoundsNm {
            min_x: 0.0,
            min_y: 0.0,
            max_x: 120.0,
            max_y: 120.0,
        };
        let grid = GridSpec::from_roi(roi, 8.0, 40.0).unwrap();

        for kind in [
            OpticalModelKind::HopkinsSocs,
            OpticalModelKind::Abbe,
            OpticalModelKind::Gaussian,
        ] {
            let mut params = OpticalParams::arf_193_immersion();
            params.model_kind = kind;
            params.source_grid_half_samples = 3;
            params.num_socs_kernels = 8;
            let sim = OpticalSimulator::new(grid, params).unwrap();

            let mask: Vec<f64> = (0..grid.len())
                .map(|i| 0.2 + 0.6 * (((i * 17) % 97) as f64 / 97.0))
                .collect();
            let weights: Vec<f64> = (0..grid.len()).map(|i| (i as f64 * 0.13).sin()).collect();

            let cache = sim.forward_corner_cached(&mask, 0);
            let grad = sim.adjoint_from_cache(0, &cache, &weights);

            let eps = 1e-6;
            for &probe in &[0, 17, grid.len() / 2, grid.len() - 5] {
                let mut m_plus = mask.clone();
                let mut m_minus = mask.clone();
                m_plus[probe] += eps;
                m_minus[probe] -= eps;
                let i_plus = sim.simulate_corner(&m_plus, 0);
                let i_minus = sim.simulate_corner(&m_minus, 0);
                let l_plus: f64 = i_plus.iter().zip(&weights).map(|(a, w)| a * w).sum();
                let l_minus: f64 = i_minus.iter().zip(&weights).map(|(a, w)| a * w).sum();
                let fd = (l_plus - l_minus) / (2.0 * eps);
                let err = (grad[probe] - fd).abs();
                assert!(
                    err < 1e-7,
                    "kind={kind:?} probe={probe}: adjoint={} fd={} err={err}",
                    grad[probe],
                    fd
                );
            }
        }
    }
}
