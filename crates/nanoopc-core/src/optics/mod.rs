pub mod fft2d;

use std::f64::consts::PI;
use std::sync::Arc;

use nalgebra::DMatrix;
use num_complex::Complex64;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::error::{NanoOpcError, Result};
use crate::optics::fft2d::{
    Fft2dEngine, RealBandLimitedSpectrum, fft_freq_index, next_even_5_smooth,
};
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

/// Pre-remapped sparse kernel entry on the compact band-limited sub-grid:
/// `(sub_flat_idx, full_ix, full_iy, box_idx, phi_val)`.
pub type SubKernelEntry = (usize, usize, usize, usize, Complex64);

/// Exact band-limited sub-grid plan for partially coherent imaging (Hopkins SOCS / Abbe).
///
/// Because every coherent kernel $\hat{\Phi}_k(f)$ vanishes outside $|k_x| \le K_x$,
/// $|k_y| \le K_y$, both the intensity $I = \sum_k \mu_k |E_k|^2$ and the adjoint frequency
/// products $\mathcal{F}(g \cdot E_k)$ restricted to $[-K_y, K_y] \times [-K_x, K_x]$ are
/// algebraically identical (zero aliasing, $< 10^{-13}$ error) when the per-kernel transforms
/// run on a compact sub-grid of size $(N_y^{(s)}, N_x^{(s)})$ satisfying
/// $N_y^{(s)} \ge 4 K_y + 1$ and $N_x^{(s)} \ge 4 K_x + 1$ with $N_y^{(s)} \le N_y$, $N_x^{(s)} \le N_x$.
pub struct BandLimitedPlan {
    pub max_kx: usize,
    pub max_ky: usize,
    pub sub_nx: usize,
    pub sub_ny: usize,
    pub sub_fft: Fft2dEngine,
    /// Per-kernel sparse entries mapped onto the sub-grid and compact frequency box.
    pub sub_kernels: Vec<Vec<SubKernelEntry>>,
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
    /// Optional exact band-limited sub-grid plan (shared across same-defocus corners).
    pub band_limited: Option<Arc<BandLimitedPlan>>,
}

/// Complete compiled optical simulator bound to a `GridSpec`, caching FFT plans & per-corner kernels.
pub struct OpticalSimulator {
    pub grid: GridSpec,
    pub params: OpticalParams,
    pub fft: Fft2dEngine,
    pub corners: Vec<CompiledOpticalCorner>,
    /// For each corner `i`, index of the earliest corner `j <= i` with identical defocus/model.
    corner_base: Vec<usize>,
    /// `dose_scale[i] / dose_scale[corner_base[i]]` when `corner_base[i] != i`.
    corner_dose_ratio: Vec<f64>,
}

fn build_band_limited_plan(
    grid: &GridSpec,
    kernels: &[SparseFreqKernel],
) -> Option<Arc<BandLimitedPlan>> {
    let nx = grid.nx;
    let ny = grid.ny;
    if kernels.is_empty() || nx < 4 || ny < 4 {
        return None;
    }

    let mut max_kx = 0usize;
    let mut max_ky = 0usize;
    for k in kernels {
        for &(idx, _) in &k.entries {
            let iy = idx / nx;
            let ix = idx % nx;
            let sx = if ix <= nx / 2 { ix } else { nx - ix };
            let sy = if iy <= ny / 2 { iy } else { ny - iy };
            if sx > max_kx {
                max_kx = sx;
            }
            if sy > max_ky {
                max_ky = sy;
            }
        }
    }

    let sub_nx = next_even_5_smooth(4 * max_kx + 1);
    let sub_ny = next_even_5_smooth(4 * max_ky + 1);
    // Exact zero-aliasing condition: 4*K + 1 <= sub_N <= N (which also guarantees 2*K < N/2).
    if sub_nx > nx || sub_ny > ny || sub_nx * sub_ny * 3 >= nx * ny * 2 {
        return None;
    }

    let box_w = 2 * max_kx + 1;
    let mut sub_kernels = Vec::with_capacity(kernels.len());
    for k in kernels {
        let mut entries = Vec::with_capacity(k.entries.len());
        for &(idx, phi) in &k.entries {
            let full_iy = idx / nx;
            let full_ix = idx % nx;
            let signed_x: isize = if full_ix <= nx / 2 {
                full_ix as isize
            } else {
                full_ix as isize - nx as isize
            };
            let signed_y: isize = if full_iy <= ny / 2 {
                full_iy as isize
            } else {
                full_iy as isize - ny as isize
            };
            let sub_ix = if signed_x >= 0 {
                signed_x as usize
            } else {
                (sub_nx as isize + signed_x) as usize
            };
            let sub_iy = if signed_y >= 0 {
                signed_y as usize
            } else {
                (sub_ny as isize + signed_y) as usize
            };
            let box_x = (signed_x + max_kx as isize) as usize;
            let box_y = (signed_y + max_ky as isize) as usize;
            entries.push((
                sub_iy * sub_nx + sub_ix,
                full_ix,
                full_iy,
                box_y * box_w + box_x,
                phi,
            ));
        }
        sub_kernels.push(entries);
    }

    Some(Arc::new(BandLimitedPlan {
        max_kx,
        max_ky,
        sub_nx,
        sub_ny,
        sub_fft: Fft2dEngine::new(sub_nx, sub_ny),
        sub_kernels,
    }))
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
                band_limited: None,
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

            let band_limited = build_band_limited_plan(grid, &kernels);
            CompiledOpticalCorner {
                corner: corner.clone(),
                model_kind: OpticalModelKind::Abbe,
                kernels,
                total_energy: total_e,
                retained_energy: total_e,
                eigenvalues,
                source_points: source_pts,
                band_limited,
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
                    band_limited: None,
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

            let band_limited = build_band_limited_plan(grid, &kernels);
            CompiledOpticalCorner {
                corner: corner.clone(),
                model_kind: OpticalModelKind::HopkinsSocs,
                kernels,
                total_energy,
                retained_energy,
                eigenvalues,
                source_points: source_pts,
                band_limited,
            }
        }
    }
}

/// Cached forward outputs for a corner, enabling zero-recomputation exact analytical adjoint VJP.
pub struct ForwardCache {
    pub aerial_image: Vec<f64>,
    /// Coherent fields on either the compact band-limited sub-grid (when active) or the full grid.
    pub coherent_fields: Vec<Vec<Complex64>>,
    pub is_band_limited: bool,
}

/// Result of a fused multi-corner differentiable lithography loss + exact analytical adjoint step.
pub struct LithoLossGradOutput {
    pub loss: f64,
    pub grad_mask: Vec<f64>,
    pub nominal_intensity: Vec<f64>,
    pub nominal_resist: Vec<f64>,
    pub nominal_resist_derivative: Vec<f64>,
    pub outer_resist: Option<Vec<f64>>,
    pub inner_resist: Option<Vec<f64>>,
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

        let mut corners: Vec<CompiledOpticalCorner> = Vec::with_capacity(corners_spec.len());
        let mut corner_base = Vec::with_capacity(corners_spec.len());
        let mut corner_dose_ratio = Vec::with_capacity(corners_spec.len());

        for (i, c) in corners_spec.iter().enumerate() {
            if let Some(j) = (0..i).find(|&j| {
                (corners_spec[j].defocus_nm - c.defocus_nm).abs() < 1e-12
                    && corners_spec[j].dose_scale > 1e-12
                    && c.dose_scale > 0.0
            }) {
                let base = &corners[j];
                corners.push(CompiledOpticalCorner {
                    corner: c.clone(),
                    model_kind: base.model_kind,
                    kernels: base.kernels.clone(),
                    total_energy: base.total_energy,
                    retained_energy: base.retained_energy,
                    eigenvalues: base.eigenvalues.clone(),
                    source_points: base.source_points.clone(),
                    band_limited: base.band_limited.clone(),
                });
                corner_base.push(j);
                corner_dose_ratio.push(c.dose_scale / corners_spec[j].dose_scale);
            } else {
                corners.push(compile_corner(&grid, &params, c));
                corner_base.push(i);
                corner_dose_ratio.push(1.0);
            }
        }

        Ok(Self {
            grid,
            params,
            fft,
            corners,
            corner_base,
            corner_dose_ratio,
        })
    }

    pub fn nominal_corner(&self) -> &CompiledOpticalCorner {
        self.corners
            .iter()
            .find(|c| c.corner.name == "nominal")
            .unwrap_or(&self.corners[0])
    }

    fn forward_band_limited_intensity_only(
        &self,
        compiled: &CompiledOpticalCorner,
        plan: &BandLimitedPlan,
        mask_spec: &RealBandLimitedSpectrum,
    ) -> Vec<f64> {
        let nx = self.grid.nx;
        let ny = self.grid.ny;
        let sub_nx = plan.sub_nx;
        let sub_ny = plan.sub_ny;
        let sub_n = sub_nx * sub_ny;
        let dose = compiled.corner.dose_scale;

        let i_sub = compiled
            .kernels
            .par_iter()
            .zip(plan.sub_kernels.par_iter())
            .fold(
                || {
                    (
                        plan.sub_fft.make_scratch(),
                        vec![Complex64::new(0.0, 0.0); sub_n],
                        vec![0.0f64; sub_n],
                    )
                },
                |(mut scratch, mut buf, mut acc), (k, entries)| {
                    buf.fill(Complex64::new(0.0, 0.0));
                    for &(sub_idx, full_ix, full_iy, _, phi) in entries {
                        buf[sub_idx] = mask_spec.get(full_ix, full_iy) * phi;
                    }
                    plan.sub_fft.inverse_in_place_seq(&mut buf, &mut scratch);
                    let w = k.eigenvalue * dose;
                    for (dst, c) in acc.iter_mut().zip(buf.iter()) {
                        *dst += w * c.norm_sqr();
                    }
                    (scratch, buf, acc)
                },
            )
            .map(|(_, _, acc)| acc)
            .reduce(
                || vec![0.0f64; sub_n],
                |mut a, b| {
                    for (x, y) in a.iter_mut().zip(b.iter()) {
                        *x += y;
                    }
                    a
                },
            );

        let mut sub_scratch = plan.sub_fft.make_scratch();
        let mut i_hat_sub = vec![Complex64::new(0.0, 0.0); sub_n];
        plan.sub_fft
            .forward_real_seq(&i_sub, &mut i_hat_sub, &mut sub_scratch);

        let kx_out = 2 * plan.max_kx;
        let ky_out = 2 * plan.max_ky;
        let scale = sub_n as f64 / (nx * ny) as f64;
        let mut cols_half = vec![Complex64::new(0.0, 0.0); (kx_out + 1) * ny];
        for kx in 0..=kx_out {
            let col_offset = kx * ny;
            for sy in -(ky_out as isize)..=(ky_out as isize) {
                let sub_iy = if sy >= 0 {
                    sy as usize
                } else {
                    (sub_ny as isize + sy) as usize
                };
                let full_iy = if sy >= 0 {
                    sy as usize
                } else {
                    (ny as isize + sy) as usize
                };
                cols_half[col_offset + full_iy] = i_hat_sub[sub_iy * sub_nx + kx] * scale;
            }
        }
        self.fft.inverse_bandlimited_to_real(&mut cols_half, kx_out)
    }

    fn forward_band_limited_with_spec(
        &self,
        compiled: &CompiledOpticalCorner,
        plan: &BandLimitedPlan,
        mask_spec: &RealBandLimitedSpectrum,
    ) -> ForwardCache {
        let nx = self.grid.nx;
        let ny = self.grid.ny;
        let sub_nx = plan.sub_nx;
        let sub_ny = plan.sub_ny;
        let sub_n = sub_nx * sub_ny;
        let dose = compiled.corner.dose_scale;

        let coherent_fields: Vec<Vec<Complex64>> = plan
            .sub_kernels
            .par_iter()
            .map_init(
                || plan.sub_fft.make_scratch(),
                |scratch, entries| {
                    let mut buf = vec![Complex64::new(0.0, 0.0); sub_n];
                    for &(sub_idx, full_ix, full_iy, _, phi) in entries {
                        buf[sub_idx] = mask_spec.get(full_ix, full_iy) * phi;
                    }
                    plan.sub_fft.inverse_in_place_seq(&mut buf, scratch);
                    buf
                },
            )
            .collect();

        let mut i_sub = vec![0.0f64; sub_n];
        for (k, field) in compiled.kernels.iter().zip(coherent_fields.iter()) {
            let w = k.eigenvalue * dose;
            for (acc, c) in i_sub.iter_mut().zip(field.iter()) {
                *acc += w * c.norm_sqr();
            }
        }

        let mut sub_scratch = plan.sub_fft.make_scratch();
        let mut i_hat_sub = vec![Complex64::new(0.0, 0.0); sub_n];
        plan.sub_fft
            .forward_real_seq(&i_sub, &mut i_hat_sub, &mut sub_scratch);

        let kx_out = 2 * plan.max_kx;
        let ky_out = 2 * plan.max_ky;
        let scale = sub_n as f64 / (nx * ny) as f64;
        let mut cols_half = vec![Complex64::new(0.0, 0.0); (kx_out + 1) * ny];
        for kx in 0..=kx_out {
            let col_offset = kx * ny;
            for sy in -(ky_out as isize)..=(ky_out as isize) {
                let sub_iy = if sy >= 0 {
                    sy as usize
                } else {
                    (sub_ny as isize + sy) as usize
                };
                let full_iy = if sy >= 0 {
                    sy as usize
                } else {
                    (ny as isize + sy) as usize
                };
                cols_half[col_offset + full_iy] = i_hat_sub[sub_iy * sub_nx + kx] * scale;
            }
        }

        let aerial_image = self.fft.inverse_bandlimited_to_real(&mut cols_half, kx_out);
        ForwardCache {
            aerial_image,
            coherent_fields,
            is_band_limited: true,
        }
    }

    fn forward_full_with_fft(
        &self,
        compiled: &CompiledOpticalCorner,
        mask_fft: &[Complex64],
    ) -> ForwardCache {
        let n = self.grid.len();
        let dose = compiled.corner.dose_scale;
        match compiled.model_kind {
            OpticalModelKind::Gaussian => {
                let mut filtered = vec![Complex64::new(0.0, 0.0); n];
                for &(idx, w) in &compiled.kernels[0].entries {
                    filtered[idx] = mask_fft[idx] * w;
                }
                self.fft.inverse_in_place(&mut filtered);
                let aerial_image: Vec<f64> =
                    filtered.iter().map(|c| (c.re * dose).max(0.0)).collect();
                ForwardCache {
                    aerial_image,
                    coherent_fields: vec![filtered],
                    is_band_limited: false,
                }
            }
            OpticalModelKind::HopkinsSocs | OpticalModelKind::Abbe => {
                let coherent_fields: Vec<Vec<Complex64>> = compiled
                    .kernels
                    .par_iter()
                    .map_init(
                        || self.fft.make_scratch(),
                        |scratch, k| {
                            let mut filtered = vec![Complex64::new(0.0, 0.0); n];
                            for &(idx, phi) in &k.entries {
                                filtered[idx] = mask_fft[idx] * phi;
                            }
                            self.fft.inverse_in_place_seq(&mut filtered, scratch);
                            filtered
                        },
                    )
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
                    is_band_limited: false,
                }
            }
        }
    }

    /// Compute aerial image AND coherent fields for a specific compiled corner.
    pub fn forward_corner_cached(&self, mask: &[f64], corner_idx: usize) -> ForwardCache {
        let compiled = &self.corners[corner_idx];
        debug_assert_eq!(mask.len(), self.grid.len());
        if let Some(plan) = &compiled.band_limited {
            let mask_spec = self.fft.forward_real_bandlimited(mask, plan.max_kx);
            return self.forward_band_limited_with_spec(compiled, plan, &mask_spec);
        }
        let mask_fft = self.fft.forward_real(mask);
        self.forward_full_with_fft(compiled, &mask_fft)
    }

    /// Simulate all configured process corners sharing one mask FFT and reusing identical-defocus corners.
    pub fn simulate_all_corners(&self, mask: &[f64]) -> Vec<Vec<f64>> {
        let num_corners = self.corners.len();
        debug_assert_eq!(mask.len(), self.grid.len());
        if num_corners == 0 {
            return Vec::new();
        }
        if num_corners == 1 {
            return vec![self.simulate_corner(mask, 0)];
        }

        // Compute at most one shared band-limited spectrum and/or one full FFT across all unique corners.
        let mut max_bl_kx: Option<usize> = None;
        let mut need_full_fft = false;
        for (i, c) in self.corners.iter().enumerate() {
            if self.corner_base[i] != i {
                continue;
            }
            if let Some(plan) = &c.band_limited {
                max_bl_kx = Some(max_bl_kx.map_or(plan.max_kx, |m| m.max(plan.max_kx)));
            } else {
                need_full_fft = true;
            }
        }

        let shared_bl = max_bl_kx.map(|kx| self.fft.forward_real_bandlimited(mask, kx));
        let shared_full = need_full_fft.then(|| self.fft.forward_real(mask));

        let mut aerials: Vec<Vec<f64>> = Vec::with_capacity(num_corners);
        for (i, c) in self.corners.iter().enumerate() {
            let base = self.corner_base[i];
            if base != i {
                let ratio = self.corner_dose_ratio[i];
                let derived: Vec<f64> = aerials[base].iter().map(|&v| v * ratio).collect();
                aerials.push(derived);
            } else if let (Some(plan), Some(spec)) = (&c.band_limited, &shared_bl) {
                aerials.push(self.forward_band_limited_intensity_only(c, plan, spec));
            } else {
                let mfft = shared_full.as_ref().expect("full fft computed");
                aerials.push(self.forward_full_with_fft(c, mfft).aerial_image);
            }
        }
        aerials
    }

    /// Forward aerial image simulation for a specific corner index.
    pub fn simulate_corner(&self, mask: &[f64], corner_idx: usize) -> Vec<f64> {
        let compiled = &self.corners[corner_idx];
        debug_assert_eq!(mask.len(), self.grid.len());
        if let Some(plan) = &compiled.band_limited {
            let mask_spec = self.fft.forward_real_bandlimited(mask, plan.max_kx);
            return self.forward_band_limited_intensity_only(compiled, plan, &mask_spec);
        }
        self.forward_corner_cached(mask, corner_idx).aerial_image
    }

    /// Forward aerial image simulation at the nominal process corner.
    pub fn simulate_nominal(&self, mask: &[f64]) -> Vec<f64> {
        self.simulate_corner(mask, 0)
    }

    /// Exact analytical adjoint (Vector-Jacobian Product):
    /// Given `grad_aerial = dL / dI` and `cache` from `forward_corner_cached`, computes `dL / dM`
    /// via exact band-limited sub-grid or multi-threaded full-grid FFTs.
    pub fn adjoint_from_cache(
        &self,
        corner_idx: usize,
        cache: &ForwardCache,
        grad_aerial: &[f64],
    ) -> Vec<f64> {
        let compiled = &self.corners[corner_idx];
        let n = self.grid.len();
        let nx = self.grid.nx;
        let ny = self.grid.ny;
        let dose = compiled.corner.dose_scale;

        if cache.is_band_limited
            && let Some(plan) = &compiled.band_limited
        {
            let sub_nx = plan.sub_nx;
            let sub_ny = plan.sub_ny;
            let sub_n = sub_nx * sub_ny;
            let kx_in = 2 * plan.max_kx;
            let ky_in = 2 * plan.max_ky;

            let g_spec = self.fft.forward_real_bandlimited(grad_aerial, kx_in);
            let mut g_sub_buf = vec![Complex64::new(0.0, 0.0); sub_n];
            for sy in -(ky_in as isize)..=(ky_in as isize) {
                let sub_iy = if sy >= 0 {
                    sy as usize
                } else {
                    (sub_ny as isize + sy) as usize
                };
                let full_iy = if sy >= 0 {
                    sy as usize
                } else {
                    (ny as isize + sy) as usize
                };
                for sx in -(kx_in as isize)..=(kx_in as isize) {
                    let sub_ix = if sx >= 0 {
                        sx as usize
                    } else {
                        (sub_nx as isize + sx) as usize
                    };
                    let full_ix = if sx >= 0 {
                        sx as usize
                    } else {
                        (nx as isize + sx) as usize
                    };
                    g_sub_buf[sub_iy * sub_nx + sub_ix] = g_spec.get(full_ix, full_iy);
                }
            }
            let mut sub_scratch = plan.sub_fft.make_scratch();
            plan.sub_fft
                .inverse_in_place_seq(&mut g_sub_buf, &mut sub_scratch);
            let g_sub: Vec<f64> = g_sub_buf.iter().map(|c| c.re).collect();

            let box_w = 2 * plan.max_kx + 1;
            let box_h = 2 * plan.max_ky + 1;
            let box_len = box_w * box_h;
            let sub_to_full = sub_n as f64 / n as f64;

            let total_box = compiled
                .kernels
                .par_iter()
                .zip(plan.sub_kernels.par_iter())
                .zip(cache.coherent_fields.par_iter())
                .fold(
                    || {
                        (
                            plan.sub_fft.make_scratch(),
                            vec![Complex64::new(0.0, 0.0); sub_n],
                            vec![Complex64::new(0.0, 0.0); box_len],
                        )
                    },
                    |(mut scratch, mut w_buf, mut acc_box), ((k, sub_entries), e_k_sub)| {
                        for ((dst, &e), &g) in
                            w_buf.iter_mut().zip(e_k_sub.iter()).zip(g_sub.iter())
                        {
                            *dst = e * g;
                        }
                        plan.sub_fft.forward_in_place_seq(&mut w_buf, &mut scratch);
                        let scale = 2.0 * dose * k.eigenvalue * sub_to_full;
                        for &(sub_idx, _, _, box_idx, phi) in sub_entries {
                            acc_box[box_idx] += w_buf[sub_idx] * phi.conj() * scale;
                        }
                        (scratch, w_buf, acc_box)
                    },
                )
                .map(|(_, _, acc_box)| acc_box)
                .reduce(
                    || vec![Complex64::new(0.0, 0.0); box_len],
                    |mut a, b| {
                        for (x, y) in a.iter_mut().zip(b.iter()) {
                            *x += y;
                        }
                        a
                    },
                );

            // Re(IFFT(Z)) == IFFT(0.5 * (Z[ky, kx] + conj(Z[-ky, -kx]))), which is exact
            // conjugate-symmetric for inverse_bandlimited_to_real.
            let max_kx = plan.max_kx as isize;
            let max_ky = plan.max_ky as isize;
            let mut cols_half = vec![Complex64::new(0.0, 0.0); (plan.max_kx + 1) * ny];
            for kx in 0..=plan.max_kx {
                let col_offset = kx * ny;
                let bx_pos = (kx as isize + max_kx) as usize;
                let bx_neg = (-(kx as isize) + max_kx) as usize;
                for sy in -max_ky..=max_ky {
                    let by_pos = (sy + max_ky) as usize;
                    let by_neg = (-sy + max_ky) as usize;
                    let z_pos = total_box[by_pos * box_w + bx_pos];
                    let z_neg = total_box[by_neg * box_w + bx_neg];
                    let full_iy = if sy >= 0 {
                        sy as usize
                    } else {
                        (ny as isize + sy) as usize
                    };
                    cols_half[col_offset + full_iy] = (z_pos + z_neg.conj()) * 0.5;
                }
            }
            return self
                .fft
                .inverse_bandlimited_to_real(&mut cols_half, plan.max_kx);
        }

        match compiled.model_kind {
            OpticalModelKind::Gaussian => {
                let g_fft = self.fft.forward_real(grad_aerial);
                let mut acc = vec![Complex64::new(0.0, 0.0); n];
                for &(idx, w) in &compiled.kernels[0].entries {
                    acc[idx] = g_fft[idx] * w.conj() * dose;
                }
                self.fft.inverse_in_place(&mut acc);
                acc.into_iter().map(|c| c.re).collect()
            }
            OpticalModelKind::HopkinsSocs | OpticalModelKind::Abbe => {
                // Exact VJP: dL/dM = Re( IFFT( sum_k 2 * dose * mu_k * conj(Phi_k) * FFT(g_I * E_k) ) )
                let partial_spectra: Vec<Vec<(usize, Complex64)>> = compiled
                    .kernels
                    .par_iter()
                    .zip(cache.coherent_fields.par_iter())
                    .map_init(
                        || (self.fft.make_scratch(), vec![Complex64::new(0.0, 0.0); n]),
                        |(scratch, weighted), (k, e_k)| {
                            for ((dst, &g), &e) in
                                weighted.iter_mut().zip(grad_aerial.iter()).zip(e_k.iter())
                            {
                                *dst = e * g;
                            }
                            self.fft.forward_in_place_seq(weighted, scratch);
                            let scale = 2.0 * dose * k.eigenvalue;
                            k.entries
                                .iter()
                                .map(|&(idx, phi)| (idx, weighted[idx] * phi.conj() * scale))
                                .collect()
                        },
                    )
                    .collect();

                let mut total_spec = vec![Complex64::new(0.0, 0.0); n];
                for entries in partial_spectra {
                    for (idx, val) in entries {
                        total_spec[idx] += val;
                    }
                }
                self.fft.inverse_in_place(&mut total_spec);
                total_spec.into_iter().map(|c| c.re).collect()
            }
        }
    }

    /// Convenience helper combining forward + exact adjoint for custom optimizers / Python SDK.
    pub fn adjoint_corner(&self, mask: &[f64], corner_idx: usize, grad_aerial: &[f64]) -> Vec<f64> {
        let cache = self.forward_corner_cached(mask, corner_idx);
        self.adjoint_from_cache(corner_idx, &cache, grad_aerial)
    }

    /// Fused multi-corner lithography loss + exact analytical adjoint wrt mask.
    ///
    /// Shares one mask FFT across all distinct-defocus corners and algebraically folds
    /// identical-defocus corners (e.g., nominal and overdose corners) so zero extra FFTs
    /// are executed for dose-only process corners in both forward and backward passes.
    #[allow(clippy::too_many_arguments)]
    pub fn litho_loss_and_grad(
        &self,
        mask: &[f64],
        target: &[f64],
        resist_steepness: f64,
        nominal_weight: f64,
        pvb_weight: f64,
        corner_weight: f64,
        power: f64,
        spatial_weight: Option<&[f64]>,
    ) -> LithoLossGradOutput {
        let n = self.grid.len();
        debug_assert_eq!(mask.len(), n);
        debug_assert_eq!(target.len(), n);
        let use_pw = self.corners.len() >= 3 && (pvb_weight > 0.0 || corner_weight > 0.0);
        let active_corners: &[usize] = if use_pw { &[0, 1, 2] } else { &[0] };

        // Shared mask spectrum across active distinct-defocus corners
        let mut max_bl_kx: Option<usize> = None;
        let mut need_full_fft = false;
        for &ci in active_corners {
            if self.corner_base[ci] != ci {
                continue;
            }
            if let Some(plan) = &self.corners[ci].band_limited {
                max_bl_kx = Some(max_bl_kx.map_or(plan.max_kx, |m| m.max(plan.max_kx)));
            } else {
                need_full_fft = true;
            }
        }
        let shared_bl = max_bl_kx.map(|kx| self.fft.forward_real_bandlimited(mask, kx));
        let shared_full = need_full_fft.then(|| self.fft.forward_real(mask));

        // Forward pass only on unique-defocus base corners
        let mut base_caches: Vec<Option<ForwardCache>> =
            (0..self.corners.len()).map(|_| None).collect();
        for &ci in active_corners {
            let base = self.corner_base[ci];
            if base_caches[base].is_none() {
                let c = &self.corners[base];
                let cache = if let (Some(plan), Some(spec)) = (&c.band_limited, &shared_bl) {
                    self.forward_band_limited_with_spec(c, plan, spec)
                } else {
                    let mfft = shared_full.as_ref().expect("full fft computed");
                    self.forward_full_with_fft(c, mfft)
                };
                base_caches[base] = Some(cache);
            }
        }

        let (th, beta) = match self.params.resist {
            ResistModel::Sigmoid {
                threshold,
                steepness,
            } => (threshold, steepness),
            _ => (self.params.resist.nominal_threshold(), resist_steepness),
        };
        let is_l2 = (power - 2.0).abs() < 1e-12;

        #[inline]
        fn sigmoid_and_deriv(i_val: f64, th: f64, beta: f64) -> (f64, f64) {
            let arg = (beta * (i_val - th)).clamp(-40.0, 40.0);
            let s = 1.0 / (1.0 + (-arg).exp());
            (s, beta * s * (1.0 - s))
        }

        #[inline]
        fn lp_term_and_grad(diff: f64, weight: f64, power: f64, is_l2: bool) -> (f64, f64) {
            if is_l2 {
                (0.5 * weight * diff * diff, weight * diff)
            } else {
                let ad = diff.abs();
                let sgn = if diff > 0.0 {
                    1.0
                } else if diff < 0.0 {
                    -1.0
                } else {
                    0.0
                };
                (
                    (weight / power) * ad.powf(power),
                    weight * ad.powf(power - 1.0) * sgn,
                )
            }
        }

        let i_nom_slice: &[f64] = &base_caches[0]
            .as_ref()
            .expect("nominal cache computed")
            .aerial_image;

        let mut z_nom = vec![0.0f64; n];
        let mut dz_nom = vec![0.0f64; n];
        let mut g_i_by_base: Vec<Option<Vec<f64>>> =
            (0..self.corners.len()).map(|_| None).collect();

        let mut loss = 0.0;
        let mut z_out_opt = None;
        let mut z_in_opt = None;

        if !use_pw {
            let mut g_nom = if nominal_weight > 0.0 {
                vec![0.0f64; n]
            } else {
                Vec::new()
            };
            const CHUNK: usize = 4096;
            if nominal_weight > 0.0 {
                loss = z_nom
                    .par_chunks_mut(CHUNK)
                    .zip(dz_nom.par_chunks_mut(CHUNK))
                    .zip(g_nom.par_chunks_mut(CHUNK))
                    .enumerate()
                    .map(|(ci, ((zn, dzn), gn))| {
                        let start = ci * CHUNK;
                        let mut local_loss = 0.0;
                        for j in 0..zn.len() {
                            let idx = start + j;
                            let (s, ds) = sigmoid_and_deriv(i_nom_slice[idx], th, beta);
                            zn[j] = s;
                            dzn[j] = ds;
                            let w_sp = spatial_weight.map_or(1.0, |sw| sw[idx]);
                            let (t_loss, gz) = lp_term_and_grad(
                                s - target[idx],
                                nominal_weight * w_sp,
                                power,
                                is_l2,
                            );
                            local_loss += t_loss;
                            gn[j] = gz * ds;
                        }
                        local_loss
                    })
                    .sum();
                g_i_by_base[0] = Some(g_nom);
            } else {
                z_nom
                    .par_chunks_mut(CHUNK)
                    .zip(dz_nom.par_chunks_mut(CHUNK))
                    .enumerate()
                    .for_each(|(ci, (zn, dzn))| {
                        let start = ci * CHUNK;
                        for j in 0..zn.len() {
                            let (s, ds) = sigmoid_and_deriv(i_nom_slice[start + j], th, beta);
                            zn[j] = s;
                            dzn[j] = ds;
                        }
                    });
            }
        } else {
            let base1 = self.corner_base[1];
            let ratio1 = self.corner_dose_ratio[1];
            let base2 = self.corner_base[2];
            let ratio2 = self.corner_dose_ratio[2];
            let i_b1: &[f64] = &base_caches[base1]
                .as_ref()
                .expect("base1 cache computed")
                .aerial_image;
            let i_b2: &[f64] = &base_caches[base2]
                .as_ref()
                .expect("base2 cache computed")
                .aerial_image;

            let mut z_out = vec![0.0f64; n];
            let mut z_in = vec![0.0f64; n];
            let mut g_nom = vec![0.0f64; n];
            let mut g_out = vec![0.0f64; n];
            let mut g_in = vec![0.0f64; n];
            const CHUNK: usize = 4096;

            // Fused parallel pass over all 3 corners: zero intermediate i_out/i_in/dz_out/dz_in allocations!
            if base1 == 0 && base2 != 0 {
                // Most common 3-corner layout: nominal + overdose (defocus=0) + defocus/underdose
                loss = z_nom
                    .par_chunks_mut(CHUNK)
                    .zip(dz_nom.par_chunks_mut(CHUNK))
                    .zip(z_out.par_chunks_mut(CHUNK))
                    .zip(z_in.par_chunks_mut(CHUNK))
                    .zip(g_nom.par_chunks_mut(CHUNK))
                    .zip(g_in.par_chunks_mut(CHUNK))
                    .enumerate()
                    .map(|(ci, (((((zn, dzn), zo), zi), gn), gi))| {
                        let start = ci * CHUNK;
                        let mut local_loss = 0.0;
                        for j in 0..zn.len() {
                            let idx = start + j;
                            let w_sp = spatial_weight.map_or(1.0, |sw| sw[idx]);
                            let tgt = target[idx];
                            let in_nom = i_nom_slice[idx];
                            let (sn, dsn) = sigmoid_and_deriv(in_nom, th, beta);
                            let (so, dso) = sigmoid_and_deriv(in_nom * ratio1, th, beta);
                            let (si, dsi) = sigmoid_and_deriv(i_b2[idx] * ratio2, th, beta);
                            zn[j] = sn;
                            dzn[j] = dsn;
                            zo[j] = so;
                            zi[j] = si;

                            let mut g_base0 = 0.0;
                            if nominal_weight > 0.0 {
                                let (l0, gz0) =
                                    lp_term_and_grad(sn - tgt, nominal_weight * w_sp, power, is_l2);
                                local_loss += l0;
                                g_base0 += gz0 * dsn;
                            }
                            let mut gzo = 0.0;
                            let mut gzi = 0.0;
                            if pvb_weight > 0.0 {
                                let pvb = so - si;
                                local_loss += 0.5 * pvb_weight * w_sp * pvb * pvb;
                                let pg = pvb_weight * w_sp * pvb;
                                gzo += pg;
                                gzi -= pg;
                            }
                            if corner_weight > 0.0 {
                                let (lo, gco) =
                                    lp_term_and_grad(so - tgt, corner_weight * w_sp, power, is_l2);
                                let (li, gci) =
                                    lp_term_and_grad(si - tgt, corner_weight * w_sp, power, is_l2);
                                local_loss += lo + li;
                                gzo += gco;
                                gzi += gci;
                            }
                            gn[j] = g_base0 + ratio1 * gzo * dso;
                            gi[j] = ratio2 * gzi * dsi;
                        }
                        local_loss
                    })
                    .sum();
                g_i_by_base[0] = Some(g_nom);
                g_i_by_base[base2] = Some(g_in);
            } else {
                loss = z_nom
                    .par_chunks_mut(CHUNK)
                    .zip(dz_nom.par_chunks_mut(CHUNK))
                    .zip(z_out.par_chunks_mut(CHUNK))
                    .zip(z_in.par_chunks_mut(CHUNK))
                    .zip(g_nom.par_chunks_mut(CHUNK))
                    .zip(g_out.par_chunks_mut(CHUNK))
                    .zip(g_in.par_chunks_mut(CHUNK))
                    .enumerate()
                    .map(|(ci, ((((((zn, dzn), zo), zi), gn), go), gi))| {
                        let start = ci * CHUNK;
                        let mut local_loss = 0.0;
                        for j in 0..zn.len() {
                            let idx = start + j;
                            let w_sp = spatial_weight.map_or(1.0, |sw| sw[idx]);
                            let tgt = target[idx];
                            let (sn, dsn) = sigmoid_and_deriv(i_nom_slice[idx], th, beta);
                            let (so, dso) = sigmoid_and_deriv(i_b1[idx] * ratio1, th, beta);
                            let (si, dsi) = sigmoid_and_deriv(i_b2[idx] * ratio2, th, beta);
                            zn[j] = sn;
                            dzn[j] = dsn;
                            zo[j] = so;
                            zi[j] = si;

                            if nominal_weight > 0.0 {
                                let (l0, gz0) =
                                    lp_term_and_grad(sn - tgt, nominal_weight * w_sp, power, is_l2);
                                local_loss += l0;
                                gn[j] = gz0 * dsn;
                            }
                            let mut gzo = 0.0;
                            let mut gzi = 0.0;
                            if pvb_weight > 0.0 {
                                let pvb = so - si;
                                local_loss += 0.5 * pvb_weight * w_sp * pvb * pvb;
                                let pg = pvb_weight * w_sp * pvb;
                                gzo += pg;
                                gzi -= pg;
                            }
                            if corner_weight > 0.0 {
                                let (lo, gco) =
                                    lp_term_and_grad(so - tgt, corner_weight * w_sp, power, is_l2);
                                let (li, gci) =
                                    lp_term_and_grad(si - tgt, corner_weight * w_sp, power, is_l2);
                                local_loss += lo + li;
                                gzo += gco;
                                gzi += gci;
                            }
                            go[j] = gzo * dso;
                            gi[j] = gzi * dsi;
                        }
                        local_loss
                    })
                    .sum();
                if nominal_weight > 0.0 {
                    g_i_by_base[0] = Some(g_nom);
                }
                for (ci, g_c) in [(1usize, g_out), (2usize, g_in)] {
                    let base = self.corner_base[ci];
                    let ratio = self.corner_dose_ratio[ci];
                    if let Some(acc) = g_i_by_base[base].as_mut() {
                        for (a, &g) in acc.iter_mut().zip(g_c.iter()) {
                            *a += ratio * g;
                        }
                    } else if (ratio - 1.0).abs() < 1e-15 {
                        g_i_by_base[base] = Some(g_c);
                    } else {
                        g_i_by_base[base] = Some(g_c.into_iter().map(|g| ratio * g).collect());
                    }
                }
            }

            z_out_opt = Some(z_out);
            z_in_opt = Some(z_in);
        }

        let mut grad_mask = vec![0.0f64; n];
        for (base_idx, g_opt) in g_i_by_base.iter().enumerate() {
            if let (Some(g_i), Some(cache)) = (g_opt, base_caches[base_idx].as_ref()) {
                let g_m = self.adjoint_from_cache(base_idx, cache, g_i);
                for (acc, v) in grad_mask.iter_mut().zip(g_m) {
                    *acc += v;
                }
            }
        }

        let i_nom = base_caches[0]
            .take()
            .expect("nominal cache computed")
            .aerial_image;

        LithoLossGradOutput {
            loss,
            grad_mask,
            nominal_intensity: i_nom,
            nominal_resist: z_nom,
            nominal_resist_derivative: dz_nom,
            outer_resist: z_out_opt,
            inner_resist: z_in_opt,
        }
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

    #[test]
    fn bandlimited_subgrid_matches_full_grid_forward_and_adjoint() {
        let roi = BoundsNm {
            min_x: 0.0,
            min_y: 0.0,
            max_x: 400.0,
            max_y: 360.0,
        };
        let grid = GridSpec::from_roi(roi, 4.0, 140.0).unwrap();
        let mut params = OpticalParams::arf_193_immersion();
        params.source_grid_half_samples = 4;
        params.num_socs_kernels = 12;

        let sim = OpticalSimulator::new(grid, params).unwrap();
        assert!(
            sim.corners[0].band_limited.is_some(),
            "expected band-limited subgrid to activate on {}x{} 4nm 193i grid",
            grid.nx,
            grid.ny
        );

        let poly = vec![
            PolygonNm::rect(40.0, 40.0, 120.0, 320.0),
            PolygonNm::rect(200.0, 80.0, 360.0, 160.0),
        ];
        let mask = rasterize_polygons(&poly, &grid, 2);
        let grad_i: Vec<f64> = (0..grid.len())
            .map(|i| ((i * 13) as f64 * 0.01).sin())
            .collect();

        let mask_fft = sim.fft.forward_real(&mask);
        for corner_idx in [0, 1, 2] {
            let bl_cache = sim.forward_corner_cached(&mask, corner_idx);
            assert!(bl_cache.is_band_limited);
            let full_cache = sim.forward_full_with_fft(&sim.corners[corner_idx], &mask_fft);

            let max_fwd_diff = bl_cache
                .aerial_image
                .iter()
                .zip(full_cache.aerial_image.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f64, f64::max);
            assert!(
                max_fwd_diff < 1e-11,
                "corner {corner_idx} forward diff = {max_fwd_diff}"
            );

            let bl_adj = sim.adjoint_from_cache(corner_idx, &bl_cache, &grad_i);
            let full_adj = sim.adjoint_from_cache(corner_idx, &full_cache, &grad_i);
            let max_adj_diff = bl_adj
                .iter()
                .zip(full_adj.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f64, f64::max);
            assert!(
                max_adj_diff < 1e-11,
                "corner {corner_idx} adjoint diff = {max_adj_diff}"
            );
        }
    }
}
