use std::sync::Arc;

use num_complex::Complex64;
use rayon::prelude::*;
use rustfft::{Fft, FftPlanner};

/// Reusable, thread-safe 2D complex FFT engine built on `rustfft` + `rayon`.
///
/// Convention:
/// - `forward`: unnormalized DFT $\hat{X}[k_y, k_x] = \sum_{y,x} X[y,x] e^{-2\pi i (k_y y/N_y + k_x x/N_x)}$
/// - `inverse`: normalized IDFT $X[y,x] = \frac{1}{N_x N_y} \sum_{k_y,k_x} \hat{X}[k_y,k_x] e^{+2\pi i (k_y y/N_y + k_x x/N_x)}$
///
/// Thus `inverse(forward(x)) == x` to machine precision, and Parseval's theorem holds cleanly.
pub struct Fft2dEngine {
    nx: usize,
    ny: usize,
    fwd_x: Arc<dyn Fft<f64>>,
    inv_x: Arc<dyn Fft<f64>>,
    fwd_y: Arc<dyn Fft<f64>>,
    inv_y: Arc<dyn Fft<f64>>,
}

impl Fft2dEngine {
    pub fn new(nx: usize, ny: usize) -> Self {
        let mut planner = FftPlanner::<f64>::new();
        Self {
            nx,
            ny,
            fwd_x: planner.plan_fft_forward(nx),
            inv_x: planner.plan_fft_inverse(nx),
            fwd_y: planner.plan_fft_forward(ny),
            inv_y: planner.plan_fft_inverse(ny),
        }
    }

    pub fn nx(&self) -> usize {
        self.nx
    }

    pub fn ny(&self) -> usize {
        self.ny
    }

    pub fn forward_real(&self, input: &[f64]) -> Vec<Complex64> {
        debug_assert_eq!(input.len(), self.nx * self.ny);
        let mut buf: Vec<Complex64> = input.iter().map(|&v| Complex64::new(v, 0.0)).collect();
        self.forward_in_place(&mut buf);
        buf
    }

    pub fn forward_complex(&self, input: &[Complex64]) -> Vec<Complex64> {
        debug_assert_eq!(input.len(), self.nx * self.ny);
        let mut buf = input.to_vec();
        self.forward_in_place(&mut buf);
        buf
    }

    pub fn inverse_complex(&self, input: &[Complex64]) -> Vec<Complex64> {
        debug_assert_eq!(input.len(), self.nx * self.ny);
        let mut buf = input.to_vec();
        self.inverse_in_place(&mut buf);
        buf
    }

    pub fn forward_in_place(&self, buf: &mut [Complex64]) {
        self.transform_2d(buf, &self.fwd_x, &self.fwd_y, 1.0);
    }

    pub fn inverse_in_place(&self, buf: &mut [Complex64]) {
        let scale = 1.0 / (self.nx * self.ny) as f64;
        self.transform_2d(buf, &self.inv_x, &self.inv_y, scale);
    }

    fn transform_2d(
        &self,
        buf: &mut [Complex64],
        plan_x: &Arc<dyn Fft<f64>>,
        plan_y: &Arc<dyn Fft<f64>>,
        scale: f64,
    ) {
        let nx = self.nx;
        let ny = self.ny;
        debug_assert_eq!(buf.len(), nx * ny);

        // 1. Row-wise 1D FFTs in parallel
        let scratch_x_len = plan_x.get_inplace_scratch_len();
        buf.par_chunks_mut(nx).for_each_init(
            || vec![Complex64::new(0.0, 0.0); scratch_x_len],
            |scratch, row| {
                plan_x.process_with_scratch(row, scratch);
            },
        );

        // 2. Transpose into column-major buffer (ny contiguous per column) for cache-friendly FFTs
        let mut transposed = vec![Complex64::new(0.0, 0.0); nx * ny];
        for y in 0..ny {
            let row = &buf[y * nx..(y + 1) * nx];
            for x in 0..nx {
                transposed[x * ny + y] = row[x];
            }
        }

        // 3. Column-wise 1D FFTs in parallel
        let scratch_y_len = plan_y.get_inplace_scratch_len();
        transposed.par_chunks_mut(ny).for_each_init(
            || vec![Complex64::new(0.0, 0.0); scratch_y_len],
            |scratch, col| {
                plan_y.process_with_scratch(col, scratch);
            },
        );

        // 4. Transpose back and apply normalization scale if needed
        if (scale - 1.0).abs() > 1e-15 {
            for y in 0..ny {
                let row = &mut buf[y * nx..(y + 1) * nx];
                for x in 0..nx {
                    row[x] = transposed[x * ny + y] * scale;
                }
            }
        } else {
            for y in 0..ny {
                let row = &mut buf[y * nx..(y + 1) * nx];
                for x in 0..nx {
                    row[x] = transposed[x * ny + y];
                }
            }
        }
    }
}

/// Signed discrete spatial frequency index for FFT bin `i` of length `n`.
#[inline]
pub fn fft_freq_index(i: usize, n: usize) -> f64 {
    if i <= n / 2 {
        i as f64
    } else {
        i as f64 - n as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fft2d_round_trip_and_parseval() {
        let engine = Fft2dEngine::new(32, 24);
        let mut x = vec![0.0; 32 * 24];
        for y in 4..18 {
            for ix in 7..21 {
                x[y * 32 + ix] = ((ix as f64 * 0.3).sin() + (y as f64 * 0.2).cos()).abs();
            }
        }
        let spec = engine.forward_real(&x);
        let rec = engine.inverse_complex(&spec);
        let max_err = x
            .iter()
            .zip(rec.iter())
            .map(|(&a, b)| (a - b.re).abs().max(b.im.abs()))
            .fold(0.0f64, f64::max);
        assert!(max_err < 1e-12, "max_err = {max_err}");

        let energy_space: f64 = x.iter().map(|v| v * v).sum();
        let energy_freq: f64 = spec.iter().map(|c| c.norm_sqr()).sum::<f64>() / (32.0 * 24.0);
        assert!((energy_space - energy_freq).abs() < 1e-10);
    }
}
