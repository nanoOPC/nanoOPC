use std::sync::Arc;

use num_complex::Complex64;
use rayon::prelude::*;
use rustfft::{Fft, FftPlanner};

const PARALLEL_THRESHOLD: usize = 16_384;
const TRANSPOSE_TILE: usize = 16;

/// Thread-local reusable buffers for allocation-free sequential 2D FFTs.
pub struct Fft2dScratch {
    pub(crate) transposed: Vec<Complex64>,
    pub(crate) scratch_x: Vec<Complex64>,
    pub(crate) scratch_y: Vec<Complex64>,
    pub(crate) row_buf: Vec<Complex64>,
}

/// Compact half-spectrum returned by [`Fft2dEngine::forward_real_bandlimited`].
///
/// Stores only columns `kx in 0..=kx_lim` in column-major layout `(kx_lim + 1) * ny`.
/// Negative horizontal frequencies `nx - k` (`1 <= k <= kx_lim`) are recovered exactly
/// via Hermitian symmetry of real inputs: `X[ky, nx - k] = conj(X[(-ky) mod ny, k])`.
pub struct RealBandLimitedSpectrum {
    nx: usize,
    ny: usize,
    kx_lim: usize,
    cols: Vec<Complex64>,
}

impl RealBandLimitedSpectrum {
    /// Look up the exact 2D DFT entry at `(ix, iy)` for any `|signed(ix)| <= kx_lim`.
    #[inline]
    pub fn get(&self, ix: usize, iy: usize) -> Complex64 {
        if ix <= self.kx_lim {
            self.cols[ix * self.ny + iy]
        } else {
            let k = self.nx - ix;
            debug_assert!(k <= self.kx_lim);
            let iy_neg = if iy == 0 { 0 } else { self.ny - iy };
            self.cols[k * self.ny + iy_neg].conj()
        }
    }

    #[inline]
    pub fn kx_lim(&self) -> usize {
        self.kx_lim
    }
}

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
    scratch_x_len: usize,
    scratch_y_len: usize,
}

impl Fft2dEngine {
    pub fn new(nx: usize, ny: usize) -> Self {
        let mut planner = FftPlanner::<f64>::new();
        let fwd_x = planner.plan_fft_forward(nx);
        let inv_x = planner.plan_fft_inverse(nx);
        let fwd_y = planner.plan_fft_forward(ny);
        let inv_y = planner.plan_fft_inverse(ny);
        let scratch_x_len = fwd_x
            .get_inplace_scratch_len()
            .max(inv_x.get_inplace_scratch_len());
        let scratch_y_len = fwd_y
            .get_inplace_scratch_len()
            .max(inv_y.get_inplace_scratch_len());
        Self {
            nx,
            ny,
            fwd_x,
            inv_x,
            fwd_y,
            inv_y,
            scratch_x_len,
            scratch_y_len,
        }
    }

    pub fn nx(&self) -> usize {
        self.nx
    }

    pub fn ny(&self) -> usize {
        self.ny
    }

    pub fn make_scratch(&self) -> Fft2dScratch {
        Fft2dScratch {
            transposed: vec![Complex64::new(0.0, 0.0); self.nx * self.ny],
            scratch_x: vec![Complex64::new(0.0, 0.0); self.scratch_x_len],
            scratch_y: vec![Complex64::new(0.0, 0.0); self.scratch_y_len],
            row_buf: vec![Complex64::new(0.0, 0.0); self.nx],
        }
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

    /// Allocation-free, single-threaded forward 2D FFT (safe to call inside Rayon `par_iter`).
    pub fn forward_in_place_seq(&self, buf: &mut [Complex64], scratch: &mut Fft2dScratch) {
        self.transform_2d_seq(buf, &self.fwd_x, &self.fwd_y, 1.0, scratch);
    }

    /// Allocation-free, single-threaded inverse 2D FFT (safe to call inside Rayon `par_iter`).
    pub fn inverse_in_place_seq(&self, buf: &mut [Complex64], scratch: &mut Fft2dScratch) {
        let scale = 1.0 / (self.nx * self.ny) as f64;
        self.transform_2d_seq(buf, &self.inv_x, &self.inv_y, scale, scratch);
    }

    /// Allocation-free, single-threaded forward 2D FFT of a real input using 2-row packing.
    pub fn forward_real_seq(
        &self,
        input: &[f64],
        out: &mut [Complex64],
        scratch: &mut Fft2dScratch,
    ) {
        let nx = self.nx;
        let ny = self.ny;
        debug_assert_eq!(input.len(), nx * ny);
        debug_assert_eq!(out.len(), nx * ny);

        let half_x = nx / 2;
        let mut y = 0;
        while y + 1 < ny {
            let r0 = &input[y * nx..(y + 1) * nx];
            let r1 = &input[(y + 1) * nx..(y + 2) * nx];
            for x in 0..nx {
                scratch.row_buf[x] = Complex64::new(r0[x], r1[x]);
            }
            self.fwd_x
                .process_with_scratch(&mut scratch.row_buf, &mut scratch.scratch_x);

            for k in 0..=half_x {
                let k_neg = if k == 0 { 0 } else { nx - k };
                let zk = scratch.row_buf[k];
                let zkn = scratch.row_buf[k_neg];
                let c0 = Complex64::new(0.5 * (zk.re + zkn.re), 0.5 * (zk.im - zkn.im));
                let c1 = Complex64::new(0.5 * (zk.im + zkn.im), 0.5 * (zkn.re - zk.re));
                scratch.transposed[k * ny + y] = c0;
                scratch.transposed[k * ny + y + 1] = c1;
                if k != 0 && k_neg != k {
                    scratch.transposed[k_neg * ny + y] = c0.conj();
                    scratch.transposed[k_neg * ny + y + 1] = c1.conj();
                }
            }
            y += 2;
        }
        if y < ny {
            let r0 = &input[y * nx..(y + 1) * nx];
            for x in 0..nx {
                scratch.row_buf[x] = Complex64::new(r0[x], 0.0);
            }
            self.fwd_x
                .process_with_scratch(&mut scratch.row_buf, &mut scratch.scratch_x);
            for k in 0..nx {
                scratch.transposed[k * ny + y] = scratch.row_buf[k];
            }
        }

        for col in scratch.transposed.chunks_exact_mut(ny) {
            self.fwd_y.process_with_scratch(col, &mut scratch.scratch_y);
        }
        transpose_tiled(&scratch.transposed, out, ny, nx, 1.0);
    }

    /// Exact band-limited 2D forward FFT of a real input for `|kx| <= max_kx`.
    ///
    /// Uses 2-real-rows-per-FFT packing and Hermitian symmetry so it performs only
    /// `ceil(ny/2)` 1D row FFTs and `kx_lim + 1` 1D column FFTs, with zero full-grid transpose.
    pub fn forward_real_bandlimited(
        &self,
        input: &[f64],
        max_kx: usize,
    ) -> RealBandLimitedSpectrum {
        let nx = self.nx;
        let ny = self.ny;
        debug_assert_eq!(input.len(), nx * ny);
        let kx_lim = max_kx.min(nx / 2);
        let num_cols = kx_lim + 1;
        let mut cols = vec![Complex64::new(0.0, 0.0); num_cols * ny];

        if nx * ny >= PARALLEL_THRESHOLD && ny >= 32 {
            // Compute row pairs in parallel into per-row-pair strips, then scatter to compact cols.
            let num_pairs = ny.div_ceil(2);
            let mut row_spectra = vec![Complex64::new(0.0, 0.0); ny * num_cols];
            row_spectra
                .par_chunks_mut(2 * num_cols)
                .enumerate()
                .for_each_init(
                    || {
                        (
                            vec![Complex64::new(0.0, 0.0); nx],
                            vec![Complex64::new(0.0, 0.0); self.scratch_x_len],
                        )
                    },
                    |(row_buf, scratch_x), (pair_idx, out_chunk)| {
                        let y0 = 2 * pair_idx;
                        let r0 = &input[y0 * nx..(y0 + 1) * nx];
                        if y0 + 1 < ny {
                            let r1 = &input[(y0 + 1) * nx..(y0 + 2) * nx];
                            for x in 0..nx {
                                row_buf[x] = Complex64::new(r0[x], r1[x]);
                            }
                            self.fwd_x.process_with_scratch(row_buf, scratch_x);
                            let (out0, out1) = out_chunk.split_at_mut(num_cols);
                            for k in 0..=kx_lim {
                                let k_neg = if k == 0 { 0 } else { nx - k };
                                let zk = row_buf[k];
                                let zkn = row_buf[k_neg];
                                out0[k] =
                                    Complex64::new(0.5 * (zk.re + zkn.re), 0.5 * (zk.im - zkn.im));
                                out1[k] =
                                    Complex64::new(0.5 * (zk.im + zkn.im), 0.5 * (zkn.re - zk.re));
                            }
                        } else {
                            for x in 0..nx {
                                row_buf[x] = Complex64::new(r0[x], 0.0);
                            }
                            self.fwd_x.process_with_scratch(row_buf, scratch_x);
                            out_chunk[..num_cols].copy_from_slice(&row_buf[..num_cols]);
                        }
                    },
                );
            let _ = num_pairs;
            for y in 0..ny {
                let src = &row_spectra[y * num_cols..(y + 1) * num_cols];
                for k in 0..num_cols {
                    cols[k * ny + y] = src[k];
                }
            }
            if num_cols * ny >= PARALLEL_THRESHOLD {
                cols.par_chunks_exact_mut(ny).for_each_init(
                    || vec![Complex64::new(0.0, 0.0); self.scratch_y_len],
                    |scratch_y, col| {
                        self.fwd_y.process_with_scratch(col, scratch_y);
                    },
                );
            } else {
                let mut scratch_y = vec![Complex64::new(0.0, 0.0); self.scratch_y_len];
                for col in cols.chunks_exact_mut(ny) {
                    self.fwd_y.process_with_scratch(col, &mut scratch_y);
                }
            }
        } else {
            let mut row_buf = vec![Complex64::new(0.0, 0.0); nx];
            let mut scratch_x = vec![Complex64::new(0.0, 0.0); self.scratch_x_len];
            let mut scratch_y = vec![Complex64::new(0.0, 0.0); self.scratch_y_len];
            let mut y = 0;
            while y + 1 < ny {
                let r0 = &input[y * nx..(y + 1) * nx];
                let r1 = &input[(y + 1) * nx..(y + 2) * nx];
                for x in 0..nx {
                    row_buf[x] = Complex64::new(r0[x], r1[x]);
                }
                self.fwd_x
                    .process_with_scratch(&mut row_buf, &mut scratch_x);
                for k in 0..=kx_lim {
                    let k_neg = if k == 0 { 0 } else { nx - k };
                    let zk = row_buf[k];
                    let zkn = row_buf[k_neg];
                    cols[k * ny + y] =
                        Complex64::new(0.5 * (zk.re + zkn.re), 0.5 * (zk.im - zkn.im));
                    cols[k * ny + y + 1] =
                        Complex64::new(0.5 * (zk.im + zkn.im), 0.5 * (zkn.re - zk.re));
                }
                y += 2;
            }
            if y < ny {
                let r0 = &input[y * nx..(y + 1) * nx];
                for x in 0..nx {
                    row_buf[x] = Complex64::new(r0[x], 0.0);
                }
                self.fwd_x
                    .process_with_scratch(&mut row_buf, &mut scratch_x);
                for k in 0..=kx_lim {
                    cols[k * ny + y] = row_buf[k];
                }
            }
            for col in cols.chunks_exact_mut(ny) {
                self.fwd_y.process_with_scratch(col, &mut scratch_y);
            }
        }

        RealBandLimitedSpectrum {
            nx,
            ny,
            kx_lim,
            cols,
        }
    }

    /// Exact band-limited 2D inverse FFT producing a real spatial field from a conjugate-symmetric
    /// half-spectrum `cols_half` of shape `(kx_lim + 1) * ny` (column-major).
    ///
    /// Performs only `kx_lim + 1` 1D column IFFTs and `ceil(ny/2)` 2-row-packed 1D row IFFTs,
    /// with zero full-grid transpose or full complex buffer allocation.
    pub fn inverse_bandlimited_to_real(
        &self,
        cols_half: &mut [Complex64],
        kx_lim: usize,
    ) -> Vec<f64> {
        let nx = self.nx;
        let ny = self.ny;
        let num_cols = kx_lim + 1;
        debug_assert_eq!(cols_half.len(), num_cols * ny);
        let scale = 1.0 / (nx * ny) as f64;
        let mut out = vec![0.0f64; nx * ny];

        if nx * ny >= PARALLEL_THRESHOLD && ny >= 32 {
            if num_cols * ny >= PARALLEL_THRESHOLD {
                cols_half.par_chunks_exact_mut(ny).for_each_init(
                    || vec![Complex64::new(0.0, 0.0); self.scratch_y_len],
                    |scratch_y, col| {
                        self.inv_y.process_with_scratch(col, scratch_y);
                    },
                );
            } else {
                let mut scratch_y = vec![Complex64::new(0.0, 0.0); self.scratch_y_len];
                for col in cols_half.chunks_exact_mut(ny) {
                    self.inv_y.process_with_scratch(col, &mut scratch_y);
                }
            }
            let cols_ref: &[Complex64] = cols_half;
            out.par_chunks_mut(2 * nx).enumerate().for_each_init(
                || {
                    (
                        vec![Complex64::new(0.0, 0.0); nx],
                        vec![Complex64::new(0.0, 0.0); self.scratch_x_len],
                    )
                },
                |(row_buf, scratch_x), (pair_idx, out_chunk)| {
                    let y0 = 2 * pair_idx;
                    row_buf.fill(Complex64::new(0.0, 0.0));
                    if y0 + 1 < ny {
                        let y1 = y0 + 1;
                        let r0_0 = cols_ref[y0];
                        let r1_0 = cols_ref[y1];
                        row_buf[0] = Complex64::new(r0_0.re - r1_0.im, r0_0.im + r1_0.re);
                        for k in 1..=kx_lim {
                            let r0 = cols_ref[k * ny + y0];
                            let r1 = cols_ref[k * ny + y1];
                            let k_neg = nx - k;
                            row_buf[k] = Complex64::new(r0.re - r1.im, r0.im + r1.re);
                            if k_neg != k {
                                row_buf[k_neg] = Complex64::new(r0.re + r1.im, -r0.im + r1.re);
                            }
                        }
                        self.inv_x.process_with_scratch(row_buf, scratch_x);
                        let (out0, out1) = out_chunk.split_at_mut(nx);
                        for x in 0..nx {
                            out0[x] = row_buf[x].re * scale;
                            out1[x] = row_buf[x].im * scale;
                        }
                    } else {
                        row_buf[0] = cols_ref[y0];
                        for k in 1..=kx_lim {
                            let r0 = cols_ref[k * ny + y0];
                            let k_neg = nx - k;
                            row_buf[k] = r0;
                            if k_neg != k {
                                row_buf[k_neg] = r0.conj();
                            }
                        }
                        self.inv_x.process_with_scratch(row_buf, scratch_x);
                        for x in 0..nx {
                            out_chunk[x] = row_buf[x].re * scale;
                        }
                    }
                },
            );
        } else {
            let mut scratch_y = vec![Complex64::new(0.0, 0.0); self.scratch_y_len];
            for col in cols_half.chunks_exact_mut(ny) {
                self.inv_y.process_with_scratch(col, &mut scratch_y);
            }
            let mut row_buf = vec![Complex64::new(0.0, 0.0); nx];
            let mut scratch_x = vec![Complex64::new(0.0, 0.0); self.scratch_x_len];
            let mut y = 0;
            while y + 1 < ny {
                row_buf.fill(Complex64::new(0.0, 0.0));
                let r0_0 = cols_half[y];
                let r1_0 = cols_half[y + 1];
                row_buf[0] = Complex64::new(r0_0.re - r1_0.im, r0_0.im + r1_0.re);
                for k in 1..=kx_lim {
                    let r0 = cols_half[k * ny + y];
                    let r1 = cols_half[k * ny + y + 1];
                    let k_neg = nx - k;
                    row_buf[k] = Complex64::new(r0.re - r1.im, r0.im + r1.re);
                    if k_neg != k {
                        row_buf[k_neg] = Complex64::new(r0.re + r1.im, -r0.im + r1.re);
                    }
                }
                self.inv_x
                    .process_with_scratch(&mut row_buf, &mut scratch_x);
                for x in 0..nx {
                    out[y * nx + x] = row_buf[x].re * scale;
                    out[(y + 1) * nx + x] = row_buf[x].im * scale;
                }
                y += 2;
            }
            if y < ny {
                row_buf.fill(Complex64::new(0.0, 0.0));
                row_buf[0] = cols_half[y];
                for k in 1..=kx_lim {
                    let r0 = cols_half[k * ny + y];
                    let k_neg = nx - k;
                    row_buf[k] = r0;
                    if k_neg != k {
                        row_buf[k_neg] = r0.conj();
                    }
                }
                self.inv_x
                    .process_with_scratch(&mut row_buf, &mut scratch_x);
                for x in 0..nx {
                    out[y * nx + x] = row_buf[x].re * scale;
                }
            }
        }

        out
    }

    fn transform_2d_seq(
        &self,
        buf: &mut [Complex64],
        plan_x: &Arc<dyn Fft<f64>>,
        plan_y: &Arc<dyn Fft<f64>>,
        scale: f64,
        scratch: &mut Fft2dScratch,
    ) {
        let nx = self.nx;
        let ny = self.ny;
        debug_assert_eq!(buf.len(), nx * ny);

        for row in buf.chunks_exact_mut(nx) {
            plan_x.process_with_scratch(row, &mut scratch.scratch_x);
        }
        transpose_tiled(buf, &mut scratch.transposed, nx, ny, 1.0);
        for col in scratch.transposed.chunks_exact_mut(ny) {
            plan_y.process_with_scratch(col, &mut scratch.scratch_y);
        }
        transpose_tiled(&scratch.transposed, buf, ny, nx, scale);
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

        if nx * ny < PARALLEL_THRESHOLD {
            let mut scratch = self.make_scratch();
            self.transform_2d_seq(buf, plan_x, plan_y, scale, &mut scratch);
            return;
        }

        // 1. Row-wise 1D FFTs in parallel
        let scratch_x_len = plan_x.get_inplace_scratch_len();
        buf.par_chunks_mut(nx).for_each_init(
            || vec![Complex64::new(0.0, 0.0); scratch_x_len],
            |scratch, row| {
                plan_x.process_with_scratch(row, scratch);
            },
        );

        // 2. Cache-blocked transpose into column-major buffer
        let mut transposed = vec![Complex64::new(0.0, 0.0); nx * ny];
        transpose_tiled(buf, &mut transposed, nx, ny, 1.0);

        // 3. Column-wise 1D FFTs in parallel
        let scratch_y_len = plan_y.get_inplace_scratch_len();
        transposed.par_chunks_mut(ny).for_each_init(
            || vec![Complex64::new(0.0, 0.0); scratch_y_len],
            |scratch, col| {
                plan_y.process_with_scratch(col, scratch);
            },
        );

        // 4. Cache-blocked transpose back with optional normalization scale
        transpose_tiled(&transposed, buf, ny, nx, scale);
    }
}

/// Cache-blocked transpose of a `(rows, cols)` row-major matrix into `(cols, rows)`.
#[inline]
fn transpose_tiled(src: &[Complex64], dst: &mut [Complex64], cols: usize, rows: usize, scale: f64) {
    let apply_scale = (scale - 1.0).abs() > 1e-15;
    for y0 in (0..rows).step_by(TRANSPOSE_TILE) {
        let y1 = (y0 + TRANSPOSE_TILE).min(rows);
        for x0 in (0..cols).step_by(TRANSPOSE_TILE) {
            let x1 = (x0 + TRANSPOSE_TILE).min(cols);
            if apply_scale {
                for y in y0..y1 {
                    let row = &src[y * cols..];
                    for x in x0..x1 {
                        dst[x * rows + y] = row[x] * scale;
                    }
                }
            } else {
                for y in y0..y1 {
                    let row = &src[y * cols..];
                    for x in x0..x1 {
                        dst[x * rows + y] = row[x];
                    }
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

/// Smallest even 5-smooth integer `>= min_n` for fast `rustfft` sub-grid transforms.
#[inline]
pub fn next_even_5_smooth(min_n: usize) -> usize {
    let mut n = min_n.max(2);
    if !n.is_multiple_of(2) {
        n += 1;
    }
    loop {
        let mut t = n;
        while t.is_multiple_of(2) {
            t /= 2;
        }
        while t.is_multiple_of(3) {
            t /= 3;
        }
        while t.is_multiple_of(5) {
            t /= 5;
        }
        if t == 1 {
            return n;
        }
        n += 2;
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

    #[test]
    fn bandlimited_forward_and_inverse_match_full_fft() {
        for &(nx, ny, max_kx, max_ky) in &[(37, 29, 6, 5), (216, 200, 12, 11)] {
            let engine = Fft2dEngine::new(nx, ny);
            let x: Vec<f64> = (0..nx * ny)
                .map(|i| (i as f64 * 0.17).sin() + 0.5 * (i as f64 * 0.031).cos())
                .collect();

            let full = engine.forward_real(&x);
            let bl = engine.forward_real_bandlimited(&x, max_kx);

            let mut max_fwd_err = 0.0f64;
            for iy in 0..ny {
                for ix in 0..nx {
                    let sx = if ix <= nx / 2 { ix } else { nx - ix };
                    if sx <= max_kx {
                        let err = (full[iy * nx + ix] - bl.get(ix, iy)).norm();
                        max_fwd_err = max_fwd_err.max(err);
                    }
                }
            }
            assert!(
                max_fwd_err < 1e-10,
                "nx={nx} ny={ny} max_fwd_err={max_fwd_err}"
            );

            // Band-limit full spectrum to |kx| <= max_kx, |ky| <= max_ky and compare inverse
            let mut full_filt = vec![Complex64::new(0.0, 0.0); nx * ny];
            let mut cols_half = vec![Complex64::new(0.0, 0.0); (max_kx + 1) * ny];
            for iy in 0..ny {
                let sy = if iy <= ny / 2 { iy } else { ny - iy };
                if sy > max_ky {
                    continue;
                }
                for ix in 0..nx {
                    let sx = if ix <= nx / 2 { ix } else { nx - ix };
                    if sx <= max_kx {
                        full_filt[iy * nx + ix] = full[iy * nx + ix];
                    }
                }
                for k in 0..=max_kx {
                    cols_half[k * ny + iy] = bl.get(k, iy);
                }
            }
            let ref_inv = engine.inverse_complex(&full_filt);
            let bl_inv = engine.inverse_bandlimited_to_real(&mut cols_half, max_kx);
            let max_inv_err = ref_inv
                .iter()
                .zip(bl_inv.iter())
                .map(|(a, &b)| (a.re - b).abs())
                .fold(0.0f64, f64::max);
            assert!(
                max_inv_err < 1e-11,
                "nx={nx} ny={ny} max_inv_err={max_inv_err}"
            );
        }
    }
}
