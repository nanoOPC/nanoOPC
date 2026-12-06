//! High-performance 2D raster operators for computational lithography & ILT research.
//!
//! Shared between the built-in Rust solvers (`solvers::ilt`) and the Python SDK (`nanoopc.ops`):
//! - Exact linear-time 2D Euclidean Distance Transform & Signed Distance Field
//!   (Felzenszwalb & Huttenlocher, Theory of Computing 2012).
//! - Godunov upwind SDF reinitialization & mean-curvature flow (`[shen2009levelset]`).
//! - Differentiable grayscale morphological dilation/erosion with exact argmax/argmin VJP
//!   (`[yang2025curvyilt]`).
//! - O(N) separable box filter + exact transpose VJP (`[sun2023multilevel]`, `[zheng2023openilt]`).
//! - Isotropic Total Variation loss & gradient.
//! - Paper-standard binary mask complexity metrics: island count, MSA, MSD, #Shots, area, perimeter
//!   (`[yang2025curvyilt]`, `[chen2024diffopc]`).

use rayon::prelude::*;

/// Exact 1D squared Euclidean distance transform (Felzenszwalb & Huttenlocher, 2012).
fn edt_1d_into(f: &[f64], out: &mut [f64], v: &mut [usize], z: &mut [f64]) {
    let n = f.len();
    if n == 0 {
        return;
    }
    let mut k: isize = 0;
    v[0] = 0;
    z[0] = f64::NEG_INFINITY;
    z[1] = f64::INFINITY;

    for q in 1..n {
        let fq = f[q];
        if !fq.is_finite() {
            continue;
        }
        let qf = q as f64;
        loop {
            let vk = v[k as usize];
            let fvk = f[vk];
            let s = if !fvk.is_finite() {
                f64::NEG_INFINITY
            } else {
                let vkf = vk as f64;
                ((fq + qf * qf) - (fvk + vkf * vkf)) / (2.0 * (qf - vkf))
            };
            if s <= z[k as usize] {
                k -= 1;
                if k < 0 {
                    k = 0;
                    v[0] = q;
                    z[0] = f64::NEG_INFINITY;
                    z[1] = f64::INFINITY;
                    break;
                }
            } else {
                k += 1;
                let ku = k as usize;
                v[ku] = q;
                z[ku] = s;
                z[ku + 1] = f64::INFINITY;
                break;
            }
        }
    }

    let mut idx = 0usize;
    for (q, dst) in out.iter_mut().enumerate().take(n) {
        let qf = q as f64;
        while z[idx + 1] < qf {
            idx += 1;
        }
        let dq = qf - v[idx] as f64;
        *dst = dq * dq + f[v[idx]];
    }
}

/// Exact 2D Euclidean distance (in pixels) from every pixel to the nearest `true` entry in `zero_mask`.
pub fn edt_2d(zero_mask: &[bool], nx: usize, ny: usize) -> Vec<f64> {
    let n = nx * ny;
    debug_assert_eq!(zero_mask.len(), n);
    if n == 0 || !zero_mask.iter().any(|&b| b) {
        return vec![f64::INFINITY; n];
    }

    // Pass 1: 1D EDT along rows (contiguous)
    let mut tmp = vec![0.0f64; n];
    tmp.par_chunks_exact_mut(nx).enumerate().for_each_init(
        || (vec![0.0f64; nx], vec![0usize; nx], vec![0.0f64; nx + 1]),
        |(row_in, v, z), (y, row_out)| {
            let src = &zero_mask[y * nx..(y + 1) * nx];
            for x in 0..nx {
                row_in[x] = if src[x] { 0.0 } else { f64::INFINITY };
            }
            edt_1d_into(row_in, row_out, v, z);
        },
    );

    // Transpose tmp (ny x nx) -> col_tmp (nx x ny) for contiguous column passes
    let mut col_tmp = vec![0.0f64; n];
    for y in 0..ny {
        let row = &tmp[y * nx..(y + 1) * nx];
        for x in 0..nx {
            col_tmp[x * ny + y] = row[x];
        }
    }

    // Pass 2: 1D EDT along columns (now contiguous)
    let mut col_out = vec![0.0f64; n];
    col_out
        .par_chunks_exact_mut(ny)
        .zip(col_tmp.par_chunks_exact(ny))
        .for_each_init(
            || (vec![0usize; ny], vec![0.0f64; ny + 1]),
            |(v, z), (dst_col, src_col)| {
                edt_1d_into(src_col, dst_col, v, z);
                for val in dst_col.iter_mut() {
                    *val = val.sqrt();
                }
            },
        );

    // Transpose back to row-major (ny x nx)
    let mut out = vec![0.0f64; n];
    for x in 0..nx {
        let col = &col_out[x * ny..(x + 1) * ny];
        for y in 0..ny {
            out[y * nx + x] = col[y];
        }
    }
    out
}

/// Exact 2D Euclidean Signed Distance Function in pixels (positive inside, negative outside).
pub fn signed_distance_field(binary_mask: &[f64], nx: usize, ny: usize) -> Vec<f64> {
    let n = nx * ny;
    debug_assert_eq!(binary_mask.len(), n);
    let inside: Vec<bool> = binary_mask.iter().map(|&v| v >= 0.5).collect();
    let any_in = inside.iter().any(|&b| b);
    if !any_in {
        return vec![-1.0; n];
    }
    let all_in = inside.iter().all(|&b| b);
    if all_in {
        return vec![1.0; n];
    }
    let outside: Vec<bool> = inside.iter().map(|&b| !b).collect();
    let (d_out, d_in) = rayon::join(|| edt_2d(&outside, nx, ny), || edt_2d(&inside, nx, ny));
    (0..n)
        .map(|i| {
            if inside[i] {
                (d_out[i] - 0.5).max(0.25)
            } else {
                -(d_in[i] - 0.5).max(0.25)
            }
        })
        .collect()
}

/// Upwind Godunov PDE reinitialization restoring `|grad(phi)| = 1` (`[shen2009levelset]`).
pub fn reinitialize_sdf(
    phi: &[f64],
    nx: usize,
    ny: usize,
    steps: usize,
    dt: f64,
    clamp_px: f64,
) -> Vec<f64> {
    let n = nx * ny;
    debug_assert_eq!(phi.len(), n);
    let sign: Vec<f64> = phi.iter().map(|&p0| p0 / (p0 * p0 + 1.0).sqrt()).collect();
    let mut cur = phi.to_vec();
    let mut next = vec![0.0f64; n];

    for _ in 0..steps {
        for y in 0..ny {
            let ym = y.saturating_sub(1);
            let yp = (y + 1).min(ny - 1);
            let row_off = y * nx;
            let row_m = ym * nx;
            let row_p = yp * nx;
            for x in 0..nx {
                let xm = x.saturating_sub(1);
                let xp = (x + 1).min(nx - 1);
                let idx = row_off + x;
                let center = cur[idx];
                let s = sign[idx];

                let a = center - cur[row_off + xm];
                let b = cur[row_off + xp] - center;
                let c = center - cur[row_m + x];
                let d = cur[row_p + x] - center;

                let grad_norm = if s >= 0.0 {
                    let gx = a.max(0.0).max((-b).max(0.0));
                    let gy = c.max(0.0).max((-d).max(0.0));
                    gx.hypot(gy)
                } else {
                    let gx = (-a).max(0.0).max(b.max(0.0));
                    let gy = (-c).max(0.0).max(d.max(0.0));
                    gx.hypot(gy)
                };
                next[idx] = (center - dt * s * (grad_norm - 1.0)).clamp(-clamp_px, clamp_px);
            }
        }
        std::mem::swap(&mut cur, &mut next);
    }
    cur
}

/// Level-set mean curvature term `kappa * |grad(phi)|` (`[shen2009levelset]`).
pub fn mean_curvature_flow(phi: &[f64], nx: usize, ny: usize, clamp: f64) -> Vec<f64> {
    let mut out = vec![0.0f64; nx * ny];
    if ny < 3 || nx < 3 {
        return out;
    }
    for y in 1..(ny - 1) {
        let row = y * nx;
        for x in 1..(nx - 1) {
            let idx = row + x;
            let px = 0.5 * (phi[idx + 1] - phi[idx - 1]);
            let py = 0.5 * (phi[idx + nx] - phi[idx - nx]);
            let pxx = phi[idx + 1] - 2.0 * phi[idx] + phi[idx - 1];
            let pyy = phi[idx + nx] - 2.0 * phi[idx] + phi[idx - nx];
            let pxy = 0.25
                * (phi[idx + nx + 1] - phi[idx + nx - 1] - phi[idx - nx + 1] + phi[idx - nx - 1]);
            let grad2 = px * px + py * py + 1e-6;
            out[idx] = ((pxx * py * py - 2.0 * px * py * pxy + pyy * px * px) / grad2)
                .clamp(-clamp, clamp);
        }
    }
    out
}

/// Isotropic smoothed Total Variation `sum sqrt(dx^2 + dy^2 + eps)` and exact gradient.
pub fn tv_loss_and_grad(mask: &[f64], nx: usize, ny: usize, eps: f64) -> (f64, Vec<f64>) {
    let n = nx * ny;
    debug_assert_eq!(mask.len(), n);
    let mut tv = 0.0;
    let mut grad = vec![0.0f64; n];

    for y in 0..ny {
        let yp1 = (y + 1).min(ny - 1);
        let row = y * nx;
        let row_p = yp1 * nx;
        for x in 0..nx {
            let xp1 = (x + 1).min(nx - 1);
            let idx = row + x;
            let m0 = mask[idx];
            let dx = mask[row + xp1] - m0;
            let dy = mask[row_p + x] - m0;
            let norm = (dx * dx + dy * dy + eps).sqrt();
            tv += norm;
            let inv = 1.0 / norm;
            grad[idx] -= (dx + dy) * inv;
            if xp1 != x {
                grad[row + xp1] += dx * inv;
            }
            if yp1 != y {
                grad[row_p + x] += dy * inv;
            }
        }
    }
    (tv, grad)
}

/// Differentiable grayscale morphological dilation (`is_max = true`) or erosion (`is_max = false`)
/// for an arbitrary structuring element specified as `(dy, dx)` pixel offsets.
///
/// Returns `(output, arg_flat_idx)` where `arg_flat_idx[i]` is the winning flat source pixel index
/// in `0..nx*ny` (tie-broken identically to NumPy's first-occurrence `argmax`/`argmin`).
pub fn morph_extremum(
    field: &[f64],
    nx: usize,
    ny: usize,
    offsets_yx: &[(isize, isize)],
    is_max: bool,
) -> (Vec<f64>, Vec<u32>) {
    let n = nx * ny;
    debug_assert_eq!(field.len(), n);
    let mut out = vec![0.0f64; n];
    let mut arg_idx = vec![0u32; n];
    if n == 0 || offsets_yx.is_empty() {
        return (out, arg_idx);
    }
    let nx_i = nx as isize;
    let ny_i = ny as isize;

    let mut max_abs_dy = 0isize;
    let mut max_abs_dx = 0isize;
    for &(dy, dx) in offsets_yx {
        max_abs_dy = max_abs_dy.max(dy.abs());
        max_abs_dx = max_abs_dx.max(dx.abs());
    }
    let y_lo = max_abs_dy as usize;
    let y_hi = ny.saturating_sub(max_abs_dy as usize);
    let x_lo = max_abs_dx as usize;
    let x_hi = nx.saturating_sub(max_abs_dx as usize);

    // Precompute flat signed deltas for the fast interior loop (no bounds checks!)
    let flat_deltas: Vec<isize> = offsets_yx.iter().map(|&(dy, dx)| dy * nx_i + dx).collect();

    for y in 0..ny {
        let row = y * nx;
        let interior_y = y >= y_lo && y < y_hi;
        for x in 0..nx {
            let idx = row + x;
            let mut best_val = if is_max {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            };
            let mut best_src = idx as u32;

            if interior_y && x >= x_lo && x < x_hi {
                let idx_i = idx as isize;
                for &delta in &flat_deltas {
                    let src = (idx_i + delta) as usize;
                    let v = field[src];
                    if (is_max && v > best_val) || (!is_max && v < best_val) {
                        best_val = v;
                        best_src = src as u32;
                    }
                }
            } else {
                let yi = y as isize;
                let xi = x as isize;
                for &(dy, dx) in offsets_yx {
                    let sy = yi + dy;
                    let sx = xi + dx;
                    if sy >= 0 && sy < ny_i && sx >= 0 && sx < nx_i {
                        let src = (sy as usize) * nx + (sx as usize);
                        let v = field[src];
                        if (is_max && v > best_val) || (!is_max && v < best_val) {
                            best_val = v;
                            best_src = src as u32;
                        }
                    }
                }
            }
            out[idx] = best_val;
            arg_idx[idx] = best_src;
        }
    }

    (out, arg_idx)
}

/// Exact scatter VJP for [`morph_extremum`].
pub fn morph_extremum_vjp(grad_out: &[f64], arg_idx: &[u32]) -> Vec<f64> {
    let mut grad_in = vec![0.0f64; grad_out.len()];
    for (&g, &src) in grad_out.iter().zip(arg_idx.iter()) {
        grad_in[src as usize] += g;
    }
    grad_in
}

/// O(N) separable 2D uniform box filter (`kernel_size` odd) with zero or edge padding.
pub fn box_filter(
    field: &[f64],
    nx: usize,
    ny: usize,
    kernel_size: usize,
    edge_pad: bool,
) -> Vec<f64> {
    let n = nx * ny;
    debug_assert_eq!(field.len(), n);
    if kernel_size <= 1 || n == 0 {
        return field.to_vec();
    }
    let r = kernel_size / 2;
    let inv_k = 1.0 / kernel_size as f64;
    let mut horiz = vec![0.0f64; n];

    // Horizontal pass via prefix sum per row
    let mut prefix = vec![0.0f64; nx + 1];
    for y in 0..ny {
        let row = &field[y * nx..(y + 1) * nx];
        let dst = &mut horiz[y * nx..(y + 1) * nx];
        prefix[0] = 0.0;
        for x in 0..nx {
            prefix[x + 1] = prefix[x] + row[x];
        }
        let first = row[0];
        let last = row[nx - 1];
        for (x, out_val) in dst.iter_mut().enumerate().take(nx) {
            let lo = x.saturating_sub(r);
            let hi = (x + r + 1).min(nx);
            let mut s = prefix[hi] - prefix[lo];
            if edge_pad {
                if x < r {
                    s += (r - x) as f64 * first;
                }
                if x + r + 1 > nx {
                    s += (x + r + 1 - nx) as f64 * last;
                }
            }
            *out_val = s * inv_k;
        }
    }

    // Vertical pass via prefix sum per column
    let mut out = vec![0.0f64; n];
    let mut col_prefix = vec![0.0f64; ny + 1];
    for x in 0..nx {
        col_prefix[0] = 0.0;
        for y in 0..ny {
            col_prefix[y + 1] = col_prefix[y] + horiz[y * nx + x];
        }
        let first = horiz[x];
        let last = horiz[(ny - 1) * nx + x];
        for y in 0..ny {
            let lo = y.saturating_sub(r);
            let hi = (y + r + 1).min(ny);
            let mut s = col_prefix[hi] - col_prefix[lo];
            if edge_pad {
                if y < r {
                    s += (r - y) as f64 * first;
                }
                if y + r + 1 > ny {
                    s += (y + r + 1 - ny) as f64 * last;
                }
            }
            out[y * nx + x] = s * inv_k;
        }
    }
    out
}

/// Exact transpose VJP of [`box_filter`].
pub fn box_filter_vjp(
    grad_out: &[f64],
    nx: usize,
    ny: usize,
    kernel_size: usize,
    edge_pad: bool,
) -> Vec<f64> {
    let n = nx * ny;
    debug_assert_eq!(grad_out.len(), n);
    if kernel_size <= 1 || n == 0 {
        return grad_out.to_vec();
    }
    if !edge_pad {
        return box_filter(grad_out, nx, ny, kernel_size, false);
    }
    let r = kernel_size / 2;
    let inv_k = 1.0 / kernel_size as f64;

    // Adjoint of vertical edge-padded box filter
    let mut vert = vec![0.0f64; n];
    for x in 0..nx {
        // Interior transpose: sum_{y': |y' - y| <= r} g[y'] * inv_k
        // Edge folding: every y' < r adds (r - y') * g[y'] * inv_k to y = 0;
        // every y' + r >= ny adds (y' + r + 1 - ny) * g[y'] * inv_k to y = ny - 1.
        let mut col_prefix = vec![0.0f64; ny + 1];
        for y in 0..ny {
            col_prefix[y + 1] = col_prefix[y] + grad_out[y * nx + x];
        }
        let mut top_extra = 0.0;
        let mut bot_extra = 0.0;
        for y in 0..ny {
            let g = grad_out[y * nx + x];
            if y < r {
                top_extra += (r - y) as f64 * g;
            }
            if y + r + 1 > ny {
                bot_extra += (y + r + 1 - ny) as f64 * g;
            }
            let lo = y.saturating_sub(r);
            let hi = (y + r + 1).min(ny);
            vert[y * nx + x] = (col_prefix[hi] - col_prefix[lo]) * inv_k;
        }
        vert[x] += top_extra * inv_k;
        vert[(ny - 1) * nx + x] += bot_extra * inv_k;
    }

    // Adjoint of horizontal edge-padded box filter
    let mut out = vec![0.0f64; n];
    let mut row_prefix = vec![0.0f64; nx + 1];
    for y in 0..ny {
        let row = &vert[y * nx..(y + 1) * nx];
        let dst = &mut out[y * nx..(y + 1) * nx];
        row_prefix[0] = 0.0;
        for x in 0..nx {
            row_prefix[x + 1] = row_prefix[x] + row[x];
        }
        let mut left_extra = 0.0;
        let mut right_extra = 0.0;
        for x in 0..nx {
            let g = row[x];
            if x < r {
                left_extra += (r - x) as f64 * g;
            }
            if x + r + 1 > nx {
                right_extra += (x + r + 1 - nx) as f64 * g;
            }
            let lo = x.saturating_sub(r);
            let hi = (x + r + 1).min(nx);
            dst[x] = (row_prefix[hi] - row_prefix[lo]) * inv_k;
        }
        dst[0] += left_extra * inv_k;
        dst[nx - 1] += right_extra * inv_k;
    }
    out
}

/// Paper-standard binary mask manufacturability metrics.
#[derive(Debug, Clone)]
pub struct MaskComplexityMetrics {
    pub island_count: usize,
    pub min_shape_area_nm2: f64,
    pub min_shape_distance_nm: Option<f64>,
    pub shot_count: usize,
    pub area_nm2: f64,
    pub perimeter_nm: f64,
}

/// Compute island count, MSA, MSD, horizontal shot count, area, and perimeter in Rust.
pub fn mask_complexity(mask: &[f64], nx: usize, ny: usize, pixel_nm: f64) -> MaskComplexityMetrics {
    let n = nx * ny;
    debug_assert_eq!(mask.len(), n);
    let bin: Vec<bool> = mask.iter().map(|&v| v >= 0.5).collect();

    let mut area_px = 0usize;
    let mut edges = 0usize;
    for y in 0..ny {
        let row = y * nx;
        for x in 0..nx {
            let b = bin[row + x];
            if b {
                area_px += 1;
                if x == 0 || !bin[row + x - 1] {
                    edges += 1;
                }
                if x + 1 == nx || !bin[row + x + 1] {
                    edges += 1;
                }
                if y == 0 || !bin[row - nx + x] {
                    edges += 1;
                }
                if y + 1 == ny || !bin[row + nx + x] {
                    edges += 1;
                }
            }
        }
    }

    // 4-connected components via iterative BFS
    let mut labels = vec![0u32; n];
    let mut comp_counts: Vec<usize> = Vec::new();
    let mut queue: Vec<usize> = Vec::new();
    for start in 0..n {
        if !bin[start] || labels[start] != 0 {
            continue;
        }
        let cid = (comp_counts.len() + 1) as u32;
        labels[start] = cid;
        queue.clear();
        queue.push(start);
        let mut head = 0usize;
        while head < queue.len() {
            let cur = queue[head];
            head += 1;
            let y = cur / nx;
            let x = cur % nx;
            if x > 0 && bin[cur - 1] && labels[cur - 1] == 0 {
                labels[cur - 1] = cid;
                queue.push(cur - 1);
            }
            if x + 1 < nx && bin[cur + 1] && labels[cur + 1] == 0 {
                labels[cur + 1] = cid;
                queue.push(cur + 1);
            }
            if y > 0 && bin[cur - nx] && labels[cur - nx] == 0 {
                labels[cur - nx] = cid;
                queue.push(cur - nx);
            }
            if y + 1 < ny && bin[cur + nx] && labels[cur + nx] == 0 {
                labels[cur + nx] = cid;
                queue.push(cur + nx);
            }
        }
        comp_counts.push(queue.len());
    }

    let island_count = comp_counts.len();
    let msa_nm2 = comp_counts
        .iter()
        .copied()
        .min()
        .map_or(0.0, |c| c as f64 * pixel_nm * pixel_nm);

    // Exact Minimum Shape Distance (MSD) between distinct islands
    let msd_nm = if island_count >= 2 {
        let mut boundary: Vec<(usize, usize, u32)> = Vec::new();
        for y in 0..ny {
            let row = y * nx;
            for x in 0..nx {
                let lbl = labels[row + x];
                if lbl == 0 {
                    continue;
                }
                let is_b = x == 0
                    || x + 1 == nx
                    || y == 0
                    || y + 1 == ny
                    || labels[row + x - 1] != lbl
                    || labels[row + x + 1] != lbl
                    || labels[row - nx + x] != lbl
                    || labels[row + nx + x] != lbl;
                if is_b {
                    boundary.push((y, x, lbl));
                }
            }
        }
        if boundary.len() <= 4000 {
            let mut min_d2 = usize::MAX;
            for i in 0..boundary.len() {
                let (y1, x1, l1) = boundary[i];
                for &(y2, x2, l2) in &boundary[i + 1..] {
                    if l1 != l2 {
                        let dy = y1.abs_diff(y2);
                        let dx = x1.abs_diff(x2);
                        let d2 = dx * dx + dy * dy;
                        if d2 < min_d2 {
                            min_d2 = d2;
                        }
                    }
                }
            }
            Some((min_d2 as f64).sqrt() * pixel_nm)
        } else {
            let mut best = f64::INFINITY;
            for cid in 1..=(island_count as u32) {
                let comp: Vec<bool> = labels.iter().map(|&l| l == cid).collect();
                let dist = edt_2d(&comp, nx, ny);
                for i in 0..n {
                    if labels[i] != 0 && labels[i] != cid && dist[i] < best {
                        best = dist[i];
                    }
                }
            }
            Some(best * pixel_nm)
        }
    } else {
        None
    };

    // Horizontal-strip Manhattan shot count
    let mut prev_runs: Vec<(usize, usize)> = Vec::new();
    let mut curr_runs: Vec<(usize, usize)> = Vec::new();
    let mut shot_count = 0usize;
    for y in 0..ny {
        curr_runs.clear();
        let row = y * nx;
        let mut x = 0usize;
        while x < nx {
            if bin[row + x] {
                let s = x;
                while x < nx && bin[row + x] {
                    x += 1;
                }
                curr_runs.push((s, x));
            } else {
                x += 1;
            }
        }
        // Both prev_runs and curr_runs are sorted by start; count runs not in prev_runs
        let mut pi = 0usize;
        for &run in &curr_runs {
            while pi < prev_runs.len() && prev_runs[pi] < run {
                pi += 1;
            }
            if pi >= prev_runs.len() || prev_runs[pi] != run {
                shot_count += 1;
            }
        }
        std::mem::swap(&mut prev_runs, &mut curr_runs);
    }

    MaskComplexityMetrics {
        island_count,
        min_shape_area_nm2: msa_nm2,
        min_shape_distance_nm: msd_nm,
        shot_count,
        area_nm2: area_px as f64 * pixel_nm * pixel_nm,
        perimeter_nm: edges as f64 * pixel_nm,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edt_and_sdf_are_exact() {
        let nx = 24;
        let ny = 20;
        let mut mask = vec![0.0; nx * ny];
        for y in 5..15 {
            for x in 6..18 {
                mask[y * nx + x] = 1.0;
            }
        }
        let sdf = signed_distance_field(&mask, nx, ny);
        // Center pixel (y=10, x=12): nearest outside is y=4 (dist=6) or y=15 (dist=5) -> 5 - 0.5 = 4.5
        assert!((sdf[10 * nx + 12] - 4.5).abs() < 1e-12);
        // Outside pixel (y=2, x=3): nearest inside is (y=5, x=6) -> hypot(3, 3) - 0.5
        let expected = -(3.0f64.hypot(3.0) - 0.5);
        assert!((sdf[2 * nx + 3] - expected).abs() < 1e-12);
    }

    #[test]
    fn box_filter_vjp_matches_dot_product_identity() {
        let nx = 13;
        let ny = 11;
        let x: Vec<f64> = (0..nx * ny).map(|i| ((i * 7) as f64).sin()).collect();
        let g: Vec<f64> = (0..nx * ny).map(|i| ((i * 11) as f64).cos()).collect();
        for edge_pad in [false, true] {
            for k in [3, 5] {
                let y = box_filter(&x, nx, ny, k, edge_pad);
                let gx = box_filter_vjp(&g, nx, ny, k, edge_pad);
                let lhs: f64 = y.iter().zip(&g).map(|(a, b)| a * b).sum();
                let rhs: f64 = x.iter().zip(&gx).map(|(a, b)| a * b).sum();
                assert!(
                    (lhs - rhs).abs() < 1e-11,
                    "edge_pad={edge_pad} k={k} lhs={lhs} rhs={rhs}"
                );
            }
        }
    }
}
