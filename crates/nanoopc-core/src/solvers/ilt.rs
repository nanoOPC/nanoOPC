use std::time::Instant;

use crate::citation::citations_by_keys;
use crate::error::Result;
use crate::metrology::{EvaluationSummary, PreparedTarget};
use crate::raster::binarize_mask;
use crate::raster::{GridSpec, extract_contours};
use crate::solvers::{
    IterationRecord, SolverCategory, SolverConfig, SolverKind, SolverMetadata, SolverOutput,
};

pub fn metadata_pixel() -> SolverMetadata {
    SolverMetadata {
        id: "ilt_pixel".into(),
        display_name: "Continuous Pixel ILT (Poonawala & Milanfar)".into(),
        category: SolverCategory::PixelIlt,
        summary_en: "Gradient-based Inverse Lithography Technology using sigmoid mask relaxation, differentiable resist, L2 pattern fidelity, Total Variation smoothness, and binarization regularization with exact SOCS adjoint FFT gradients.".into(),
        summary_zh: "基于连续像素松弛的反演光刻（ILT）：采用 Sigmoid 掩膜参数化、可微光刻胶、L2 保真度、全变分（TV）平滑与二值化正则项，利用精确 SOCS 伴随 FFT 梯度与 Adam 优化求解并矢量化导出 OASIS。".into(),
        formulation: "min_P 0.5*||Z(M(P)) - Z*||_2^2 + lambda_TV*TV(M) + lambda_bin*sum(M*(1-M)), M = sigmoid(theta_M * P)".into(),
        citations: citations_by_keys(&["poonawala2007ilt", "hopkins1953", "pati1994socs", "kingma2014adam"]),
    }
}

pub fn metadata_mosaic() -> SolverMetadata {
    SolverMetadata {
        id: "ilt_mosaic".into(),
        display_name: "Process-Window-Aware ILT (MOSAIC-style, Gao et al.)".into(),
        category: SolverCategory::ProcessWindowIlt,
        summary_en: "Multi-corner process-window-aware ILT jointly minimizing nominal pattern error and PVBand width across focus/dose corners via exact multi-corner SOCS adjoints, benchmarked on ICCAD-2013 metrics.".into(),
        summary_zh: "工艺窗口感知反演光刻（MOSAIC 风格）：联合优化标称图形误差与多工艺角（焦深/剂量）PVBand 面积，使用多工艺角精确 SOCS 伴随梯度并按 ICCAD-2013 指标评估。".into(),
        formulation: "min_P ||Z_nom - Z*||_2^2 + w_pvb*||Z_outer - Z_inner||_2^2 + 0.5*(||Z_outer - Z*||^2 + ||Z_inner - Z*||^2) + lambda_TV*TV(M) + lambda_bin*B(M)".into(),
        citations: citations_by_keys(&["gao2014mosaic", "banerjee2013iccad", "poonawala2007ilt", "zheng2023openilt", "kingma2014adam"]),
    }
}

pub fn metadata_levelset() -> SolverMetadata {
    SolverMetadata {
        id: "ilt_levelset".into(),
        display_name: "Level-Set Curvilinear ILT (Shen, Wong & Lam)".into(),
        category: SolverCategory::LevelSetIlt,
        summary_en: "Signed-Distance-Function (SDF) level-set mask evolution driven by exact SOCS adjoint velocity with mean-curvature regularization and upwind PDE reinitialization, generating smooth curvilinear OASIS masks and emergent SRAFs.".into(),
        summary_zh: "水平集（Level-Set）曲线反演光刻：以有符号距离函数（SDF）表示掩膜轮廓，由精确 SOCS 伴随速度场与曲率正则化驱动演化并周期性重新初始化，自然生成平滑曲线掩膜与次分辨率辅助图形（SRAF）。".into(),
        formulation: "d(phi)/dt = -delta_eps(phi)*dL/dM + lambda_k*div(grad(phi)/|grad(phi)|)*|grad(phi)|, M = H_eps(phi)".into(),
        citations: citations_by_keys(&["shen2009levelset", "shen2011robust_levelset", "hopkins1953", "pati1994socs"]),
    }
}

/// Compute isotropic smoothed Total Variation (TV) value and gradient wrt `m` on an `(nx, ny)` grid.
fn tv_value_and_grad(m: &[f64], nx: usize, ny: usize) -> (f64, Vec<f64>) {
    let eps2 = 1e-4;
    let mut tv = 0.0;
    let mut grad = vec![0.0f64; nx * ny];

    for y in 0..ny {
        let ym1 = y.saturating_sub(1);
        let yp1 = (y + 1).min(ny - 1);
        for x in 0..nx {
            let xm1 = x.saturating_sub(1);
            let xp1 = (x + 1).min(nx - 1);
            let idx = y * nx + x;
            let dx = m[y * nx + xp1] - m[idx];
            let dy = m[yp1 * nx + x] - m[idx];
            let norm = (dx * dx + dy * dy + eps2).sqrt();
            tv += norm;

            // Divergence contribution (adjoint of forward difference)
            let inv = 1.0 / norm;
            grad[idx] -= (dx + dy) * inv;
            if xp1 != x {
                grad[y * nx + xp1] += dx * inv;
            }
            if yp1 != y {
                grad[yp1 * nx + x] += dy * inv;
            }
            let _ = (xm1, ym1);
        }
    }
    (tv, grad)
}

/// Initialize latent parameter `P` from target binary mask so `sigmoid(theta_m * P)` starts at 0.85/0.15.
fn init_latent_param(target: &[f64], theta_m: f64) -> Vec<f64> {
    let p_hi = (0.85f64 / 0.15f64).ln() / theta_m;
    let p_lo = (0.15f64 / 0.85f64).ln() / theta_m;
    target
        .iter()
        .map(|&t| if t >= 0.5 { p_hi } else { p_lo })
        .collect()
}

pub(super) fn solve_gradient_ilt<F>(
    target: &PreparedTarget<'_>,
    cfg: &SolverConfig,
    metrics_before: &EvaluationSummary,
    on_progress: &mut F,
) -> Result<SolverOutput>
where
    F: FnMut(&IterationRecord, usize) -> bool,
{
    let sim = target.simulator();
    let target_binary = target.binary_mask();
    let process_window_aware = cfg.solver == SolverKind::IltMosaic;
    let n = sim.grid.len();
    let nx = sim.grid.nx;
    let ny = sim.grid.ny;
    let theta_m = cfg.mask_steepness.max(1.0);
    let theta_z = cfg.resist_steepness.max(5.0);

    let mut p = init_latent_param(target_binary, theta_m);
    let mut adam_m = vec![0.0f64; n];
    let mut adam_v = vec![0.0f64; n];
    let beta1: f64 = 0.9;
    let beta2: f64 = 0.999;
    let adam_eps = 1e-8;

    let mut best_binary = target_binary.to_vec();
    let mut best_cont = target_binary.to_vec();
    let pvb_score_weight = if process_window_aware {
        cfg.pvb_weight.max(0.5)
    } else {
        0.0
    };
    let mut best_score =
        metrics_before.l2_error_pixels + pvb_score_weight * metrics_before.pvband_pixels;
    let mut best_iter = 0usize;

    let mut history = Vec::with_capacity(cfg.max_iters + 1);
    let rec0 = IterationRecord::from_metrics(
        metrics_before,
        0,
        best_score,
        0.0,
        true,
        "unoptimized baseline",
    );
    let _ = on_progress(&rec0, cfg.max_iters);
    history.push(rec0);

    let has_pw = process_window_aware && sim.corners.len() >= 3;
    let mut stop_reason = "reached_max_iters".to_string();

    for iter in 1..=cfg.max_iters {
        let iter_t0 = Instant::now();
        let progress = iter as f64 / cfg.max_iters.max(1) as f64;

        // Forward sigmoid mask M = sigmoid(theta_m * P)
        let mut mask = vec![0.0f64; n];
        let mut dm_dp = vec![0.0f64; n];
        for i in 0..n {
            let arg = (theta_m * p[i]).clamp(-30.0, 30.0);
            let s = 1.0 / (1.0 + (-arg).exp());
            mask[i] = s;
            dm_dp[i] = theta_m * s * (1.0 - s);
        }

        // Nominal forward + exact analytical adjoint
        let cache_nom = sim.forward_corner_cached(&mask, 0);
        let (z_nom, dz_nom) = sim
            .params
            .resist
            .apply_sigmoid(&cache_nom.aerial_image, theta_z);

        let mut loss = 0.0;
        let mut g_i_nom = vec![0.0f64; n];
        for i in 0..n {
            let diff = z_nom[i] - target_binary[i];
            loss += 0.5 * diff * diff;
            g_i_nom[i] = diff * dz_nom[i];
        }
        let mut grad_m = sim.adjoint_from_cache(0, &cache_nom, &g_i_nom);

        // MOSAIC process-window multi-corner loss: PVBand ||Z_out - Z_in||^2 + corner fidelity
        if has_pw {
            let cache_out = sim.forward_corner_cached(&mask, 1);
            let cache_in = sim.forward_corner_cached(&mask, 2);
            let (z_out, dz_out) = sim
                .params
                .resist
                .apply_sigmoid(&cache_out.aerial_image, theta_z);
            let (z_in, dz_in) = sim
                .params
                .resist
                .apply_sigmoid(&cache_in.aerial_image, theta_z);

            let w_pvb = cfg.pvb_weight;
            let w_corner = 0.35;
            let mut g_i_out = vec![0.0f64; n];
            let mut g_i_in = vec![0.0f64; n];

            for i in 0..n {
                let pvb = z_out[i] - z_in[i];
                let d_out = z_out[i] - target_binary[i];
                let d_in = z_in[i] - target_binary[i];
                loss += 0.5 * w_pvb * pvb * pvb + 0.5 * w_corner * (d_out * d_out + d_in * d_in);
                g_i_out[i] = (w_pvb * pvb + w_corner * d_out) * dz_out[i];
                g_i_in[i] = (-w_pvb * pvb + w_corner * d_in) * dz_in[i];
            }

            let grad_m_out = sim.adjoint_from_cache(1, &cache_out, &g_i_out);
            let grad_m_in = sim.adjoint_from_cache(2, &cache_in, &g_i_in);
            for i in 0..n {
                grad_m[i] += grad_m_out[i] + grad_m_in[i];
            }
        }

        // Smooth TV regularization + progressive binarization penalty M*(1-M)
        let (tv_val, tv_grad) = tv_value_and_grad(&mask, nx, ny);
        let bin_w = cfg.bin_weight * (0.2 + 1.6 * progress);
        loss += cfg.tv_weight * tv_val;
        for i in 0..n {
            loss += bin_w * mask[i] * (1.0 - mask[i]);
            grad_m[i] += cfg.tv_weight * tv_grad[i] + bin_w * (1.0 - 2.0 * mask[i]);
        }

        // Chain rule to latent P and the bias-corrected Adam step [kingma2014adam].
        let lr = cfg.learning_rate * (1.0 - 0.4 * progress);
        let b1_corr = 1.0 - beta1.powi(iter as i32);
        let b2_corr = 1.0 - beta2.powi(iter as i32);
        for i in 0..n {
            let g_p = grad_m[i] * dm_dp[i];
            adam_m[i] = beta1 * adam_m[i] + (1.0 - beta1) * g_p;
            adam_v[i] = beta2 * adam_v[i] + (1.0 - beta2) * g_p * g_p;
            let m_hat = adam_m[i] / b1_corr;
            let v_hat = adam_v[i] / b2_corr;
            p[i] = (p[i] - lr * m_hat / (v_hat.sqrt() + adam_eps)).clamp(-4.0, 4.0);
        }

        // Evaluate binarized mask on exact litho metrics
        let cand_cont: Vec<f64> = p
            .iter()
            .map(|&pv| 1.0 / (1.0 + (-(theta_m * pv).clamp(-30.0, 30.0)).exp()))
            .collect();
        let cand_bin = binarize_mask(&cand_cont);

        let (metrics, _, _) = target.evaluate(&cand_bin, cfg.epe_tolerance_nm);
        let score = metrics.l2_error_pixels + pvb_score_weight * metrics.pvband_pixels;
        let accepted = score < best_score - 1e-4;
        if accepted {
            best_score = score;
            best_iter = iter;
            best_binary = cand_bin;
            best_cont = cand_cont;
        }

        let rec = IterationRecord::from_metrics(
            &metrics,
            iter,
            loss,
            iter_t0.elapsed().as_secs_f64() * 1000.0,
            accepted,
            if accepted {
                "new best binarized mask"
            } else {
                "gradient step"
            },
        );
        let keep_going = on_progress(&rec, cfg.max_iters);
        history.push(rec);

        if !keep_going {
            stop_reason = "cancelled".into();
            break;
        }
    }

    let optimized_polygons = extract_contours(&best_cont, &sim.grid, 0.5, cfg.simplify_tol_nm);

    Ok(SolverOutput {
        optimized_polygons,
        optimized_mask_continuous: best_cont,
        optimized_mask_binary: best_binary,
        final_segment_shifts_nm: None,
        history,
        best_iteration: best_iter,
        stop_reason,
    })
}

/// Compute exact 2D Chamfer/Fast-Sweeping Signed Distance Function (in pixels) from a binary mask.
/// Positive inside mask (`target >= 0.5`), negative outside.
fn compute_initial_sdf(binary: &[f64], nx: usize, ny: usize) -> Vec<f64> {
    let inf: f64 = 1e6;
    let dist_to = |inside_target: bool| -> Vec<f64> {
        let mut d: Vec<f64> = vec![inf; nx * ny];
        for i in 0..(nx * ny) {
            let is_in = binary[i] >= 0.5;
            if is_in == inside_target {
                d[i] = 0.0;
            }
        }
        // Forward sweep
        for y in 0..ny {
            for x in 0..nx {
                let idx = y * nx + x;
                let mut v = d[idx];
                if x > 0 {
                    v = v.min(d[idx - 1] + 1.0);
                }
                if y > 0 {
                    v = v.min(d[idx - nx] + 1.0);
                }
                if x > 0 && y > 0 {
                    v = v.min(d[idx - nx - 1] + std::f64::consts::SQRT_2);
                }
                if x + 1 < nx && y > 0 {
                    v = v.min(d[idx - nx + 1] + std::f64::consts::SQRT_2);
                }
                d[idx] = v;
            }
        }
        // Backward sweep
        for y in (0..ny).rev() {
            for x in (0..nx).rev() {
                let idx = y * nx + x;
                let mut v = d[idx];
                if x + 1 < nx {
                    v = v.min(d[idx + 1] + 1.0);
                }
                if y + 1 < ny {
                    v = v.min(d[idx + nx] + 1.0);
                }
                if x + 1 < nx && y + 1 < ny {
                    v = v.min(d[idx + nx + 1] + std::f64::consts::SQRT_2);
                }
                if x > 0 && y + 1 < ny {
                    v = v.min(d[idx + nx - 1] + std::f64::consts::SQRT_2);
                }
                d[idx] = v;
            }
        }
        d
    };

    let d_out = dist_to(false); // distance to nearest background (positive inside)
    let d_in = dist_to(true); // distance to nearest foreground (positive outside)
    (0..(nx * ny))
        .map(|i| {
            if binary[i] >= 0.5 {
                (d_out[i] - 0.5).max(0.25)
            } else {
                -(d_in[i] - 0.5).max(0.25)
            }
        })
        .collect()
}

/// Upwind Godunov PDE reinitialization: $\phi_\tau + \text{sign}(\phi_0)(|\nabla\phi| - 1) = 0$.
fn reinitialize_sdf(phi: &mut [f64], nx: usize, ny: usize, steps: usize) {
    let phi0 = phi.to_vec();
    let dt = 0.35;
    let mut next = phi.to_vec();

    for _ in 0..steps {
        for y in 0..ny {
            let ym = y.saturating_sub(1);
            let yp = (y + 1).min(ny - 1);
            for x in 0..nx {
                let xm = x.saturating_sub(1);
                let xp = (x + 1).min(nx - 1);
                let idx = y * nx + x;
                let p0 = phi0[idx];
                let s = p0 / (p0 * p0 + 1.0).sqrt();

                let a = phi[idx] - phi[y * nx + xm];
                let b = phi[y * nx + xp] - phi[idx];
                let c = phi[idx] - phi[ym * nx + x];
                let d = phi[yp * nx + x] - phi[idx];

                let grad_norm = if s >= 0.0 {
                    let gx = a.max(0.0).max((-b).max(0.0));
                    let gy = c.max(0.0).max((-d).max(0.0));
                    gx.hypot(gy)
                } else {
                    let gx = (-a).max(0.0).max(b.max(0.0));
                    let gy = (-c).max(0.0).max(d.max(0.0));
                    gx.hypot(gy)
                };

                next[idx] = (phi[idx] - dt * s * (grad_norm - 1.0)).clamp(-25.0, 25.0);
            }
        }
        phi.copy_from_slice(&next);
    }
}

/// Compute mean curvature term $\kappa |\nabla \phi| = \nabla \cdot (\nabla\phi / |\nabla\phi|) |\nabla\phi|$.
fn curvature_flow(phi: &[f64], nx: usize, ny: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; nx * ny];
    for y in 1..(ny.saturating_sub(1)) {
        for x in 1..(nx.saturating_sub(1)) {
            let idx = y * nx + x;
            let px = 0.5 * (phi[idx + 1] - phi[idx - 1]);
            let py = 0.5 * (phi[idx + nx] - phi[idx - nx]);
            let pxx = phi[idx + 1] - 2.0 * phi[idx] + phi[idx - 1];
            let pyy = phi[idx + nx] - 2.0 * phi[idx] + phi[idx - nx];
            let pxy = 0.25
                * (phi[idx + nx + 1] - phi[idx + nx - 1] - phi[idx - nx + 1] + phi[idx - nx - 1]);
            let grad2 = px * px + py * py + 1e-6;
            out[idx] =
                ((pxx * py * py - 2.0 * px * py * pxy + pyy * px * px) / grad2).clamp(-2.0, 2.0);
        }
    }
    out
}

pub(super) fn solve_levelset_ilt<F>(
    target: &PreparedTarget<'_>,
    cfg: &SolverConfig,
    metrics_before: &EvaluationSummary,
    on_progress: &mut F,
) -> Result<SolverOutput>
where
    F: FnMut(&IterationRecord, usize) -> bool,
{
    let sim = target.simulator();
    let target_binary = target.binary_mask();
    let GridSpec { nx, ny, .. } = sim.grid;
    let n = nx * ny;
    let eps_h = 0.85; // Smooth Heaviside transition width in pixels
    let theta_z = cfg.resist_steepness.max(5.0);

    let mut phi = compute_initial_sdf(target_binary, nx, ny);
    let mut best_phi = phi.clone();
    let mut best_binary = target_binary.to_vec();
    let mut best_score = metrics_before.l2_error_pixels + 0.35 * metrics_before.pvband_pixels;
    let mut best_iter = 0usize;

    let mut history = Vec::with_capacity(cfg.max_iters + 1);
    let rec0 = IterationRecord::from_metrics(
        metrics_before,
        0,
        best_score,
        0.0,
        true,
        "initial SDF from target",
    );
    let _ = on_progress(&rec0, cfg.max_iters);
    history.push(rec0);

    let has_pw = sim.corners.len() >= 3;
    let mut stop_reason = "reached_max_iters".to_string();

    for iter in 1..=cfg.max_iters {
        let iter_t0 = Instant::now();

        // Smooth Heaviside M = sigmoid(phi / eps_h) and Dirac delta_eps
        let mut mask = vec![0.0f64; n];
        let mut delta = vec![0.0f64; n];
        for i in 0..n {
            let arg = (phi[i] / eps_h).clamp(-30.0, 30.0);
            let s = 1.0 / (1.0 + (-arg).exp());
            mask[i] = s;
            delta[i] = (s * (1.0 - s)) / eps_h;
        }

        // Exact SOCS adjoint for nominal + robust process-window corners (Shen et al., 2011)
        let cache_nom = sim.forward_corner_cached(&mask, 0);
        let (z_nom, dz_nom) = sim
            .params
            .resist
            .apply_sigmoid(&cache_nom.aerial_image, theta_z);
        let mut loss = 0.0;
        let mut g_i_nom = vec![0.0f64; n];
        for i in 0..n {
            let diff = z_nom[i] - target_binary[i];
            loss += 0.5 * diff * diff;
            g_i_nom[i] = diff * dz_nom[i];
        }
        let mut grad_m = sim.adjoint_from_cache(0, &cache_nom, &g_i_nom);

        if has_pw {
            let cache_out = sim.forward_corner_cached(&mask, 1);
            let cache_in = sim.forward_corner_cached(&mask, 2);
            let (z_out, dz_out) = sim
                .params
                .resist
                .apply_sigmoid(&cache_out.aerial_image, theta_z);
            let (z_in, dz_in) = sim
                .params
                .resist
                .apply_sigmoid(&cache_in.aerial_image, theta_z);
            let w_rob = 0.35;
            let mut g_out = vec![0.0f64; n];
            let mut g_in = vec![0.0f64; n];
            for i in 0..n {
                let pvb = z_out[i] - z_in[i];
                loss += 0.5 * w_rob * pvb * pvb;
                g_out[i] = w_rob * pvb * dz_out[i];
                g_in[i] = -w_rob * pvb * dz_in[i];
            }
            let gm_out = sim.adjoint_from_cache(1, &cache_out, &g_out);
            let gm_in = sim.adjoint_from_cache(2, &cache_in, &g_in);
            for i in 0..n {
                grad_m[i] += gm_out[i] + gm_in[i];
            }
        }

        // Curvature regularization + normalized CFL-safe velocity update
        let curv = curvature_flow(&phi, nx, ny);
        let mut vel = vec![0.0f64; n];
        let mut max_v = 1e-8f64;
        for i in 0..n {
            // Allow narrow-band evolution + subtle far-field velocity for SRAF nucleation
            let band = delta[i] + 0.08;
            let v = -band * grad_m[i] + cfg.curvature_weight * curv[i];
            vel[i] = v;
            max_v = max_v.max(v.abs());
        }
        // CFL step: move zero contour by at most ~0.65 pixels per iteration
        let progress = iter as f64 / cfg.max_iters.max(1) as f64;
        let dt = (0.75 * (1.0 - 0.35 * progress)) / max_v;
        for i in 0..n {
            phi[i] = (phi[i] + dt * vel[i]).clamp(-25.0, 25.0);
        }

        if iter % 4 == 0 {
            reinitialize_sdf(&mut phi, nx, ny, 4);
        }

        let cand_bin: Vec<f64> = phi
            .iter()
            .map(|&v| if v >= 0.0 { 1.0 } else { 0.0 })
            .collect();
        let (metrics, _, _) = target.evaluate(&cand_bin, cfg.epe_tolerance_nm);
        let score = metrics.l2_error_pixels + 0.35 * metrics.pvband_pixels;
        let accepted = score < best_score - 1e-4;
        if accepted {
            best_score = score;
            best_iter = iter;
            best_phi = phi.clone();
            best_binary = cand_bin;
        }

        let rec = IterationRecord::from_metrics(
            &metrics,
            iter,
            loss,
            iter_t0.elapsed().as_secs_f64() * 1000.0,
            accepted,
            if iter % 4 == 0 {
                "SDF evolved + reinitialized"
            } else {
                "SDF evolved"
            },
        );
        let keep_going = on_progress(&rec, cfg.max_iters);
        history.push(rec);

        if !keep_going {
            stop_reason = "cancelled".into();
            break;
        }
    }

    // Extract ultra-smooth zero-level-set curvilinear contours directly from SDF!
    let optimized_polygons = extract_contours(&best_phi, &sim.grid, 0.0, cfg.simplify_tol_nm);
    let best_cont: Vec<f64> = best_phi
        .iter()
        .map(|&v| 1.0 / (1.0 + (-(v / eps_h).clamp(-30.0, 30.0)).exp()))
        .collect();

    Ok(SolverOutput {
        optimized_polygons,
        optimized_mask_continuous: best_cont,
        optimized_mask_binary: best_binary,
        final_segment_shifts_nm: None,
        history,
        best_iteration: best_iter,
        stop_reason,
    })
}
