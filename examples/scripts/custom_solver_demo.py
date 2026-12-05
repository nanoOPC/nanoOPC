#!/usr/bin/env python3
"""Example: Write a custom Python ILT solver backed by nanoOPC's Rust SOCS adjoint engine."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import nanoopc as nopc
import numpy as np


@nopc.register_solver("demo_nesterov_ilt")
class NesterovILT(nopc.BaseSolver):
    display_name = "Demo Nesterov-Accelerated Continuous ILT (Python SDK)"
    summary_en = "Teaching example implementing Nesterov accelerated gradient ILT in 25 lines of Python using Rust SOCS FFT adjoints."
    summary_zh = "教学示例：使用 25 行 Python 调用 Rust SOCS 伴随梯度实现 Nesterov 加速反演光刻。"
    formulation = "y_k = p_k + mu*(p_k - p_{k-1}); p_{k+1} = y_k - lr * dL/dP"

    def solve_mask(
        self,
        *,
        target_polygons: list[Any],
        target_binary: np.ndarray,
        segmentation: dict[str, Any],
        model: nopc.OpticalModel,
        config: dict[str, Any],
        progress_cb: Any = None,
    ) -> tuple[np.ndarray, list[Any] | None, list[dict[str, Any]]]:
        th = float(model.params["resist"]["threshold"])
        theta_m, theta_z = 6.0, 35.0
        p = np.where(target_binary >= 0.5, 0.3, -0.3)
        p_prev = p.copy()
        history = []

        for it in range(1, int(config.get("max_iters", 20)) + 1):
            mu = (it - 1) / (it + 2)
            y = p + mu * (p - p_prev)
            m = 1.0 / (1.0 + np.exp(-np.clip(theta_m * y, -30.0, 30.0)))
            dm_dy = theta_m * m * (1.0 - m)

            aerial = model.simulate(m, corner_idx=0)
            z = 1.0 / (1.0 + np.exp(-np.clip(theta_z * (aerial - th), -30.0, 30.0)))
            dz_di = theta_z * z * (1.0 - z)

            grad_m = model.adjoint(m, (z - target_binary) * dz_di, corner_idx=0)
            p_prev = p
            p = np.clip(y - 0.35 * grad_m * dm_dy, -4.0, 4.0)

            m_bin = (p >= 0.0).astype(float)
            l2 = float(np.sum(((model.simulate(m_bin) >= th).astype(float) - target_binary) ** 2))
            history.append({"iteration": it, "l2_error_pixels": l2, "mean_abs_epe_nm": 0.0})

        final_cont = 1.0 / (1.0 + np.exp(-np.clip(theta_m * p, -30.0, 30.0)))
        return final_cont, None, history


def main() -> None:
    layout_path = Path(__file__).resolve().parents[1] / "layouts" / "canonical" / "l_corner.oas"
    clip = nopc.load_layout(layout_path, layer="1/0")
    res = nopc.run_solver(
        clip,
        solver="demo_nesterov_ilt",
        optical="arf_193_immersion",
        solver_config={"pixel_nm": 6.0, "max_iters": 20},
    )
    print(f"Solver: {res.solver_metadata.display_name}")
    print(f"L2:     {res.metrics_before['l2_error_pixels']:.0f} -> {res.metrics_after['l2_error_pixels']:.0f} px")
    print(f"EPE:    {res.metrics_before['mean_abs_epe_nm']:.2f} -> {res.metrics_after['mean_abs_epe_nm']:.2f} nm")
    print(f"Time:   {res.total_runtime_ms:.1f} ms")


if __name__ == "__main__":
    main()
