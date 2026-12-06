from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from nanoopc import _core
from nanoopc.types import FloatArray2D, Polygon

OPTICAL_PRESETS = ("arf_193_immersion", "arf_193_dry", "krf_248", "gaussian")


@dataclass(frozen=True)
class LithoGradient:
    """Forward fields and exact analytical mask gradient from a multi-corner litho loss."""

    loss: float
    grad_mask: FloatArray2D
    nominal_intensity: FloatArray2D
    nominal_resist: FloatArray2D
    nominal_resist_derivative: FloatArray2D
    outer_resist: FloatArray2D | None = None
    inner_resist: FloatArray2D | None = None


def _bilinear_sample_grid(
    field: FloatArray2D,
    rows: NDArray[np.float64],
    cols: NDArray[np.float64],
) -> NDArray[np.float64]:
    ny, nx = field.shape
    r = np.clip(rows, 0.0, float(ny - 1))
    c = np.clip(cols, 0.0, float(nx - 1))
    r0 = np.floor(r).astype(np.intp)
    c0 = np.floor(c).astype(np.intp)
    r1 = np.minimum(r0 + 1, ny - 1)
    c1 = np.minimum(c0 + 1, nx - 1)
    dr = r - r0
    dc = c - c0
    return (
        (1.0 - dr) * (1.0 - dc) * field[r0, c0]
        + (1.0 - dr) * dc * field[r0, c1]
        + dr * (1.0 - dc) * field[r1, c0]
        + dr * dc * field[r1, c1]
    )


def optical_preset(name: str = "arf_193_immersion") -> dict[str, Any]:
    """Return a clean, validated physical optical model configuration dict."""
    return json.loads(_core.optical_preset_json(name))


class OpticalModel:
    """High-level wrapper over the Rust Hopkins/SOCS, Abbe, and Gaussian simulator.

    Exposes fast multi-threaded forward simulation and exact analytical adjoint (VJP)
    for teaching, research notebooks, custom Python OPC/ILT solvers, and PyTorch autograd.
    """

    def __init__(
        self,
        roi: tuple[float, float, float, float],
        *,
        pixel_nm: float = 6.0,
        halo_nm: float = 140.0,
        params: dict[str, Any] | str | None = None,
    ) -> None:
        if isinstance(params, str):
            self.params = optical_preset(params)
        elif params is None:
            self.params = optical_preset("arf_193_immersion")
        else:
            self.params = dict(params)
        self._sim = _core.OpticalSimulator(roi, float(pixel_nm), float(halo_nm), json.dumps(self.params))
        self.grid: dict[str, Any] = json.loads(self._sim.grid_json())

    @property
    def shape(self) -> tuple[int, int]:
        return (self._sim.ny, self._sim.nx)

    @property
    def pixel_nm(self) -> float:
        return float(self._sim.pixel_nm)

    @property
    def nominal_threshold(self) -> float:
        """Nominal reference threshold for printed contours."""
        return float(self._sim.nominal_threshold)

    @property
    def corners(self) -> tuple[dict[str, Any], ...]:
        """Configured process corners (index 0 is nominal; 1/2 are outer/inner window corners)."""
        raw = self.params.get("process_corners") or [{"name": "nominal", "dose_scale": 1.0, "defocus_nm": 0.0}]
        return tuple(dict(corner) for corner in raw)

    @property
    def num_corners(self) -> int:
        return len(self.corners)

    def simulate_corners(self, mask: ArrayLike) -> list[FloatArray2D]:
        """Simulate aerial intensity across all configured process corners.

        Shares a single mask FFT across corners and reuses identical-defocus corners
        via exact dose scaling.
        """
        arr = np.ascontiguousarray(mask, dtype=np.float64)
        return [np.asarray(a, dtype=np.float64) for a in self._sim.simulate_all_corners(arr)]

    def forward_with_vjp(
        self, mask: ArrayLike, corner_idx: int = 0
    ) -> tuple[FloatArray2D, Callable[[ArrayLike], FloatArray2D]]:
        """Run forward simulation and return ``(aerial_image, vjp_fn)`` reusing cached coherent fields.

        Calling ``vjp_fn(grad_aerial)`` computes the exact SOCS analytical adjoint ``dL/dM``
        without recomputing forward FFTs (~1.7x-2x faster than separate ``simulate`` + ``adjoint``).
        """
        arr = np.ascontiguousarray(mask, dtype=np.float64)
        aerial, cache = self._sim.forward_cached(arr, int(corner_idx))

        def vjp(grad_aerial: ArrayLike) -> FloatArray2D:
            g = np.ascontiguousarray(grad_aerial, dtype=np.float64)
            return np.asarray(self._sim.adjoint_cached(cache, g), dtype=np.float64)

        return np.asarray(aerial, dtype=np.float64), vjp

    def litho_loss_and_grad(
        self,
        mask: ArrayLike,
        target: ArrayLike,
        *,
        resist_steepness: float = 35.0,
        nominal_weight: float = 1.0,
        pvb_weight: float = 0.0,
        corner_weight: float = 0.0,
        power: float = 2.0,
        spatial_weight: ArrayLike | None = None,
    ) -> LithoGradient:
        """Compute multi-corner differentiable lithographic loss and exact SOCS adjoint gradient.

        Minimizes:
        ``nominal_weight / p * sum(W * |Z_nom - T|^p)``
        ``+ 0.5 * pvb_weight * sum(W * (Z_outer - Z_inner)^2)``
        ``+ corner_weight / p * sum(W * (|Z_outer - T|^p + |Z_inner - T|^p))``
        where ``Z_c = sigmoid(resist_steepness * (I_c - th))`` and ``W`` is an
        optional spatial attention map (e.g. A2-ILT). Supports ``power=2.0`` (L2,
        MOSAIC / CurvyILT / DiffOPC / MultiILT) and ``power=4.0`` (L4, Neural-ILT / A2-ILT).
        Reuses cached coherent fields from the forward pass to avoid duplicate FFTs.
        """
        m = np.ascontiguousarray(mask, dtype=np.float64)
        t = np.ascontiguousarray(target, dtype=np.float64)
        if m.shape != self.shape or t.shape != self.shape:
            raise ValueError(f"mask and target must have shape {self.shape}, got {m.shape} and {t.shape}.")
        p = float(power)
        if not np.isfinite(p) or p < 2.0:
            raise ValueError("power must be finite and >= 2.0.")
        w_nom = float(nominal_weight)
        w_pvb = float(pvb_weight)
        w_cor = float(corner_weight)
        if any(not np.isfinite(w) or w < 0.0 for w in (w_nom, w_pvb, w_cor)):
            raise ValueError("loss weights must be finite and nonnegative.")

        sw: FloatArray2D | None
        if spatial_weight is None:
            sw = None
        else:
            sw = np.ascontiguousarray(spatial_weight, dtype=np.float64)
            if sw.shape != self.shape or not np.isfinite(sw).all():
                raise ValueError(f"spatial_weight must be finite with shape {self.shape}.")

        loss, grad_mask, i_nom, z_nom, dz_nom, z_out, z_in = self._sim.litho_loss_and_grad(
            m,
            t,
            float(resist_steepness),
            w_nom,
            w_pvb,
            w_cor,
            p,
            sw,
        )

        return LithoGradient(
            loss=float(loss),
            grad_mask=np.asarray(grad_mask, dtype=np.float64),
            nominal_intensity=np.asarray(i_nom, dtype=np.float64),
            nominal_resist=np.asarray(z_nom, dtype=np.float64),
            nominal_resist_derivative=np.asarray(dz_nom, dtype=np.float64),
            outer_resist=None if z_out is None else np.asarray(z_out, dtype=np.float64),
            inner_resist=None if z_in is None else np.asarray(z_in, dtype=np.float64),
        )

    def grid_to_world(self, rows_cols: ArrayLike) -> NDArray[np.float64]:
        """Convert continuous ``(row, col)`` pixel indices to physical ``(x_nm, y_nm)`` coordinates.

        Exact inverse of :meth:`world_to_grid`.
        """
        rc = np.asarray(rows_cols, dtype=np.float64)
        single = rc.ndim == 1
        if single:
            if rc.shape != (2,):
                raise ValueError(f"rows_cols must have shape (2,) or (N, 2), got {rc.shape}.")
            rc = rc[None, :]
        elif rc.ndim != 2 or rc.shape[1] != 2:
            raise ValueError(f"rows_cols must have shape (2,) or (N, 2), got {rc.shape}.")
        ox = float(self.grid["origin_x_nm"])
        oy = float(self.grid["origin_y_nm"])
        px = float(self.grid["pixel_nm"])
        xs = ox + (rc[:, 1] + 0.5) * px
        ys = oy + (rc[:, 0] + 0.5) * px
        xy = np.stack((xs, ys), axis=-1)
        return xy[0] if single else xy

    def boxes_to_polygons(
        self, boxes_px: list[tuple[int, int, int, int]]
    ) -> list[Polygon]:
        """Convert integer pixel boxes ``(row_start, row_end, col_start, col_end)`` to nm polygons.

        Useful for exporting Manhattan SRAF rectangles directly to OASIS/GDSII or
        running :func:`nanoopc.check_mask_rules`.
        """
        ox = float(self.grid["origin_x_nm"])
        oy = float(self.grid["origin_y_nm"])
        px = float(self.grid["pixel_nm"])
        polys: list[Polygon] = []
        for r0, r1, c0, c1 in boxes_px:
            if r1 <= r0 or c1 <= c0:
                continue
            x0 = ox + float(c0) * px
            x1 = ox + float(c1) * px
            y0 = oy + float(r0) * px
            y1 = oy + float(r1) * px
            polys.append([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
        return polys

    def world_to_grid(self, points_nm: ArrayLike) -> NDArray[np.float64]:
        """Convert physical ``(x_nm, y_nm)`` coordinates to continuous ``(row, col)`` indices.

        Matches Rust ``GridSpec::nm_to_pixel_f`` pixel-center convention exactly.
        """
        pts = np.asarray(points_nm, dtype=np.float64)
        single = pts.ndim == 1
        if single:
            if pts.shape != (2,):
                raise ValueError(f"points_nm must have shape (2,) or (N, 2), got {pts.shape}.")
            pts = pts[None, :]
        elif pts.ndim != 2 or pts.shape[1] != 2:
            raise ValueError(f"points_nm must have shape (2,) or (N, 2), got {pts.shape}.")
        ox = float(self.grid["origin_x_nm"])
        oy = float(self.grid["origin_y_nm"])
        px = float(self.grid["pixel_nm"])
        cols = (pts[:, 0] - ox) / px - 0.5
        rows = (pts[:, 1] - oy) / px - 0.5
        rc = np.stack((rows, cols), axis=-1)
        return rc[0] if single else rc

    def sample_field(self, field: ArrayLike, points_nm: ArrayLike) -> Any:
        """Bilinearly sample a 2D grid field at physical ``(x_nm, y_nm)`` coordinates.

        Accepts ``(N, 2)`` points (returning a 1D float64 array of length ``N``) or
        a single ``(2,)`` point (returning a Python ``float``).
        """
        arr = np.asarray(field, dtype=np.float64)
        if arr.shape != self.shape:
            raise ValueError(f"field must have shape {self.shape}, got {arr.shape}.")
        pts = np.asarray(points_nm, dtype=np.float64)
        single = pts.ndim == 1
        rc = self.world_to_grid(pts)
        if single:
            val = _bilinear_sample_grid(arr, np.array([rc[0]]), np.array([rc[1]]))
            return float(val[0])
        return _bilinear_sample_grid(arr, rc[:, 0], rc[:, 1])

    def resample_field(
        self,
        field: ArrayLike,
        source_grid: OpticalModel | dict[str, Any],
        *,
        clip_range: tuple[float, float] | None = None,
    ) -> FloatArray2D:
        """Resample a field from another ``OpticalModel`` or grid onto ``self`` in physical nm.

        Aligns pixel centers in nanometers even when coarse and fine FFT grids have
        different dimensions or origins, enabling Multi-Level ILT warm-starts
        ([sun2023multilevel], [zheng2023openilt]).
        """
        src_grid = source_grid.grid if isinstance(source_grid, OpticalModel) else source_grid
        src_arr = np.asarray(field, dtype=np.float64)
        expected = (int(src_grid["ny"]), int(src_grid["nx"]))
        if src_arr.shape != expected:
            raise ValueError(f"field shape {src_arr.shape} does not match source_grid {expected}.")
        dst_ny, dst_nx = self.shape
        dst_ox = float(self.grid["origin_x_nm"])
        dst_oy = float(self.grid["origin_y_nm"])
        dst_px = float(self.grid["pixel_nm"])
        src_ox = float(src_grid["origin_x_nm"])
        src_oy = float(src_grid["origin_y_nm"])
        src_px = float(src_grid["pixel_nm"])

        xs_nm = dst_ox + (np.arange(dst_nx, dtype=np.float64) + 0.5) * dst_px
        ys_nm = dst_oy + (np.arange(dst_ny, dtype=np.float64) + 0.5) * dst_px
        src_cols = (xs_nm - src_ox) / src_px - 0.5
        src_rows = (ys_nm - src_oy) / src_px - 0.5
        rr, cc = np.meshgrid(src_rows, src_cols, indexing="ij")
        out = _bilinear_sample_grid(src_arr, rr, cc)
        if clip_range is not None:
            out = np.clip(out, float(clip_range[0]), float(clip_range[1]))
        return out

    def resist_response(
        self, intensity: FloatArray2D, *, steepness: float = 35.0
    ) -> tuple[FloatArray2D, FloatArray2D]:
        """Return the differentiable print and its derivative with respect to intensity."""
        image = np.ascontiguousarray(intensity, dtype=np.float64)
        return self._sim.resist_response(image, steepness)

    def mask_polygons(self, mask: FloatArray2D, *, dbu_nm: float = 1.0) -> list[Polygon]:
        """Vectorize mask values at 0.5, preserving holes on the output layout grid."""
        return self._sim.mask_polygons(np.ascontiguousarray(mask, dtype=np.float64), dbu_nm)

    def socs_summary(self, corner_idx: int = 0) -> dict[str, Any]:
        return json.loads(self._sim.socs_summary_json(corner_idx))

    def rasterize(self, polygons: list[Polygon], supersample: int = 2) -> FloatArray2D:
        return np.asarray(self._sim.rasterize(polygons, int(supersample)), dtype=np.float64)

    def simulate(self, mask: FloatArray2D, corner_idx: int = 0) -> FloatArray2D:
        arr = np.ascontiguousarray(mask, dtype=np.float64)
        return np.asarray(self._sim.simulate(arr, int(corner_idx)), dtype=np.float64)

    def adjoint(
        self, mask: FloatArray2D, grad_aerial: FloatArray2D, corner_idx: int = 0
    ) -> FloatArray2D:
        """Exact analytical Vector-Jacobian Product: dL/dM given dL/dI."""
        m = np.ascontiguousarray(mask, dtype=np.float64)
        g = np.ascontiguousarray(grad_aerial, dtype=np.float64)
        return np.asarray(self._sim.adjoint(m, g, int(corner_idx)), dtype=np.float64)

    def extract_contours(
        self, field: FloatArray2D, threshold: float, simplify_tol_nm: float = 1.5
    ) -> list[Polygon]:
        arr = np.ascontiguousarray(field, dtype=np.float64)
        return list(self._sim.extract_contours(arr, float(threshold), float(simplify_tol_nm)))

    def prepare_target(
        self,
        polygons: list[Polygon],
        config: dict[str, Any] | None = None,
        *,
        epe_tolerance_nm: float = 4.0,
        reference_cd_nm: float = 90.0,
    ) -> tuple[dict[str, Any], FloatArray2D]:
        """Prepare fixed MEPs and a binary target for reuse across mask evaluations.

        Placement is independent of the solver and the EPE tolerance. The
        tolerance keyword is retained for compatibility. Set it in evaluate_mask
        to control which measurements are counted as violations.
        """
        config_json = json.dumps(config) if config is not None else None
        segmentation, target = self._sim.prepare_target(
            polygons, config_json, epe_tolerance_nm, reference_cd_nm
        )
        return json.loads(segmentation), np.asarray(target, dtype=np.float64)

    def evaluate_mask(
        self,
        mask: FloatArray2D,
        target_binary: FloatArray2D,
        segmentation: dict[str, Any],
        *,
        epe_tolerance_nm: float = 4.0,
        reference_cd_nm: float = 90.0,
    ) -> tuple[dict[str, Any], list[dict[str, Any]], FloatArray2D]:
        m = np.ascontiguousarray(mask, dtype=np.float64)
        t = np.ascontiguousarray(target_binary, dtype=np.float64)
        summary_s, meps_s, nom = self._sim.evaluate_mask(
            m, t, json.dumps(segmentation), float(epe_tolerance_nm), float(reference_cd_nm)
        )
        return json.loads(summary_s), json.loads(meps_s), np.asarray(nom, dtype=np.float64)


def make_torch_litho_layer(model: OpticalModel, corner_idx: int = 0) -> Any:
    """Optional PyTorch ``nn.Module`` bridge wrapping Rust SOCS forward + cached analytical adjoint.

    Accepts unbatched ``(ny, nx)`` or batched ``(..., ny, nx)`` tensors (e.g., ``(B, 1, H, W)``
    from U-Net/GAN architectures in GAN-OPC, Neural-ILT, and DevelSet) and reuses cached
    Rust coherent fields during ``backward()``.
    """
    import torch

    class _RustLithoFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, mask_tensor: Any) -> Any:
            mask_np = mask_tensor.detach().cpu().numpy().astype(np.float64, copy=False)
            lead_shape = mask_np.shape[:-2]
            flat = mask_np.reshape(-1, *model.shape)
            aerials = []
            vjps = []
            for item in flat:
                aerial, vjp = model.forward_with_vjp(item, corner_idx=corner_idx)
                aerials.append(aerial)
                vjps.append(vjp)
            ctx.vjps = vjps
            ctx.lead_shape = lead_shape
            out = np.stack(aerials, axis=0).reshape(*lead_shape, *model.shape)
            return torch.from_numpy(out).to(device=mask_tensor.device, dtype=mask_tensor.dtype)

        @staticmethod
        def backward(ctx: Any, grad_output: Any) -> Any:
            grad_np = grad_output.detach().cpu().numpy().astype(np.float64, copy=False)
            flat_g = grad_np.reshape(-1, *model.shape)
            grads = [vjp(g) for vjp, g in zip(ctx.vjps, flat_g, strict=True)]
            out = np.stack(grads, axis=0).reshape(*ctx.lead_shape, *model.shape)
            return torch.from_numpy(out).to(device=grad_output.device, dtype=grad_output.dtype)

    class SOCSLithoLayer(torch.nn.Module):
        def forward(self, mask: Any) -> Any:
            return _RustLithoFn.apply(mask)

    return SOCSLithoLayer()
