from __future__ import annotations

import json
from typing import Any

import numpy as np

from nanoopc import _core
from nanoopc.types import FloatArray2D, Polygon

OPTICAL_PRESETS = ("arf_193_immersion", "arf_193_dry", "krf_248", "gaussian")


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
    """Optional PyTorch `nn.Module` bridge wrapping Rust SOCS forward + analytical adjoint."""
    import torch

    class _RustLithoFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, mask_tensor: Any) -> Any:
            mask_np = mask_tensor.detach().cpu().numpy().astype(np.float64, copy=False)
            ctx.mask_np = mask_np
            aerial = model.simulate(mask_np, corner_idx=corner_idx)
            return torch.from_numpy(aerial).to(device=mask_tensor.device, dtype=mask_tensor.dtype)

        @staticmethod
        def backward(ctx: Any, grad_output: Any) -> Any:
            grad_np = grad_output.detach().cpu().numpy().astype(np.float64, copy=False)
            grad_m = model.adjoint(ctx.mask_np, grad_np, corner_idx=corner_idx)
            return torch.from_numpy(grad_m).to(device=grad_output.device, dtype=grad_output.dtype)

    class SOCSLithoLayer(torch.nn.Module):
        def forward(self, mask: Any) -> Any:
            return _RustLithoFn.apply(mask)

    return SOCSLithoLayer()
