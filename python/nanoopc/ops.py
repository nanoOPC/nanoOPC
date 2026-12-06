"""Differentiable mask operators, regularizers, optimizers, and complexity metrics.

Pure-NumPy building blocks designed so OPC/ILT academic papers (DiffOPC, CurvyILT,
A2-ILT, Multi-Level ILT, Level-Set ILT) can be reproduced concisely without
re-implementing adjoints, morphological filters, or manufacturability metrics.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, overload

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import ArrayLike, NDArray

from nanoopc import _core
from nanoopc.types import FloatArray2D

if TYPE_CHECKING:
    from nanoopc.models import OpticalModel

VjpFn = Callable[[FloatArray2D], FloatArray2D]


def _as_float2d(array: ArrayLike, name: str = "field") -> FloatArray2D:
    arr = np.ascontiguousarray(array, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be a 2D array, got shape {arr.shape}.")
    return arr


# ---------------------------------------------------------------------------
# Mask parameterizations & differentiable spatial filters
# ---------------------------------------------------------------------------


def sigmoid_mask(
    latent: ArrayLike,
    *,
    steepness: float = 6.0,
    offset: float = 0.0,
) -> tuple[FloatArray2D, FloatArray2D]:
    """Map an unconstrained latent field to a continuous mask in (0, 1).

    Computes ``M = sigmoid(steepness * (latent - offset))`` and its elementwise
    derivative ``dM/d(latent)``. Setting ``offset = 0.5`` reproduces the shifted
    sigmoid parameterization used in MultiILT and CurvyILT to encourage SRAF
    nucleation ([yang2025curvyilt], [zheng2023openilt]).
    """
    if not np.isfinite(steepness) or steepness <= 0.0:
        raise ValueError("steepness must be positive and finite.")
    p = _as_float2d(latent, "latent")
    arg = np.clip(steepness * (p - float(offset)), -40.0, 40.0)
    mask = 1.0 / (1.0 + np.exp(-arg))
    deriv = steepness * mask * (1.0 - mask)
    return mask, deriv


def inverse_sigmoid_mask(
    mask: ArrayLike,
    *,
    steepness: float = 6.0,
    offset: float = 0.0,
    eps: float = 0.05,
) -> FloatArray2D:
    """Invert :func:`sigmoid_mask` cleanly to initialize a latent field from a mask."""
    if not np.isfinite(steepness) or steepness <= 0.0:
        raise ValueError("steepness must be positive and finite.")
    if not (0.0 < eps < 0.5):
        raise ValueError("eps must lie strictly in (0, 0.5).")
    m = np.clip(_as_float2d(mask, "mask"), eps, 1.0 - eps)
    return float(offset) + np.log(m / (1.0 - m)) / float(steepness)


def box_filter(
    field: ArrayLike,
    kernel_size: int = 3,
    *,
    pad_mode: Literal["zero", "edge"] = "zero",
) -> FloatArray2D:
    """Apply an odd-sized 2D uniform mean filter (stride 1, same output shape).

    Matches ``avg_pool2d(x, k, stride=1, padding=k//2)`` used for smooth mask
    filtering in Multi-Level ILT ([zheng2023openilt], [sun2023multilevel]).
    """
    arr = _as_float2d(field)
    k = int(kernel_size)
    if k < 1 or k % 2 == 0:
        raise ValueError("kernel_size must be a positive odd integer.")
    if pad_mode not in ("zero", "edge"):
        raise ValueError("pad_mode must be 'zero' or 'edge'.")
    if k == 1:
        return arr.copy()
    return np.asarray(_core.ops_box_filter(arr, k, pad_mode == "edge"), dtype=np.float64)


def box_filter_vjp(
    grad_out: ArrayLike,
    kernel_size: int = 3,
    *,
    pad_mode: Literal["zero", "edge"] = "zero",
) -> FloatArray2D:
    """Exact vector-Jacobian product (transpose) of :func:`box_filter`."""
    g = _as_float2d(grad_out, "grad_out")
    k = int(kernel_size)
    if k < 1 or k % 2 == 0:
        raise ValueError("kernel_size must be a positive odd integer.")
    if pad_mode not in ("zero", "edge"):
        raise ValueError("pad_mode must be 'zero' or 'edge'.")
    if k == 1:
        return g.copy()
    return np.asarray(_core.ops_box_filter_vjp(g, k, pad_mode == "edge"), dtype=np.float64)


# ---------------------------------------------------------------------------
# Differentiable morphological operators (CurvyILT & A2-ILT)
# ---------------------------------------------------------------------------


def disc_kernel(radius_px: int) -> NDArray[np.bool_]:
    """Return a binary disc structuring element of shape ``(2r + 1, 2r + 1)``."""
    r = int(radius_px)
    if r < 0:
        raise ValueError("radius_px must be nonnegative.")
    coords = np.arange(-r, r + 1, dtype=np.float64)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    return (xx * xx + yy * yy) <= (r * r + 1e-12)


def _normalize_kernel(kernel: int | ArrayLike) -> NDArray[np.bool_]:
    if isinstance(kernel, (int, np.integer)):
        return disc_kernel(int(kernel))
    k = np.asarray(kernel, dtype=np.bool_)
    if k.ndim != 2 or k.shape[0] % 2 == 0 or k.shape[1] % 2 == 0:
        raise ValueError("structuring element must be a 2D array with odd dimensions.")
    if not k.any():
        raise ValueError("structuring element must contain at least one True entry.")
    return k


def _morph_extremum(
    field: FloatArray2D,
    kernel: NDArray[np.bool_],
    *,
    is_max: bool,
    return_vjp: bool,
) -> FloatArray2D | tuple[FloatArray2D, VjpFn]:
    ny, nx = field.shape
    kh, kw = kernel.shape
    rh, rw = kh // 2, kw // 2
    ky, kx = np.nonzero(kernel)
    offsets = [(int(y - rh), int(x - rw)) for y, x in zip(ky.tolist(), kx.tolist(), strict=True)]
    out_raw, arg_idx = _core.ops_morph_extremum(field, offsets, bool(is_max))
    out = np.asarray(out_raw, dtype=np.float64)
    if not return_vjp:
        return out

    def vjp(grad_out: FloatArray2D) -> FloatArray2D:
        g = _as_float2d(grad_out, "grad_out")
        if g.shape != (ny, nx):
            raise ValueError(f"grad_out must have shape {(ny, nx)}, got {g.shape}.")
        return np.asarray(_core.ops_morph_extremum_vjp(g, arg_idx), dtype=np.float64)

    return out, vjp


@overload
def dilate(
    field: ArrayLike, kernel: int | ArrayLike, *, return_vjp: Literal[False] = False
) -> FloatArray2D: ...


@overload
def dilate(
    field: ArrayLike, kernel: int | ArrayLike, *, return_vjp: Literal[True]
) -> tuple[FloatArray2D, VjpFn]: ...


def dilate(
    field: ArrayLike,
    kernel: int | ArrayLike,
    *,
    return_vjp: bool = False,
) -> FloatArray2D | tuple[FloatArray2D, VjpFn]:
    """Differentiable grayscale morphological dilation with a disc or custom kernel.

    Pass an integer ``radius_px`` or a boolean 2D structuring element. When
    ``return_vjp=True``, returns ``(output, vjp_fn)`` with exact max-pooling
    subgradients ([yang2025curvyilt], Algorithm 2).
    """
    return _morph_extremum(_as_float2d(field), _normalize_kernel(kernel), is_max=True, return_vjp=return_vjp)


@overload
def erode(
    field: ArrayLike, kernel: int | ArrayLike, *, return_vjp: Literal[False] = False
) -> FloatArray2D: ...


@overload
def erode(
    field: ArrayLike, kernel: int | ArrayLike, *, return_vjp: Literal[True]
) -> tuple[FloatArray2D, VjpFn]: ...


def erode(
    field: ArrayLike,
    kernel: int | ArrayLike,
    *,
    return_vjp: bool = False,
) -> FloatArray2D | tuple[FloatArray2D, VjpFn]:
    """Differentiable grayscale morphological erosion with a disc or custom kernel.

    Satisfies exact duality ``erode(A, B) == -dilate(-A, B)`` ([yang2025curvyilt]).
    """
    return _morph_extremum(_as_float2d(field), _normalize_kernel(kernel), is_max=False, return_vjp=return_vjp)


@overload
def opening(
    field: ArrayLike, kernel: int | ArrayLike, *, return_vjp: Literal[False] = False
) -> FloatArray2D: ...


@overload
def opening(
    field: ArrayLike, kernel: int | ArrayLike, *, return_vjp: Literal[True]
) -> tuple[FloatArray2D, VjpFn]: ...


def opening(
    field: ArrayLike,
    kernel: int | ArrayLike,
    *,
    return_vjp: bool = False,
) -> FloatArray2D | tuple[FloatArray2D, VjpFn]:
    """Differentiable morphological opening: ``dilate(erode(field, kernel), kernel)``."""
    k = _normalize_kernel(kernel)
    if not return_vjp:
        return dilate(erode(field, k), k)
    eroded, vjp_e = erode(field, k, return_vjp=True)
    opened, vjp_d = dilate(eroded, k, return_vjp=True)
    return opened, lambda g: vjp_e(vjp_d(g))


@overload
def closing(
    field: ArrayLike, kernel: int | ArrayLike, *, return_vjp: Literal[False] = False
) -> FloatArray2D: ...


@overload
def closing(
    field: ArrayLike, kernel: int | ArrayLike, *, return_vjp: Literal[True]
) -> tuple[FloatArray2D, VjpFn]: ...


def closing(
    field: ArrayLike,
    kernel: int | ArrayLike,
    *,
    return_vjp: bool = False,
) -> FloatArray2D | tuple[FloatArray2D, VjpFn]:
    """Differentiable morphological closing: ``erode(dilate(field, kernel), kernel)``."""
    k = _normalize_kernel(kernel)
    if not return_vjp:
        return erode(dilate(field, k), k)
    dilated, vjp_d = dilate(field, k, return_vjp=True)
    closed, vjp_e = erode(dilated, k, return_vjp=True)
    return closed, lambda g: vjp_d(vjp_e(g))


def curvilinear_retarget(
    target: ArrayLike,
    radius_px: int = 2,
    *,
    concave_radius_px: int | None = None,
) -> FloatArray2D:
    """Curvilinear Design Retargeting (CDR) from CurvyILT Algorithm 1 ([yang2025curvyilt]).

    Rounds both convex corners (via opening) and concave corners (via closing) of a
    Manhattan target without altering critical dimensions:
    ``Z*_r = opening(Z*, B_cvx) + closing(Z*, B_ccv) - Z*``.
    """
    z = _as_float2d(target, "target")
    k_cvx = disc_kernel(radius_px)
    k_ccv = disc_kernel(radius_px if concave_radius_px is None else concave_radius_px)
    z_open = opening(z, k_cvx)
    z_close = closing(z, k_ccv)
    return np.clip(z_open + z_close - z, 0.0, 1.0)


def curvilinear_morph_filter(
    mask: ArrayLike,
    radius_px: int = 2,
) -> tuple[FloatArray2D, VjpFn]:
    """Differentiable curvilinear mask cleaner from CurvyILT Algorithm 3 ([yang2025curvyilt]).

    Computes ``M_eff = opening(M, B) + closing(M, B) - M`` and returns
    ``(M_eff, vjp_fn)``. Because ``opening(M) <= M <= closing(M)``, ``M_eff`` stays
    within ``[min(M), max(M)]`` without clipping distortion.
    """
    m = _as_float2d(mask, "mask")
    k = disc_kernel(radius_px)
    m_open, vjp_open = opening(m, k, return_vjp=True)
    m_close, vjp_close = closing(m, k, return_vjp=True)
    out = m_open + m_close - m
    return out, lambda g: vjp_open(g) + vjp_close(g) - _as_float2d(g, "grad_out")


def spatial_attention_map(
    target: ArrayLike,
    *,
    erode_radius_px: int = 1,
    dilate_radii_px: tuple[int, ...] = (2, 4, 6),
    base_weight: float = 0.2,
    normalize: bool = True,
) -> FloatArray2D:
    """Multi-band morphological spatial attention map from A2-ILT ([wang2022a2ilt]).

    Emphasizes target boundaries, corners, line-ends, and near-edge SRAF bands while
    de-emphasizing deep interior and far-field pixels:
    ``W = base_weight + sum_r dilate(T, B_r) - erode(T, B_0)``.
    """
    if not dilate_radii_px:
        raise ValueError("dilate_radii_px must contain at least one radius.")
    binary = (_as_float2d(target, "target") >= 0.5).astype(np.float64)
    eroded = erode(binary, disc_kernel(erode_radius_px)) if erode_radius_px > 0 else binary
    attn = np.full_like(binary, float(base_weight))
    for r in dilate_radii_px:
        attn += dilate(binary, disc_kernel(int(r)))
    attn = np.maximum(attn - eroded, float(base_weight))
    if normalize:
        peak = float(np.max(attn))
        if peak > 0.0:
            attn = attn / peak
    return attn


# ---------------------------------------------------------------------------
# Mask regularizers: each returns (loss_value, grad_wrt_field)
# ---------------------------------------------------------------------------


def tv_loss_and_grad(mask: ArrayLike, *, eps: float = 1e-4) -> tuple[float, FloatArray2D]:
    """Isotropic smoothed Total Variation ``sum sqrt(dx^2 + dy^2 + eps)`` and exact gradient."""
    m = _as_float2d(mask, "mask")
    val, grad = _core.ops_tv_loss_and_grad(m, float(eps))
    return float(val), np.asarray(grad, dtype=np.float64)


def binarization_loss_and_grad(mask: ArrayLike) -> tuple[float, FloatArray2D]:
    """Quadratic binarization penalty ``sum M * (1 - M)`` and exact gradient ``1 - 2M``."""
    m = _as_float2d(mask, "mask")
    loss = float(np.sum(m * (1.0 - m)))
    grad = 1.0 - 2.0 * m
    return loss, grad


def high_freq_loss_and_grad(
    mask: ArrayLike,
    *,
    cutoff_ratio: float = 0.35,
) -> tuple[float, FloatArray2D]:
    """Fourier high-frequency smoothness penalty from CurvyILT Eq. 14 ([yang2025curvyilt]).

    Penalizes spatial frequency components above ``cutoff_ratio`` of the Nyquist
    radius: ``L = 0.5 / N * sum_{f > f_c} |FFT2(M)|^2``, with exact inverse-FFT
    gradient ``Re(IFFT2(W_hf * FFT2(M)))``.
    """
    if not (0.0 <= cutoff_ratio <= 1.0):
        raise ValueError("cutoff_ratio must lie in [0, 1].")
    m = _as_float2d(mask, "mask")
    ny, nx = m.shape
    fy = np.fft.fftfreq(ny)[:, None] * 2.0  # normalized to [-1, 1] at Nyquist
    fx = np.fft.fftfreq(nx)[None, :] * 2.0
    hf_mask = (fx * fx + fy * fy) > (float(cutoff_ratio) ** 2)
    spec = np.fft.fft2(m)
    filtered = np.where(hf_mask, spec, 0.0)
    loss = float(0.5 * np.sum(np.abs(filtered) ** 2) / (ny * nx))
    grad = np.real(np.fft.ifft2(filtered))
    return loss, grad


_CURVATURE_KERNEL = np.array(
    [
        [-1.0 / 16.0, 5.0 / 16.0, -1.0 / 16.0],
        [5.0 / 16.0, -1.0, 5.0 / 16.0],
        [-1.0 / 16.0, 5.0 / 16.0, -1.0 / 16.0],
    ],
    dtype=np.float64,
)


def curvature_loss_and_grad(field: ArrayLike) -> tuple[float, FloatArray2D]:
    """Discrete 3x3 curvature energy ``0.5 * ||K * field||_2^2`` from OpenILT ([zheng2023openilt])."""
    arr = _as_float2d(field)
    ny, nx = arr.shape
    if ny < 3 or nx < 3:
        return 0.0, np.zeros_like(arr)
    curv = np.einsum("ijab,ab->ij", sliding_window_view(arr, (3, 3)), _CURVATURE_KERNEL)
    loss = float(0.5 * np.sum(curv * curv))
    # Exact adjoint of valid 3x3 correlation with symmetric kernel K is full convolution with K.
    padded = np.pad(curv, ((2, 2), (2, 2)), mode="constant", constant_values=0.0)
    grad = np.einsum("ijab,ab->ij", sliding_window_view(padded, (3, 3)), _CURVATURE_KERNEL)
    return loss, grad


# ---------------------------------------------------------------------------
# Level-set primitives (exact 2D EDT, Godunov reinitialization, mean curvature)
# ---------------------------------------------------------------------------


def signed_distance_field(binary_mask: ArrayLike) -> FloatArray2D:
    """Exact 2D Euclidean Signed Distance Function in pixels (positive inside, negative outside).

    Computed in Rust via linear-time Felzenszwalb-Huttenlocher 2D EDT using the same
    sign and half-pixel boundary convention as nanoOPC's level-set solver ([shen2009levelset]).
    """
    m = _as_float2d(binary_mask, "binary_mask")
    return np.asarray(_core.ops_signed_distance_field(m), dtype=np.float64)


def reinitialize_sdf(
    phi: ArrayLike,
    *,
    steps: int = 4,
    dt: float = 0.35,
    clamp_px: float = 25.0,
) -> FloatArray2D:
    """Godunov upwind PDE reinitialization restoring ``|grad(phi)| = 1`` ([shen2009levelset])."""
    p = _as_float2d(phi, "phi")
    return np.asarray(
        _core.ops_reinitialize_sdf(p, int(steps), float(dt), float(clamp_px)),
        dtype=np.float64,
    )


def mean_curvature_flow(phi: ArrayLike, *, clamp: float = 2.0) -> FloatArray2D:
    """Compute level-set mean curvature term ``kappa * |grad(phi)|`` ([shen2009levelset])."""
    p = _as_float2d(phi, "phi")
    return np.asarray(_core.ops_mean_curvature_flow(p, float(clamp)), dtype=np.float64)


def gradient_magnitude(field: ArrayLike) -> FloatArray2D:
    """Central-difference gradient magnitude ``|grad(field)|`` with replicate boundary padding.

    Used to map mask gradients to level-set velocities ``v = -G(M) * |grad(phi)|``
    ([yu2023gpulevelset] Eq. 10, [zheng2023openilt]).
    """
    arr = _as_float2d(field)
    pad = np.pad(arr, ((1, 1), (1, 1)), mode="edge")
    gx = 0.5 * (pad[1:-1, 2:] - pad[1:-1, :-2])
    gy = 0.5 * (pad[2:, 1:-1] - pad[:-2, 1:-1])
    return np.hypot(gx, gy)


def block_max_filter(mask: ArrayLike, factor: int = 2) -> FloatArray2D:
    """Non-overlapping ``factor x factor`` block max filter for irregular initial masks.

    Reproduces the irregular-mask cleanup filter from [yu2023gpulevelset] Section III-E:
    if any pixel in an ``f x f`` block is transmitted (``>= 0.5``), the entire block is set to 1.
    """
    f = int(factor)
    if f < 1:
        raise ValueError("factor must be >= 1.")
    binary = (_as_float2d(mask, "mask") >= 0.5).astype(np.float64)
    if f == 1:
        return binary
    ny, nx = binary.shape
    out = np.zeros_like(binary)
    for r0 in range(0, ny, f):
        r1 = min(r0 + f, ny)
        for c0 in range(0, nx, f):
            c1 = min(c0 + f, nx)
            if binary[r0:r1, c0:c1].any():
                out[r0:r1, c0:c1] = 1.0
    return out


# ---------------------------------------------------------------------------
# Optimizers: Adam, Self-Adaptive Conjugate Gradient (SACG), and 2nd-Order Hutchinson
# All share the same contract: `param = param - opt.step(grad, ...)`
# ---------------------------------------------------------------------------


@dataclass
class AdamOptimizer:
    """Bias-corrected Adam optimizer ([kingma2014adam]) for NumPy parameter arrays.

    Call ``delta = opt.step(grad)`` and apply ``param = param - delta``.
    Works identically on 1D segment bias vectors (DiffOPC) and 2D latent masks
    (CurvyILT, Multi-Level ILT, MOSAIC).
    """

    lr: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8
    _t: int = 0
    _m: NDArray[np.float64] | None = None
    _v: NDArray[np.float64] | None = None

    def reset(self) -> None:
        self._t = 0
        self._m = None
        self._v = None

    def step(self, grad: ArrayLike, *, lr: float | None = None) -> NDArray[np.float64]:
        """Compute the bias-corrected Adam descent step ``delta`` for ``grad``."""
        g = np.asarray(grad, dtype=np.float64)
        if self._m is None or self._v is None or self._m.shape != g.shape:
            self._m = np.zeros_like(g)
            self._v = np.zeros_like(g)
            self._t = 0
        self._t += 1
        self._m = self.beta1 * self._m + (1.0 - self.beta1) * g
        self._v = self.beta2 * self._v + (1.0 - self.beta2) * (g * g)
        m_hat = self._m / (1.0 - self.beta1 ** self._t)
        v_hat = self._v / (1.0 - self.beta2 ** self._t)
        step_lr = self.lr if lr is None else float(lr)
        return step_lr * m_hat / (np.sqrt(v_hat) + self.eps)


@dataclass
class SACGOptimizer:
    """Self-Adaptive Conjugate Gradient (PRP-FR hybrid) + momentum optimizer ([yu2023gpulevelset]).

    Implements Eqs. 15-20 of Yu et al., IEEE TCAD 2023:
    ``lambda_i = clip(lambda_PRP, -lambda_FR, lambda_FR)`` and momentum blend
    ``d_i = v_i + momentum * v_{i-1}``. Call ``param = param - opt.step(grad)``.
    Set ``cfl_step`` to normalize the maximum step magnitude per iteration (Eq. 20).
    """

    lr: float = 1.0
    momentum: float = 0.25
    cfl_step: float | None = None
    eps: float = 1e-12
    _prev_g: NDArray[np.float64] | None = None
    _prev_d: NDArray[np.float64] | None = None

    def reset(self) -> None:
        self._prev_g = None
        self._prev_d = None

    def step(
        self, grad: ArrayLike, *, lr: float | None = None, cfl_step: float | None = None
    ) -> NDArray[np.float64]:
        """Return descent step ``delta`` such that ``param = param - delta``."""
        g = np.asarray(grad, dtype=np.float64)
        if self._prev_g is None or self._prev_d is None or self._prev_g.shape != g.shape:
            d = g.copy()
            combined = d
        else:
            prev_norm2 = float(np.sum(self._prev_g * self._prev_g))
            curr_norm2 = float(np.sum(g * g))
            if prev_norm2 <= self.eps:
                lam = 0.0
            else:
                lam_fr = curr_norm2 / prev_norm2
                lam_prp = (curr_norm2 - float(np.sum(g * self._prev_g))) / prev_norm2
                lam = float(np.clip(lam_prp, -lam_fr, lam_fr))
            d = g + lam * self._prev_d
            combined = d + float(self.momentum) * self._prev_d
        self._prev_g = g.copy()
        self._prev_d = d.copy()

        cfl = self.cfl_step if cfl_step is None else cfl_step
        if cfl is not None:
            peak = float(np.max(np.abs(combined)))
            scale = (float(cfl) / peak) if peak > self.eps else 0.0
            return scale * combined
        step_lr = self.lr if lr is None else float(lr)
        return step_lr * combined


@dataclass
class HutchinsonSecondOrderOptimizer:
    """Scalable diagonal-Hessian second-order ILT optimizer ([zheng2026ilt2ndopt]).

    Implements Eqs. 10-16 of Zheng et al., DATE 2026:
    1. Estimates ``diag(H) = E[z * (H z)]`` via Rademacher Hutchinson directional HVP
       every ``hessian_interval`` steps.
    2. Maintains bias-corrected EMAs of gradient (``beta1``) and diagonal Hessian (``beta2``).
    3. Applies SRAF-balancing gradient modulation: ``modulation='sign'`` reproduces
       Eq. 16 ``gamma * sign(H_hat^{-1} m_hat)``; ``modulation='clip'`` uses a smooth
       clipped curvature-preconditioned step.
    """

    lr: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.99
    hessian_interval: int = 8
    num_probes: int = 1
    fd_eps: float = 1e-3
    damping: float = 1e-3
    modulation: Literal["sign", "clip"] = "sign"
    clip_value: float = 1.0
    seed: int = 0
    _t: int = 0
    _ht: int = 0
    _m: NDArray[np.float64] | None = None
    _h: NDArray[np.float64] | None = None
    _rng: np.random.Generator = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._rng = np.random.default_rng(self.seed)

    def reset(self) -> None:
        self._t = 0
        self._ht = 0
        self._m = None
        self._h = None
        self._rng = np.random.default_rng(self.seed)

    @property
    def hessian_diag(self) -> NDArray[np.float64] | None:
        """Current bias-corrected diagonal Hessian EMA (``None`` before first estimate)."""
        if self._h is None or self._ht == 0:
            return None
        return self._h / (1.0 - self.beta2 ** self._ht)

    def _estimate_diag_hessian(
        self,
        shape: tuple[int, ...],
        *,
        params: NDArray[np.float64] | None,
        grad_fn: Callable[[NDArray[np.float64]], NDArray[np.float64]] | None,
        hvp_fn: Callable[[NDArray[np.float64]], NDArray[np.float64]] | None,
    ) -> NDArray[np.float64]:
        acc = np.zeros(shape, dtype=np.float64)
        probes = max(1, int(self.num_probes))
        eps = float(self.fd_eps)
        for _ in range(probes):
            z = self._rng.choice((-1.0, 1.0), size=shape).astype(np.float64)
            if hvp_fn is not None:
                hz = np.asarray(hvp_fn(z), dtype=np.float64)
            elif params is not None and grad_fn is not None:
                gp = np.asarray(grad_fn(params + eps * z), dtype=np.float64)
                gm = np.asarray(grad_fn(params - eps * z), dtype=np.float64)
                hz = (gp - gm) / (2.0 * eps)
            else:
                raise ValueError("Provide either hvp_fn or both params and grad_fn for Hessian estimation.")
            acc += z * hz
        return acc / probes

    def step(
        self,
        grad: ArrayLike,
        *,
        params: ArrayLike | None = None,
        grad_fn: Callable[[NDArray[np.float64]], NDArray[np.float64]] | None = None,
        hvp_fn: Callable[[NDArray[np.float64]], NDArray[np.float64]] | None = None,
        lr: float | None = None,
    ) -> NDArray[np.float64]:
        """Compute the second-order descent step ``delta`` such that ``params = params - delta``."""
        g = np.asarray(grad, dtype=np.float64)
        if self._m is None or self._h is None or self._m.shape != g.shape:
            self._m = np.zeros_like(g)
            self._h = np.zeros_like(g)
            self._t = 0
            self._ht = 0
        self._t += 1
        self._m = self.beta1 * self._m + (1.0 - self.beta1) * g
        m_hat = self._m / (1.0 - self.beta1 ** self._t)

        interval = max(1, int(self.hessian_interval))
        has_estimator = hvp_fn is not None or (params is not None and grad_fn is not None)
        if has_estimator and (self._ht == 0 or (self._t - 1) % interval == 0):
            p_arr = None if params is None else np.asarray(params, dtype=np.float64)
            h_est = self._estimate_diag_hessian(g.shape, params=p_arr, grad_fn=grad_fn, hvp_fn=hvp_fn)
            self._ht += 1
            self._h = self.beta2 * self._h + (1.0 - self.beta2) * h_est

        if self._ht > 0:
            h_hat = self._h / (1.0 - self.beta2 ** self._ht)
            # Positive curvature safeguard prevents uphill steps on non-convex saddle regions.
            precond = m_hat / np.maximum(np.abs(h_hat), float(self.damping))
        else:
            precond = m_hat

        step_lr = self.lr if lr is None else float(lr)
        if self.modulation == "sign":
            return step_lr * np.sign(precond)
        if self.modulation == "clip":
            c = float(self.clip_value)
            return step_lr * np.clip(precond, -c, c)
        raise ValueError("modulation must be 'sign' or 'clip'.")


# ---------------------------------------------------------------------------
# Constraint-Aware CTM-SRAF Generation Primitives ([yu2023ctmsraf])
# ---------------------------------------------------------------------------


def sraf_safe_region(
    target: ArrayLike,
    *,
    min_space_px: int,
    max_distance_px: int,
) -> NDArray[np.bool_]:
    """Return the legal SRAF placement band ``R_sraf = R_eff \\ R_opc`` ([yu2023ctmsraf] §III-B).

    Pixels closer than ``min_space_px`` to main features belong to the forbidden OPC
    region ``R_opc``; pixels farther than ``max_distance_px`` have negligible optical
    coupling.
    """
    d_min = int(min_space_px)
    d_max = int(max_distance_px)
    if d_min < 0 or d_max <= d_min:
        raise ValueError("Require 0 <= min_space_px < max_distance_px.")
    binary = (_as_float2d(target, "target") >= 0.5).astype(np.float64)
    r_opc = dilate(binary, disc_kernel(d_min)) >= 0.5
    r_eff = dilate(binary, disc_kernel(d_max)) >= 0.5
    return r_eff & (~r_opc)


def select_sraf_seeds(
    ctm: ArrayLike,
    safe_region: ArrayLike,
    *,
    min_space_px: float,
    seed_size_px: int = 3,
    min_ctm: float = 0.2,
    penalty: float | None = None,
    max_iters: int = 40,
    tol: float = 1e-6,
    seed: int = 0,
) -> tuple[NDArray[np.intp], NDArray[np.float64]]:
    """Select conflict-free SRAF seeds from a CTM via 0-1 IQP ([yu2023ctmsraf] Alg. 1).

    Finds 4-neighbor local maxima of ``ctm`` inside ``safe_region`` above ``min_ctm``,
    scores each candidate by its ``seed_size_px x seed_size_px`` mean CTM (Def. 1),
    builds the pairwise conflict matrix for distance ``< min_space_px`` (Def. 2),
    and solves ``max w^T z - 0.5 * lambda * z^T H z`` via exact line-search relaxation
    (Eqs. 8-12 & Theorem 3). Returns ``(selected_rc, selected_weights)``.
    """
    ctm_arr = _as_float2d(ctm, "ctm")
    safe = np.asarray(safe_region, dtype=np.bool_)
    if safe.shape != ctm_arr.shape:
        raise ValueError(f"safe_region shape {safe.shape} does not match ctm {ctm_arr.shape}.")
    k = int(seed_size_px)
    if k < 1 or k % 2 == 0:
        raise ValueError("seed_size_px must be a positive odd integer.")

    # 4-neighbor strict/weak local maxima inside safe_region
    pad = np.pad(ctm_arr, ((1, 1), (1, 1)), mode="constant", constant_values=-np.inf)
    c = pad[1:-1, 1:-1]
    is_peak = (
        safe
        & (c >= float(min_ctm))
        & (c >= pad[:-2, 1:-1])
        & (c >= pad[2:, 1:-1])
        & (c >= pad[1:-1, :-2])
        & (c >= pad[1:-1, 2:])
        & (
            (c > pad[:-2, 1:-1])
            | (c > pad[2:, 1:-1])
            | (c > pad[1:-1, :-2])
            | (c > pad[1:-1, 2:])
        )
    )
    cand_r, cand_c = np.nonzero(is_peak)
    n = cand_r.size
    if n == 0:
        return np.zeros((0, 2), dtype=np.intp), np.zeros((0,), dtype=np.float64)

    # Definition 1: seed candidate weight = average CTM in v x v neighborhood
    smoothed = box_filter(ctm_arr, k, pad_mode="edge")
    w = smoothed[cand_r, cand_c].astype(np.float64)
    coords = np.stack((cand_r, cand_c), axis=-1)

    # Definition 2: symmetric conflict matrix H_ij = 1 iff dist(p_i, p_j) < delta (i != j)
    dr = cand_r[:, None].astype(np.float64) - cand_r[None, :].astype(np.float64)
    dc = cand_c[:, None].astype(np.float64) - cand_c[None, :].astype(np.float64)
    h_mat = ((dr * dr + dc * dc) < (float(min_space_px) ** 2)).astype(np.float64)
    np.fill_diagonal(h_mat, 0.0)

    # Algorithm 1: 0-1 IQP iterative maximization with exact Theorem 3 line search
    lam = float(1.5 * np.max(w) + 1e-6) if penalty is None else float(penalty)
    rng = np.random.default_rng(seed)
    u = rng.uniform(0.0, 1.0, size=n)

    def obj(v: NDArray[np.float64]) -> float:
        return float(v @ w - 0.5 * lam * (v @ (h_mat @ v)))

    best_z = np.zeros(n, dtype=np.float64)
    best_val = -np.inf
    prev_val = obj(u)

    for _ in range(int(max_iters)):
        hu = h_mat @ u
        z = (lam * hu < w).astype(np.float64)
        val_z = obj(z)
        if val_z > best_val:
            best_val = val_z
            best_z = z.copy()
        if val_z >= prev_val:
            u_next = z
        else:
            diff = z - u
            denom = float(lam * (diff @ (h_mat @ diff)))
            if denom > 1e-12:
                theta = float(np.clip(((w - lam * hu) @ diff) / denom, 0.0, 1.0))
            else:
                theta = 0.0
            u_next = theta * z + (1.0 - theta) * u
        next_val = obj(u_next)
        u = u_next
        if abs(next_val - prev_val) < float(tol):
            break
        prev_val = next_val

    # Final hard conflict-free projection preserving highest-weight seeds (Theorem 1 guarantee)
    selected_idx = np.flatnonzero(best_z >= 0.5)
    order = selected_idx[np.argsort(-w[selected_idx])]
    kept: list[int] = []
    for idx in order.tolist():
        if all(h_mat[idx, other] == 0.0 for other in kept):
            kept.append(idx)
    # Also greedily add any non-conflicting unselected high-weight candidates
    remaining = [i for i in np.argsort(-w).tolist() if i not in set(kept)]
    for idx in remaining:
        if all(h_mat[idx, other] == 0.0 for other in kept):
            kept.append(idx)
    kept_arr = np.array(kept, dtype=np.intp)
    return coords[kept_arr], w[kept_arr]


def evolve_sraf_boxes(
    ctm: ArrayLike,
    seeds_rc: ArrayLike,
    safe_region: ArrayLike,
    *,
    threshold_ratio: float = 0.65,
    min_width_px: int = 2,
    max_length_px: int = 12,
    min_space_px: int = 3,
) -> tuple[FloatArray2D, list[tuple[int, int, int, int]]]:
    """Probe-based rectangular SRAF shape evolution ([yu2023ctmsraf] §III-D, Eqs. 13-15).

    Casts left/right/up/down probes from each seed center in descending CTM order until
    CTM drops below ``threshold_ratio * ctm[center]`` or leaves ``safe_region``, applies
    aspect-ratio adjustment (Eqs. 13-14) and max-length compression (Eq. 15), and enforces
    inter-SRAF spacing ``min_space_px``. Returns ``(sraf_mask, boxes_px)`` where each box
    is ``(r0, r1, c0, c1)``.
    """
    ctm_arr = _as_float2d(ctm, "ctm")
    safe = np.asarray(safe_region, dtype=np.bool_)
    ny, nx = ctm_arr.shape
    seeds = np.asarray(seeds_rc, dtype=np.intp)
    sraf_mask = np.zeros((ny, nx), dtype=np.float64)
    boxes: list[tuple[int, int, int, int]] = []
    if seeds.size == 0:
        return sraf_mask, boxes

    occupied_guard = np.zeros((ny, nx), dtype=np.bool_)
    min_w = max(1, int(min_width_px))
    max_len = max(min_w, int(max_length_px))
    space = max(0, int(min_space_px))

    def _probe(r: int, c: int, dr: int, dc: int, th: float) -> int:
        dist = 0
        rr, cc = r, c
        while dist < max_len:
            nr, nc = rr + dr, cc + dc
            if not (0 <= nr < ny and 0 <= nc < nx):
                break
            if not safe[nr, nc] or occupied_guard[nr, nc] or ctm_arr[nr, nc] < th:
                break
            rr, cc = nr, nc
            dist += 1
        return dist

    for r, c in seeds.tolist():
        if not (0 <= r < ny and 0 <= c < nx) or not safe[r, c] or occupied_guard[r, c]:
            continue
        i_evo = float(threshold_ratio) * float(ctm_arr[r, c])
        lp_l = max(1.0, float(_probe(r, c, 0, -1, i_evo)))
        lp_r = max(1.0, float(_probe(r, c, 0, 1, i_evo)))
        lp_u = max(1.0, float(_probe(r, c, -1, 0, i_evo)))
        lp_d = max(1.0, float(_probe(r, c, 1, 0, i_evo)))

        # Eqs. 13-14: aspect-ratio weighted sizing
        total = lp_l + lp_r + lp_u + lp_d
        coeff = (lp_l + lp_r) / max(total, 1e-9)
        ll, lr_v = coeff * lp_l, coeff * lp_r
        lu, ld = (1.0 - coeff) * lp_u, (1.0 - coeff) * lp_d

        # Eq. 15: proportional compression when exceeding max_length_px
        if ll + lr_v > max_len:
            scale = max_len / (ll + lr_v)
            ll *= scale
            lr_v *= scale
        if lu + ld > max_len:
            scale = max_len / (lu + ld)
            lu *= scale
            ld *= scale

        # Ensure at least min_width_px along each axis while keeping within safe_region
        c0 = max(0, int(round(c - max(ll, 0.5 * min_w))))
        c1 = min(nx, max(c0 + min_w, int(round(c + max(lr_v, 0.5 * min_w)))))
        r0 = max(0, int(round(r - max(lu, 0.5 * min_w))))
        r1 = min(ny, max(r0 + min_w, int(round(r + max(ld, 0.5 * min_w)))))

        # Clip box strictly to safe_region and non-conflicting area
        if not safe[r0:r1, c0:c1].all() or occupied_guard[r0:r1, c0:c1].any():
            # Fallback to minimal legal square centered at seed if expanded box hits boundary
            half = min_w // 2
            r0, r1 = max(0, r - half), min(ny, r - half + min_w)
            c0, c1 = max(0, c - half), min(nx, c - half + min_w)
            if (r1 - r0) < min_w or (c1 - c0) < min_w:
                continue
            if not safe[r0:r1, c0:c1].all() or occupied_guard[r0:r1, c0:c1].any():
                continue

        sraf_mask[r0:r1, c0:c1] = 1.0
        boxes.append((r0, r1, c0, c1))
        gr0, gr1 = max(0, r0 - space), min(ny, r1 + space)
        gc0, gc1 = max(0, c0 - space), min(nx, c1 + space)
        occupied_guard[gr0:gr1, gc0:gc1] = True

    return sraf_mask, boxes


def filter_printable_srafs(
    model: OpticalModel,
    main_mask: ArrayLike,
    sraf_boxes: list[tuple[int, int, int, int]],
    *,
    corner_idx: int = 1,
    threshold_margin: float = 0.0,
) -> tuple[FloatArray2D, list[tuple[int, int, int, int]]]:
    """Remove any SRAF rectangle that prints on wafer at the worst-case (overdose) corner.

    Simulates ``main_mask | sraf_mask`` at ``corner_idx`` (default ``1`` when available,
    falling back to nominal ``0``) and drops any SRAF box whose interior aerial intensity
    reaches ``model.nominal_threshold - threshold_margin``.
    """
    main = (_as_float2d(main_mask, "main_mask") >= 0.5).astype(np.float64)
    kept = list(sraf_boxes)
    ci = int(corner_idx) if int(corner_idx) < model.num_corners else 0
    limit = model.nominal_threshold - float(threshold_margin)

    while kept:
        sraf_mask = np.zeros_like(main)
        for r0, r1, c0, c1 in kept:
            sraf_mask[r0:r1, c0:c1] = 1.0
        aerial = model.simulate(np.maximum(main, sraf_mask), corner_idx=ci)
        next_kept = [
            box for box in kept if float(np.max(aerial[box[0] : box[1], box[2] : box[3]])) < limit
        ]
        if len(next_kept) == len(kept):
            return sraf_mask, kept
        kept = next_kept
    return np.zeros_like(main), []


# ---------------------------------------------------------------------------
# Paper-standard mask complexity & manufacturability metrics (MSA, MSD, #Shots)
# ---------------------------------------------------------------------------


def mask_complexity(mask: ArrayLike, pixel_nm: float) -> dict[str, Any]:
    """Compute paper-standard mask manufacturability metrics on a binary mask grid.

    Returns a dictionary containing:
    - ``island_count``: number of 4-connected foreground islands.
    - ``min_shape_area_nm2`` (MSA, CurvyILT Def. 3, [yang2025curvyilt]): area of
      the smallest isolated shape in nm^2.
    - ``min_shape_distance_nm`` (MSD, CurvyILT Def. 4, [yang2025curvyilt]):
      exact minimum Euclidean distance in nm between distinct islands (``None``
      when fewer than 2 islands exist).
    - ``shot_count`` (#Shots, DiffOPC §2.2, [chen2024diffopc]): number of
      horizontal-strip Manhattan rectangles needed to fracture the binary mask.
    - ``area_nm2`` and ``perimeter_nm``: total foreground area and boundary length.
    """
    px = float(pixel_nm)
    if not np.isfinite(px) or px <= 0.0:
        raise ValueError("pixel_nm must be positive and finite.")
    m = _as_float2d(mask, "mask")
    return json.loads(_core.ops_mask_complexity_json(m, px))


__all__ = [
    "AdamOptimizer",
    "HutchinsonSecondOrderOptimizer",
    "SACGOptimizer",
    "binarization_loss_and_grad",
    "block_max_filter",
    "box_filter",
    "box_filter_vjp",
    "closing",
    "curvature_loss_and_grad",
    "curvilinear_morph_filter",
    "curvilinear_retarget",
    "dilate",
    "disc_kernel",
    "erode",
    "evolve_sraf_boxes",
    "filter_printable_srafs",
    "gradient_magnitude",
    "high_freq_loss_and_grad",
    "inverse_sigmoid_mask",
    "mask_complexity",
    "mean_curvature_flow",
    "opening",
    "reinitialize_sdf",
    "select_sraf_seeds",
    "sigmoid_mask",
    "signed_distance_field",
    "spatial_attention_map",
    "sraf_safe_region",
    "tv_loss_and_grad",
]
