"""Native C++/CUDA extension dispatch for torchfx.

The precompiled ``torchfx_ext`` module exposes the kernels backing every
stateful filter and dynamics/spatial effect in TorchFX:

- ``biquad_forward``     — single biquad section (DF2T, CUDA or CPU)
- ``sos_forward``        — K-section SOS cascade (DF2T, CUDA or CPU)
- ``delay_line_forward`` — delay with wet/dry mix (CUDA or CPU)
- ``compressor_forward`` — decoupled peak/RMS compressor (CUDA or CPU)
- ``expander_forward``   — downward expander / noise gate (CUDA or CPU)
- ``limiter_forward``    — look-ahead brick-wall limiter (CUDA or CPU)
- ``reverb_forward``     — Freeverb-style algorithmic reverb (CUDA or CPU)

"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import torch

from torchfx import torchfx_ext as _ext  # type: ignore[attr-defined]

if TYPE_CHECKING:
    from torch import Tensor

logger = logging.getLogger(__name__)

# Dispatch boundary: signals with T <= threshold use the fused sequential CUDA
# kernel; longer signals use the single-pass decoupled-look-back parallel scan.
PARALLEL_SCAN_THRESHOLD = 2048  # float32 default
PARALLEL_SCAN_THRESHOLD_FP64 = 1024  # float64 default


def _default_threshold(dtype: torch.dtype) -> int:
    """Dtype-aware sequential-vs-parallel-scan default boundary."""
    return PARALLEL_SCAN_THRESHOLD_FP64 if dtype == torch.float64 else PARALLEL_SCAN_THRESHOLD


def _select_native_dtype(x: Tensor) -> torch.dtype:
    """Select native kernel dtype for an input tensor (float32 or float64).

    Half-precision inputs are rejected for IIR kernels: feedback recurrences are
    not numerically safe in float16/bfloat16.

    """
    if not x.is_floating_point():
        raise TypeError("Input tensor must use a floating-point dtype.")
    if x.dtype in (torch.float16, torch.bfloat16):
        raise TypeError(
            f"Half-precision input ({x.dtype}) is not supported by the native filter "
            "kernels: the IIR feedback recurrence is not numerically safe in "
            "float16/bfloat16. Cast to float32 or float64 first (e.g. x.float())."
        )
    return torch.float64 if x.dtype == torch.float64 else torch.float32


def _normalize_2d(
    x: Tensor, *, allow_half: bool = True
) -> tuple[Tensor, torch.Size, torch.dtype, torch.dtype]:
    """Validate and reshape ``x`` of shape ``[..., T]`` to 2D ``[C, T]`` in native dtype."""
    if x.ndim < 1:
        raise ValueError("Input tensor must have at least 1 dimension.")
    if allow_half:
        if not x.is_floating_point():
            raise TypeError("Input tensor must use a floating-point dtype.")
        native_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    else:
        native_dtype = _select_native_dtype(x)

    orig_shape = x.shape
    orig_dtype = x.dtype
    if x.ndim == 1:
        x_2d = x.unsqueeze(0)
    elif x.ndim == 2:
        x_2d = x
    else:
        x_2d = x.reshape(-1, x.size(-1))

    x_native = x_2d if x_2d.dtype == native_dtype else x_2d.to(dtype=native_dtype)
    return x_native, orig_shape, orig_dtype, native_dtype


def _restore_shape(y_native: Tensor, orig_shape: torch.Size, orig_dtype: torch.dtype) -> Tensor:
    """Restore original dtype and shape from a 2D native kernel output."""
    y = y_native if y_native.dtype == orig_dtype else y_native.to(dtype=orig_dtype)
    if len(orig_shape) == 1:
        return y.squeeze(0)
    if len(orig_shape) == 2:
        return y
    return y.reshape(orig_shape)


def is_native_available() -> bool:
    """Check whether the native C++/CUDA extension is available.

    Examples
    --------
    >>> from torchfx import is_native_available
    >>> is_native_available()
    True

    .. versionadded:: 0.5.0

    """
    return True


def biquad_forward(
    x: Tensor,
    b: Tensor,
    a: Tensor,
    state: Tensor | None = None,
    *,
    a1_f64: float | None = None,
    a2_f64: float | None = None,
    threshold: int | None = None,
) -> tuple[Tensor, Tensor]:
    """Dispatch a single DF2T biquad section to the native kernel.

    Returns ``(y, new_state)`` where ``new_state`` has shape ``[C, 2]``.

    """
    x_native, orig_shape, orig_dtype, dtype = _normalize_2d(x, allow_half=False)
    C = x_native.size(0)
    device = x_native.device
    if threshold is None:
        threshold = _default_threshold(dtype)

    if state is None:
        st = torch.zeros(C, 2, device=device, dtype=dtype)
    else:
        st = (
            state
            if (state.device == device and state.dtype == dtype)
            else state.to(device=device, dtype=dtype)
        )

    if a1_f64 is None or a2_f64 is None:
        a_cpu = a.detach().cpu() if a.is_cuda else a
        a1_f64 = float(a_cpu[1])
        a2_f64 = float(a_cpu[2])

    b_native = b if (b.dtype == dtype and b.device.type == "cpu") else b.to(dtype=dtype)
    y_native, new_state = _ext.biquad_forward(
        x_native,
        b_native,
        a1_f64,
        a2_f64,
        st,
        threshold,
    )
    return _restore_shape(y_native, orig_shape, orig_dtype), new_state


def parallel_iir_forward(
    x: Tensor,
    sos: Tensor,
    state: Tensor | None = None,
    *,
    sos_cpu: Tensor | None = None,
    threshold: int | None = None,
) -> tuple[Tensor, Tensor]:
    """Dispatch a DF2T SOS cascade to the native kernel.

    Returns ``(y, new_state)`` where ``new_state`` has shape ``[K, C, 2]``.

    """
    x_native, orig_shape, orig_dtype, dtype = _normalize_2d(x, allow_half=False)
    C = x_native.size(0)
    K = sos.shape[0]
    device = x_native.device
    if threshold is None:
        threshold = _default_threshold(dtype)

    if state is None:
        st = torch.zeros(K, C, 2, device=device, dtype=dtype)
    else:
        st = (
            state
            if (state.device == device and state.dtype == dtype)
            else state.to(device=device, dtype=dtype)
        )

    sos_device = (
        sos if (sos.device == device and sos.dtype == dtype) else sos.to(device=device, dtype=dtype)
    )

    # Keep sos_cpu as CPU float64 (no per-forward float32 recast!).
    if sos_cpu is None:
        sos_cpu_f64 = (
            sos.detach().to(dtype=torch.float64, device="cpu") if sos.is_cuda else sos_device
        )
    elif sos_cpu.device.type != "cpu":
        sos_cpu_f64 = sos_cpu.detach().to(dtype=torch.float64, device="cpu")
    else:
        sos_cpu_f64 = sos_cpu

    y_native, new_state = _ext.sos_forward(
        x_native,
        sos_device,
        sos_cpu_f64,
        st,
        threshold,
    )
    return _restore_shape(y_native, orig_shape, orig_dtype), new_state


def delay_line_forward(
    x: Tensor,
    delay_samples: int,
    decay: float,
    mix: float,
) -> Tensor:
    """Dispatch delay line to native kernel (CUDA or CPU)."""
    if delay_samples < 0:
        raise ValueError(f"delay_samples must be non-negative, got {delay_samples}.")
    x_native, orig_shape, orig_dtype, _ = _normalize_2d(x)
    result_native: Tensor = _ext.delay_line_forward(x_native, delay_samples, decay, mix)
    return _restore_shape(result_native, orig_shape, orig_dtype)


def _cached_state(
    holder: dict[str, Any] | None,
    key: str,
    x_native: Tensor,
    *,
    expected_dtype: torch.dtype | None = None,
) -> Tensor | None:
    """Fetch a cached per-channel state tensor compatible with ``x_native``."""
    if holder is None:
        return None
    st = holder.get(key)
    if not isinstance(st, torch.Tensor):
        return None
    dtype = x_native.dtype if expected_dtype is None else expected_dtype
    if st.size(0) != x_native.size(0) or st.dtype != dtype or st.device != x_native.device:
        return None
    return st


def compressor_forward(
    x: Tensor,
    threshold_db: float,
    inv_ratio: float,
    knee_db: float,
    makeup_db: float,
    attack_coeff: float,
    release_coeff: float,
    rms_coeff: float,
    detector: int,
    state: dict[str, Tensor] | None = None,
) -> Tensor:
    """Dispatch the compressor to the native kernel (CUDA or CPU)."""
    x_native, orig_shape, orig_dtype, _ = _normalize_2d(x)
    st = _cached_state(state, "detector", x_native)
    result_native, st_out = _ext.compressor_forward(
        x_native,
        threshold_db,
        inv_ratio,
        knee_db,
        makeup_db,
        attack_coeff,
        release_coeff,
        rms_coeff,
        detector,
        st,
    )
    if state is not None:
        state["detector"] = st_out
    return _restore_shape(result_native, orig_shape, orig_dtype)


def expander_forward(
    x: Tensor,
    threshold_db: float,
    slope: float,
    knee_db: float,
    floor_db: float,
    attack_coeff: float,
    release_coeff: float,
    rms_coeff: float,
    detector: int,
    state: dict[str, Tensor] | None = None,
) -> Tensor:
    """Dispatch the downward expander / gate to the native kernel (CUDA or CPU)."""
    x_native, orig_shape, orig_dtype, _ = _normalize_2d(x)
    st = _cached_state(state, "detector", x_native)
    result_native, st_out = _ext.expander_forward(
        x_native,
        threshold_db,
        slope,
        knee_db,
        floor_db,
        attack_coeff,
        release_coeff,
        rms_coeff,
        detector,
        st,
    )
    if state is not None:
        state["detector"] = st_out
    return _restore_shape(result_native, orig_shape, orig_dtype)


def limiter_forward(
    x: Tensor,
    threshold_lin: float,
    attack_coeff: float,
    release_coeff: float,
    lookahead_samples: int,
    state: dict[str, Tensor] | None = None,
) -> Tensor:
    """Dispatch the look-ahead brick-wall limiter to the native kernel (CUDA or CPU).

    On CPU, the O(T) monotonic-deque look-ahead max runs fused inside the native
    kernel with zero intermediate tensor allocations. On CUDA, the look-ahead
    windowed peak is computed with a vectorised forward max-pool.

    """
    x_native, orig_shape, orig_dtype, _ = _normalize_2d(x)
    st = _cached_state(state, "gain", x_native)
    lookahead = max(0, int(lookahead_samples))

    if x_native.size(1) == 0 or x_native.size(0) == 0:
        if state is not None and st is None:
            state["gain"] = torch.ones(
                (x_native.size(0), 1), dtype=x_native.dtype, device=x_native.device
            )
        return _restore_shape(torch.empty_like(x_native), orig_shape, orig_dtype)

    if x_native.is_cuda:
        abs_x = x_native.abs()
        if lookahead > 0:
            padded = torch.nn.functional.pad(abs_x, (0, lookahead))
            peak_env: Tensor | None = (
                torch.nn.functional.max_pool1d(
                    padded.unsqueeze(0), kernel_size=lookahead + 1, stride=1
                )
                .squeeze(0)
                .contiguous()
            )
        else:
            peak_env = abs_x.contiguous()
    else:
        peak_env = None

    result_native, st_out = _ext.limiter_forward(
        x_native,
        peak_env,
        threshold_lin,
        attack_coeff,
        release_coeff,
        st,
        lookahead,
    )
    if state is not None:
        state["gain"] = st_out
    return _restore_shape(result_native, orig_shape, orig_dtype)


def reverb_forward(
    x: Tensor,
    fs: int,
    feedback: float,
    damp: float,
    input_gain: float,
    allpass_fb: float,
    wet: float,
    dry: float,
    state: dict[str, Any] | None = None,
) -> Tensor:
    """Dispatch the Freeverb-style reverb to the native kernel (CUDA or CPU)."""
    x_native, orig_shape, orig_dtype, _ = _normalize_2d(x)

    scratch = _cached_state(state, "scratch", x_native)
    fstore = _cached_state(state, "fstore", x_native)
    idx = _cached_state(state, "idx", x_native, expected_dtype=torch.int32)
    same_fs = state is not None and state.get("_fs_marker") == int(fs)
    if scratch is None or fstore is None or idx is None or not same_fs:
        scratch = fstore = idx = None

    result_native, scratch_out, fstore_out, idx_out = _ext.reverb_forward(
        x_native,
        int(fs),
        feedback,
        damp,
        input_gain,
        allpass_fb,
        wet,
        dry,
        scratch,
        fstore,
        idx,
    )
    if state is not None:
        state["scratch"] = scratch_out
        state["fstore"] = fstore_out
        state["idx"] = idx_out
        state["_fs_marker"] = int(fs)
    return _restore_shape(result_native, orig_shape, orig_dtype)
