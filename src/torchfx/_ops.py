"""Native Rust (Fluxion) + optional CUDA extension dispatch for torchfx.

CPU kernels are served by the pre-built Rust ``fluxion-dsp`` package (ABI3 wheel,
zero ``libtorch`` ABI coupling). CUDA kernels are served by the optional compiled
``torchfx_ext`` extension when installed in a CUDA build.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from fluxion import _fluxion as _flux_mod

_flux: Any = _flux_mod

try:
    from torchfx import torchfx_ext as _cuda_ext  # type: ignore[attr-defined]
except ImportError:
    _cuda_ext = None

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


def _require_cuda_ext() -> Any:
    """Return the compiled CUDA extension or raise a clear RuntimeError."""
    if _cuda_ext is None:
        raise RuntimeError(
            "CUDA tensor passed to TorchFX, but the optional CUDA extension "
            "(torchfx_ext) is not installed. Reinstall TorchFX with CUDA support "
            "or move tensors to CPU."
        )
    return _cuda_ext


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


def _as_cpu_numpy(t: Tensor) -> np.ndarray[Any, Any]:
    """Zero-copy view of a CPU tensor as a C-contiguous NumPy array."""
    return t.detach().contiguous().numpy()


def is_native_available() -> bool:
    """Check whether native DSP kernels are available (always True via ``fluxion-dsp``).

    .. versionadded:: 0.5.0

    """
    return True


def is_cuda_extension_available() -> bool:
    """Check whether the optional compiled CUDA extension (``torchfx_ext``) is loaded."""
    return _cuda_ext is not None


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

    if a1_f64 is None or a2_f64 is None:
        a_cpu = a.detach().cpu() if a.is_cuda else a
        a1_f64 = float(a_cpu[1])
        a2_f64 = float(a_cpu[2])

    if x_native.is_cuda:
        ext = _require_cuda_ext()
        if threshold is None:
            threshold = _default_threshold(dtype)
        st = (
            torch.zeros(C, 2, device=device, dtype=dtype)
            if state is None
            else (
                state
                if (state.device == device and state.dtype == dtype)
                else state.to(device=device, dtype=dtype)
            )
        )
        b_native = b if (b.dtype == dtype and b.device.type == "cpu") else b.to(dtype=dtype)
        y_native, new_state = ext.biquad_forward(x_native, b_native, a1_f64, a2_f64, st, threshold)
        return _restore_shape(y_native, orig_shape, orig_dtype), new_state

    # CPU path: Fluxion stateful 1-section SOS (zero-copy NumPy <-> Torch).
    b_cpu = b.detach().cpu() if b.is_cuda else b.detach()
    np_dtype = np.float64 if dtype == torch.float64 else np.float32
    sos_np = np.array(
        [[float(b_cpu[0]), float(b_cpu[1]), float(b_cpu[2]), a1_f64, a2_f64]],
        dtype=np_dtype,
    )
    st_np = None
    if state is not None:
        st_cpu = (
            state
            if (state.device.type == "cpu" and state.dtype == dtype)
            else state.to(device="cpu", dtype=dtype)
        )
        st_np = _as_cpu_numpy(st_cpu.unsqueeze(0))

    fn = (
        _flux.sos_forward_stateful_f64 if dtype == torch.float64 else _flux.sos_forward_stateful_f32
    )
    y_np, st_out_np = fn(_as_cpu_numpy(x_native), sos_np, st_np)
    y_native = torch.from_numpy(y_np)
    new_state = torch.from_numpy(st_out_np).squeeze(0)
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

    if x_native.is_cuda:
        ext = _require_cuda_ext()
        if threshold is None:
            threshold = _default_threshold(dtype)
        st = (
            torch.zeros(K, C, 2, device=device, dtype=dtype)
            if state is None
            else (
                state
                if (state.device == device and state.dtype == dtype)
                else state.to(device=device, dtype=dtype)
            )
        )
        sos_device = (
            sos
            if (sos.device == device and sos.dtype == dtype)
            else sos.to(device=device, dtype=dtype)
        )
        if sos_cpu is None:
            sos_cpu_f64 = (
                sos.detach().to(dtype=torch.float64, device="cpu") if sos.is_cuda else sos_device
            )
        elif sos_cpu.device.type != "cpu":
            sos_cpu_f64 = sos_cpu.detach().to(dtype=torch.float64, device="cpu")
        else:
            sos_cpu_f64 = sos_cpu
        y_native, new_state = ext.sos_forward(x_native, sos_device, sos_cpu_f64, st, threshold)
        return _restore_shape(y_native, orig_shape, orig_dtype), new_state

    # CPU path: Fluxion stateful planar SOS (AVX2 8x8 + Rayon for f32).
    sos_src = sos_cpu if (sos_cpu is not None and sos_cpu.device.type == "cpu") else sos
    sos_mat = (
        sos_src
        if (sos_src.device.type == "cpu" and sos_src.dtype == dtype)
        else sos_src.detach().to(device="cpu", dtype=dtype)
    )
    st_np = None
    if state is not None:
        st_cpu = (
            state
            if (state.device.type == "cpu" and state.dtype == dtype)
            else state.to(device="cpu", dtype=dtype)
        )
        st_np = _as_cpu_numpy(st_cpu)

    fn = (
        _flux.sos_forward_stateful_f64 if dtype == torch.float64 else _flux.sos_forward_stateful_f32
    )
    y_np, st_out_np = fn(_as_cpu_numpy(x_native), _as_cpu_numpy(sos_mat), st_np)
    return _restore_shape(torch.from_numpy(y_np), orig_shape, orig_dtype), torch.from_numpy(
        st_out_np
    )


def delay_line_forward(
    x: Tensor,
    delay_samples: int,
    decay: float,
    mix: float,
) -> Tensor:
    """Dispatch delay line to native kernel (Fluxion CPU or CUDA)."""
    if delay_samples < 0:
        raise ValueError(f"delay_samples must be non-negative, got {delay_samples}.")
    x_native, orig_shape, orig_dtype, dtype = _normalize_2d(x)
    if x_native.is_cuda:
        ext = _require_cuda_ext()
        result_native: Tensor = ext.delay_line_forward(x_native, delay_samples, decay, mix)
        return _restore_shape(result_native, orig_shape, orig_dtype)

    fn = _flux.delay_line_forward_f64 if dtype == torch.float64 else _flux.delay_line_forward_f32
    y_np = fn(_as_cpu_numpy(x_native), int(delay_samples), float(decay), float(mix))
    return _restore_shape(torch.from_numpy(y_np), orig_shape, orig_dtype)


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
    """Dispatch the compressor to the native kernel (Fluxion CPU or CUDA)."""
    x_native, orig_shape, orig_dtype, dtype = _normalize_2d(x)
    st = _cached_state(state, "detector", x_native)

    if x_native.is_cuda:
        ext = _require_cuda_ext()
        result_native, st_out = ext.compressor_forward(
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
    else:
        fn = (
            _flux.compressor_forward_stateful_f64
            if dtype == torch.float64
            else _flux.compressor_forward_stateful_f32
        )
        y_np, st_np = fn(
            _as_cpu_numpy(x_native),
            float(threshold_db),
            float(inv_ratio),
            float(knee_db),
            float(makeup_db),
            float(attack_coeff),
            float(release_coeff),
            float(rms_coeff),
            int(detector),
            None if st is None else _as_cpu_numpy(st),
        )
        result_native = torch.from_numpy(y_np)
        st_out = torch.from_numpy(st_np)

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
    """Dispatch the downward expander / gate to the native kernel (Fluxion CPU or CUDA)."""
    x_native, orig_shape, orig_dtype, dtype = _normalize_2d(x)
    st = _cached_state(state, "detector", x_native)

    if x_native.is_cuda:
        ext = _require_cuda_ext()
        result_native, st_out = ext.expander_forward(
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
    else:
        fn = (
            _flux.expander_forward_stateful_f64
            if dtype == torch.float64
            else _flux.expander_forward_stateful_f32
        )
        y_np, st_np = fn(
            _as_cpu_numpy(x_native),
            float(threshold_db),
            float(slope),
            float(knee_db),
            float(floor_db),
            float(attack_coeff),
            float(release_coeff),
            float(rms_coeff),
            int(detector),
            None if st is None else _as_cpu_numpy(st),
        )
        result_native = torch.from_numpy(y_np)
        st_out = torch.from_numpy(st_np)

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
    """Dispatch the look-ahead brick-wall limiter to the native kernel (Fluxion CPU or CUDA).

    On CPU, the O(T) monotonic-deque look-ahead max runs fused inside Fluxion
    with zero intermediate tensor allocations. On CUDA, the look-ahead windowed
    peak is computed with a vectorised forward max-pool.

    """
    x_native, orig_shape, orig_dtype, dtype = _normalize_2d(x)
    st = _cached_state(state, "gain", x_native)
    lookahead = max(0, int(lookahead_samples))

    if x_native.size(1) == 0 or x_native.size(0) == 0:
        if state is not None and st is None:
            state["gain"] = torch.ones(
                (x_native.size(0), 1), dtype=x_native.dtype, device=x_native.device
            )
        return _restore_shape(torch.empty_like(x_native), orig_shape, orig_dtype)

    if x_native.is_cuda:
        ext = _require_cuda_ext()
        abs_x = x_native.abs()
        if lookahead > 0:
            padded = torch.nn.functional.pad(abs_x, (0, lookahead))
            peak_env = (
                torch.nn.functional.max_pool1d(
                    padded.unsqueeze(0), kernel_size=lookahead + 1, stride=1
                )
                .squeeze(0)
                .contiguous()
            )
        else:
            peak_env = abs_x.contiguous()
        result_native, st_out = ext.limiter_forward(
            x_native,
            peak_env,
            threshold_lin,
            attack_coeff,
            release_coeff,
            st,
            lookahead,
        )
    else:
        fn = (
            _flux.limiter_forward_stateful_f64
            if dtype == torch.float64
            else _flux.limiter_forward_stateful_f32
        )
        y_np, st_np = fn(
            _as_cpu_numpy(x_native),
            None,
            float(threshold_lin),
            float(attack_coeff),
            float(release_coeff),
            None if st is None else _as_cpu_numpy(st),
            lookahead,
        )
        result_native = torch.from_numpy(y_np)
        st_out = torch.from_numpy(st_np)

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
    """Dispatch the Freeverb-style reverb to the native kernel (Fluxion CPU or CUDA)."""
    x_native, orig_shape, orig_dtype, dtype = _normalize_2d(x)

    scratch = _cached_state(state, "scratch", x_native)
    fstore = _cached_state(state, "fstore", x_native)
    idx = _cached_state(state, "idx", x_native, expected_dtype=torch.int32)
    same_fs = state is not None and state.get("_fs_marker") == int(fs)
    if scratch is None or fstore is None or idx is None or not same_fs:
        scratch = fstore = idx = None

    if x_native.is_cuda:
        ext = _require_cuda_ext()
        result_native, scratch_out, fstore_out, idx_out = ext.reverb_forward(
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
    else:
        fn = (
            _flux.reverb_forward_stateful_f64
            if dtype == torch.float64
            else _flux.reverb_forward_stateful_f32
        )
        y_np, sc_np, fs_np, ix_np = fn(
            _as_cpu_numpy(x_native),
            int(fs),
            float(feedback),
            float(damp),
            float(input_gain),
            float(allpass_fb),
            float(wet),
            float(dry),
            None if scratch is None else _as_cpu_numpy(scratch),
            None if fstore is None else _as_cpu_numpy(fstore),
            None if idx is None else _as_cpu_numpy(idx),
        )
        result_native = torch.from_numpy(y_np)
        scratch_out = torch.from_numpy(sc_np)
        fstore_out = torch.from_numpy(fs_np)
        idx_out = torch.from_numpy(ix_np)

    if state is not None:
        state["scratch"] = scratch_out
        state["fstore"] = fstore_out
        state["idx"] = idx_out
        state["_fs_marker"] = int(fs)
    return _restore_shape(result_native, orig_shape, orig_dtype)
