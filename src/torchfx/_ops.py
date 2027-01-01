"""Native Rust + CUDA Driver API (Fluxion) dispatch via ``torch.library.custom_op``.

Both CPU and CUDA DSP kernels are served by ``fluxion-dsp`` (a single ``abi3`` wheel
with zero ``libtorch`` ABI coupling and embedded forward-compatible CUDA PTX loaded
dynamically through ``libcuda.so.1`` / ``nvcuda.dll``). Every native op is registered
with :func:`torch.library.custom_op` and ``@register_fake`` meta kernels for
``torch.compile`` and ``torch.export`` compatibility while preserving in-place state
updates for CUDA Graph capture.
"""

from __future__ import annotations

import logging
import os
from typing import Any, cast

import numpy as np
import torch
from fluxion import _fluxion as _flux_mod
from torch import Tensor

_flux: Any = _flux_mod

logger = logging.getLogger(__name__)

# Dispatch boundary: signals with T <= threshold use the fused sequential CUDA
# kernel; longer signals use the single-pass decoupled-look-back parallel scan.
PARALLEL_SCAN_THRESHOLD = 2048  # float32 default
PARALLEL_SCAN_THRESHOLD_FP64 = 1024  # float64 default

_REVERB_COMB_TUNING = (1116, 1188, 1277, 1356, 1422, 1491, 1557, 1617)
_REVERB_ALLPASS_TUNING = (556, 441, 341, 225)
_REVERB_NUM_COMBS = len(_REVERB_COMB_TUNING)
_REVERB_NUM_IDX = _REVERB_NUM_COMBS + len(_REVERB_ALLPASS_TUNING)


def _default_threshold(dtype: torch.dtype) -> int:
    """Dtype-aware sequential-vs-parallel-scan default boundary."""
    return PARALLEL_SCAN_THRESHOLD_FP64 if dtype == torch.float64 else PARALLEL_SCAN_THRESHOLD


def _reverb_scratch_len(fs: int) -> int:
    """Return per-channel Freeverb scratch length for sample rate ``fs``."""
    fn = getattr(_flux, "reverb_scratch_len", None)
    if fn is not None:
        return int(fn(int(fs)))
    scale = float(fs) / 44_100.0
    return sum(max(1, round(d * scale)) for d in _REVERB_COMB_TUNING + _REVERB_ALLPASS_TUNING)


def is_native_available() -> bool:
    """Check whether native DSP kernels are available (always True via ``fluxion-dsp``).

    .. versionadded:: 0.5.0

    """
    return True


def is_cuda_extension_available() -> bool:
    """Check whether CUDA DSP execution is available via Fluxion's CUDA Driver backend."""
    fn = getattr(_flux, "cuda_driver_available", None)
    return bool(fn()) if fn is not None else False


def _require_cuda_driver() -> None:
    """Ensure the Fluxion CUDA Driver API backend is available on this host."""
    if not is_cuda_extension_available():
        raise RuntimeError(
            "CUDA tensor passed to TorchFX, but the Fluxion CUDA Driver API backend "
            "is unavailable (no NVIDIA driver/GPU detected, or fluxion-dsp needs "
            "upgrading). Move tensors to CPU or ensure an NVIDIA CUDA driver is installed."
        )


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


# ---------------------------------------------------------------------------
# Registered torch.library.custom_op primitives (CPU + CUDA via Fluxion)
# ---------------------------------------------------------------------------


@torch.library.custom_op("torchfx::sos_forward", mutates_args=("state",))
def _sos_forward_op(
    x: Tensor,
    sos: Tensor,
    sos_cpu: Tensor,
    state: Tensor,
    threshold: int,
) -> Tensor:
    x_c = x.contiguous()
    C = x_c.size(0)
    T = x_c.size(1)
    K = sos.size(0)
    dtype = x_c.dtype

    if C == 0 or T == 0 or K == 0:
        return torch.empty((C, T), device=x_c.device, dtype=dtype)

    if x_c.is_cuda:  # pragma: no cover
        _require_cuda_driver()
        device = x_c.device
        state_was_contig = state.is_contiguous()
        state_c = state if state_was_contig else state.contiguous()
        is_f64 = dtype == torch.float64

        with torch.cuda.device(device):
            stream = int(torch.cuda.current_stream(device).cuda_stream)
            if threshold >= T:
                sos_dev = (
                    sos
                    if (sos.device == device and sos.dtype == dtype and sos.is_contiguous())
                    else sos.to(device=device, dtype=dtype).contiguous()
                )
                y_out = torch.empty((C, T), device=device, dtype=dtype)
                seq_fn = _flux.cuda_sos_sequential_f64 if is_f64 else _flux.cuda_sos_sequential_f32
                seq_fn(
                    x_c.data_ptr(),
                    sos_dev.data_ptr(),
                    state_c.data_ptr(),
                    y_out.data_ptr(),
                    K,
                    C,
                    T,
                    stream,
                )
                if not state_was_contig:
                    state.copy_(state_c)
                return y_out

            use_fused = os.environ.get("TORCHFX_FUSED_SCAN", "1")[:1] != "0"
            sos_f64_cpu = (
                sos_cpu
                if (
                    sos_cpu.device.type == "cpu"
                    and sos_cpu.dtype == torch.float64
                    and sos_cpu.is_contiguous()
                )
                else sos_cpu.detach().to(device="cpu", dtype=torch.float64).contiguous()
            )
            sos_np = sos_f64_cpu.numpy()

            y_a = torch.empty((C, T), device=device, dtype=dtype)
            y_b = torch.empty((C, T), device=device, dtype=dtype) if K > 1 else y_a
            next_state = torch.empty((K, C, 2), device=device, dtype=dtype)
            num_blocks = (T + 511) // 512

            if use_fused:
                status = torch.zeros((C * num_blocks,), device=device, dtype=torch.int32)
                aggregate = torch.empty((C * num_blocks * 6,), device=device, dtype=dtype)
                prefix = torch.empty((C * num_blocks * 6,), device=device, dtype=dtype)
                tile_counter = torch.zeros((K * C,), device=device, dtype=torch.int32)
                scan_fn = (
                    _flux.cuda_sos_cascade_scan_f64 if is_f64 else _flux.cuda_sos_cascade_scan_f32
                )
                scan_fn(
                    x_c.data_ptr(),
                    sos_np,
                    state_c.data_ptr(),
                    y_a.data_ptr(),
                    y_b.data_ptr(),
                    next_state.data_ptr(),
                    status.data_ptr(),
                    aggregate.data_ptr(),
                    prefix.data_ptr(),
                    tile_counter.data_ptr(),
                    C,
                    T,
                    stream,
                )
            else:
                block_agg = torch.empty((C * num_blocks * 6,), device=device, dtype=dtype)
                oracle_fn = (
                    _flux.cuda_sos_cascade_oracle_f64
                    if is_f64
                    else _flux.cuda_sos_cascade_oracle_f32
                )
                oracle_fn(
                    x_c.data_ptr(),
                    sos_np,
                    state_c.data_ptr(),
                    y_a.data_ptr(),
                    y_b.data_ptr(),
                    next_state.data_ptr(),
                    block_agg.data_ptr(),
                    C,
                    T,
                    stream,
                )

            state.copy_(next_state)
            return y_a if (K % 2 == 1) else y_b

    # CPU path: Fluxion stateful planar SOS (AVX2 8x8 + Rayon for f32).
    sos_mat = (
        sos_cpu
        if (sos_cpu.device.type == "cpu" and sos_cpu.dtype == dtype)
        else sos_cpu.detach().to(device="cpu", dtype=dtype)
    )
    fn = (
        _flux.sos_forward_stateful_f64 if dtype == torch.float64 else _flux.sos_forward_stateful_f32
    )
    y_np, st_out_np = fn(_as_cpu_numpy(x_c), _as_cpu_numpy(sos_mat), _as_cpu_numpy(state))
    state.copy_(torch.from_numpy(st_out_np))
    return torch.from_numpy(y_np)


@_sos_forward_op.register_fake
def _sos_forward_fake(
    x: Tensor,
    sos: Tensor,  # noqa: ARG001
    sos_cpu: Tensor,  # noqa: ARG001
    state: Tensor,  # noqa: ARG001
    threshold: int,  # noqa: ARG001
) -> Tensor:
    return torch.empty_like(x)


@torch.library.custom_op("torchfx::delay_line_forward", mutates_args=())
def _delay_line_forward_op(
    x: Tensor,
    delay_samples: int,
    decay: float,
    mix: float,
) -> Tensor:
    x_c = x.contiguous()
    C = x_c.size(0)
    T = x_c.size(1)
    if C == 0 or T == 0:
        return torch.empty_like(x_c)
    if delay_samples >= T:
        return x_c.clone()

    if x_c.is_cuda:  # pragma: no cover
        _require_cuda_driver()
        device = x_c.device
        output = torch.empty_like(x_c)
        with torch.cuda.device(device):
            stream = int(torch.cuda.current_stream(device).cuda_stream)
            fn = (
                _flux.cuda_delay_line_f64
                if x_c.dtype == torch.float64
                else _flux.cuda_delay_line_f32
            )
            fn(
                x_c.data_ptr(),
                output.data_ptr(),
                C,
                T,
                int(delay_samples),
                float(decay),
                float(mix),
                stream,
            )
        return output

    fn = (
        _flux.delay_line_forward_f64 if x_c.dtype == torch.float64 else _flux.delay_line_forward_f32
    )
    y_np = fn(_as_cpu_numpy(x_c), int(delay_samples), float(decay), float(mix))
    return torch.from_numpy(y_np)


@_delay_line_forward_op.register_fake
def _delay_line_forward_fake(
    x: Tensor,
    delay_samples: int,  # noqa: ARG001
    decay: float,  # noqa: ARG001
    mix: float,  # noqa: ARG001
) -> Tensor:
    return torch.empty_like(x)


@torch.library.custom_op("torchfx::compressor_forward", mutates_args=("state",))
def _compressor_forward_op(
    x: Tensor,
    state: Tensor,
    threshold_db: float,
    inv_ratio: float,
    knee_db: float,
    makeup_db: float,
    attack_coeff: float,
    release_coeff: float,
    rms_coeff: float,
    detector: int,
) -> Tensor:
    x_c = x.contiguous()
    C = x_c.size(0)
    T = x_c.size(1)
    if C == 0 or T == 0:
        return torch.empty_like(x_c)

    if x_c.is_cuda:  # pragma: no cover
        _require_cuda_driver()
        device = x_c.device
        state_was_contig = state.is_contiguous()
        state_c = state if state_was_contig else state.contiguous()
        output = torch.empty_like(x_c)
        with torch.cuda.device(device):
            stream = int(torch.cuda.current_stream(device).cuda_stream)
            fn = (
                _flux.cuda_compressor_f64
                if x_c.dtype == torch.float64
                else _flux.cuda_compressor_f32
            )
            fn(
                x_c.data_ptr(),
                output.data_ptr(),
                state_c.data_ptr(),
                C,
                T,
                float(threshold_db),
                float(inv_ratio),
                float(knee_db),
                float(makeup_db),
                float(attack_coeff),
                float(release_coeff),
                float(rms_coeff),
                int(detector),
                stream,
            )
        if not state_was_contig:
            state.copy_(state_c)
        return output

    fn = (
        _flux.compressor_forward_stateful_f64
        if x_c.dtype == torch.float64
        else _flux.compressor_forward_stateful_f32
    )
    y_np, st_np = fn(
        _as_cpu_numpy(x_c),
        float(threshold_db),
        float(inv_ratio),
        float(knee_db),
        float(makeup_db),
        float(attack_coeff),
        float(release_coeff),
        float(rms_coeff),
        int(detector),
        _as_cpu_numpy(state),
    )
    state.copy_(torch.from_numpy(st_np))
    return torch.from_numpy(y_np)


@_compressor_forward_op.register_fake
def _compressor_forward_fake(
    x: Tensor,
    state: Tensor,  # noqa: ARG001
    threshold_db: float,  # noqa: ARG001
    inv_ratio: float,  # noqa: ARG001
    knee_db: float,  # noqa: ARG001
    makeup_db: float,  # noqa: ARG001
    attack_coeff: float,  # noqa: ARG001
    release_coeff: float,  # noqa: ARG001
    rms_coeff: float,  # noqa: ARG001
    detector: int,  # noqa: ARG001
) -> Tensor:
    return torch.empty_like(x)


@torch.library.custom_op("torchfx::expander_forward", mutates_args=("state",))
def _expander_forward_op(
    x: Tensor,
    state: Tensor,
    threshold_db: float,
    slope: float,
    knee_db: float,
    floor_db: float,
    attack_coeff: float,
    release_coeff: float,
    rms_coeff: float,
    detector: int,
) -> Tensor:
    x_c = x.contiguous()
    C = x_c.size(0)
    T = x_c.size(1)
    if C == 0 or T == 0:
        return torch.empty_like(x_c)

    if x_c.is_cuda:  # pragma: no cover
        _require_cuda_driver()
        device = x_c.device
        state_was_contig = state.is_contiguous()
        state_c = state if state_was_contig else state.contiguous()
        output = torch.empty_like(x_c)
        with torch.cuda.device(device):
            stream = int(torch.cuda.current_stream(device).cuda_stream)
            fn = _flux.cuda_expander_f64 if x_c.dtype == torch.float64 else _flux.cuda_expander_f32
            fn(
                x_c.data_ptr(),
                output.data_ptr(),
                state_c.data_ptr(),
                C,
                T,
                float(threshold_db),
                float(slope),
                float(knee_db),
                float(floor_db),
                float(attack_coeff),
                float(release_coeff),
                float(rms_coeff),
                int(detector),
                stream,
            )
        if not state_was_contig:
            state.copy_(state_c)
        return output

    fn = (
        _flux.expander_forward_stateful_f64
        if x_c.dtype == torch.float64
        else _flux.expander_forward_stateful_f32
    )
    y_np, st_np = fn(
        _as_cpu_numpy(x_c),
        float(threshold_db),
        float(slope),
        float(knee_db),
        float(floor_db),
        float(attack_coeff),
        float(release_coeff),
        float(rms_coeff),
        int(detector),
        _as_cpu_numpy(state),
    )
    state.copy_(torch.from_numpy(st_np))
    return torch.from_numpy(y_np)


@_expander_forward_op.register_fake
def _expander_forward_fake(
    x: Tensor,
    state: Tensor,  # noqa: ARG001
    threshold_db: float,  # noqa: ARG001
    slope: float,  # noqa: ARG001
    knee_db: float,  # noqa: ARG001
    floor_db: float,  # noqa: ARG001
    attack_coeff: float,  # noqa: ARG001
    release_coeff: float,  # noqa: ARG001
    rms_coeff: float,  # noqa: ARG001
    detector: int,  # noqa: ARG001
) -> Tensor:
    return torch.empty_like(x)


@torch.library.custom_op("torchfx::limiter_forward", mutates_args=("state",))
def _limiter_forward_op(
    x: Tensor,
    peak_env: Tensor | None,
    state: Tensor,
    threshold_lin: float,
    attack_coeff: float,
    release_coeff: float,
    lookahead_samples: int,
) -> Tensor:
    x_c = x.contiguous()
    C = x_c.size(0)
    T = x_c.size(1)
    if C == 0 or T == 0:
        return torch.empty_like(x_c)

    if x_c.is_cuda:  # pragma: no cover
        _require_cuda_driver()
        if peak_env is None:
            raise ValueError("peak_env must be provided for CUDA limiter_forward")
        device = x_c.device
        peak_c = peak_env.contiguous()
        state_was_contig = state.is_contiguous()
        state_c = state if state_was_contig else state.contiguous()
        output = torch.empty_like(x_c)
        with torch.cuda.device(device):
            stream = int(torch.cuda.current_stream(device).cuda_stream)
            fn = _flux.cuda_limiter_f64 if x_c.dtype == torch.float64 else _flux.cuda_limiter_f32
            fn(
                x_c.data_ptr(),
                peak_c.data_ptr(),
                output.data_ptr(),
                state_c.data_ptr(),
                C,
                T,
                float(threshold_lin),
                float(attack_coeff),
                float(release_coeff),
                stream,
            )
        if not state_was_contig:
            state.copy_(state_c)
        return output

    fn = (
        _flux.limiter_forward_stateful_f64
        if x_c.dtype == torch.float64
        else _flux.limiter_forward_stateful_f32
    )
    y_np, st_np = fn(
        _as_cpu_numpy(x_c),
        None if peak_env is None else _as_cpu_numpy(peak_env),
        float(threshold_lin),
        float(attack_coeff),
        float(release_coeff),
        _as_cpu_numpy(state),
        int(lookahead_samples),
    )
    state.copy_(torch.from_numpy(st_np))
    return torch.from_numpy(y_np)


@_limiter_forward_op.register_fake
def _limiter_forward_fake(
    x: Tensor,
    peak_env: Tensor | None,  # noqa: ARG001
    state: Tensor,  # noqa: ARG001
    threshold_lin: float,  # noqa: ARG001
    attack_coeff: float,  # noqa: ARG001
    release_coeff: float,  # noqa: ARG001
    lookahead_samples: int,  # noqa: ARG001
) -> Tensor:
    return torch.empty_like(x)


@torch.library.custom_op("torchfx::reverb_forward", mutates_args=("scratch", "fstore", "idx"))
def _reverb_forward_op(
    x: Tensor,
    scratch: Tensor,
    fstore: Tensor,
    idx: Tensor,
    fs: int,
    feedback: float,
    damp: float,
    input_gain: float,
    allpass_fb: float,
    wet: float,
    dry: float,
) -> Tensor:
    x_c = x.contiguous()
    C = x_c.size(0)
    T = x_c.size(1)
    if C == 0 or T == 0:
        return torch.empty_like(x_c)

    if x_c.is_cuda:  # pragma: no cover
        _require_cuda_driver()
        device = x_c.device
        sc_contig = scratch.is_contiguous()
        fs_contig = fstore.is_contiguous()
        ix_contig = idx.is_contiguous()
        sc_c = scratch if sc_contig else scratch.contiguous()
        fs_c = fstore if fs_contig else fstore.contiguous()
        ix_c = idx if ix_contig else idx.contiguous()
        output = torch.empty_like(x_c)
        with torch.cuda.device(device):
            stream = int(torch.cuda.current_stream(device).cuda_stream)
            fn = _flux.cuda_reverb_f64 if x_c.dtype == torch.float64 else _flux.cuda_reverb_f32
            fn(
                x_c.data_ptr(),
                output.data_ptr(),
                sc_c.data_ptr(),
                fs_c.data_ptr(),
                ix_c.data_ptr(),
                C,
                T,
                int(fs),
                float(feedback),
                float(damp),
                float(input_gain),
                float(allpass_fb),
                float(wet),
                float(dry),
                stream,
            )
        if not sc_contig:
            scratch.copy_(sc_c)
        if not fs_contig:
            fstore.copy_(fs_c)
        if not ix_contig:
            idx.copy_(ix_c)
        return output

    fn = (
        _flux.reverb_forward_stateful_f64
        if x_c.dtype == torch.float64
        else _flux.reverb_forward_stateful_f32
    )
    y_np, sc_np, fs_np, ix_np = fn(
        _as_cpu_numpy(x_c),
        int(fs),
        float(feedback),
        float(damp),
        float(input_gain),
        float(allpass_fb),
        float(wet),
        float(dry),
        _as_cpu_numpy(scratch),
        _as_cpu_numpy(fstore),
        _as_cpu_numpy(idx),
    )
    scratch.copy_(torch.from_numpy(sc_np))
    fstore.copy_(torch.from_numpy(fs_np))
    idx.copy_(torch.from_numpy(ix_np))
    return torch.from_numpy(y_np)


@_reverb_forward_op.register_fake
def _reverb_forward_fake(
    x: Tensor,
    scratch: Tensor,  # noqa: ARG001
    fstore: Tensor,  # noqa: ARG001
    idx: Tensor,  # noqa: ARG001
    fs: int,  # noqa: ARG001
    feedback: float,  # noqa: ARG001
    damp: float,  # noqa: ARG001
    input_gain: float,  # noqa: ARG001
    allpass_fb: float,  # noqa: ARG001
    wet: float,  # noqa: ARG001
    dry: float,  # noqa: ARG001
) -> Tensor:
    return torch.empty_like(x)


# ---------------------------------------------------------------------------
# Public dispatch functions (shape/dtype/state normalization + custom_op call)
# ---------------------------------------------------------------------------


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

    b_cpu = b.detach().to(device="cpu", dtype=torch.float64)
    if a1_f64 is None or a2_f64 is None:
        a_cpu = a.detach().to(device="cpu", dtype=torch.float64)
        a_tail = torch.cat([torch.ones(1, dtype=torch.float64), a_cpu[1:3]])
    else:
        a_tail = torch.tensor([1.0, float(a1_f64), float(a2_f64)], dtype=torch.float64)
    sos_cpu = torch.cat([b_cpu, a_tail]).unsqueeze(0).contiguous()
    sos_dev = sos_cpu.to(device=device, dtype=dtype) if x_native.is_cuda else sos_cpu

    st = (
        torch.zeros((C, 2), device=device, dtype=dtype)
        if state is None
        else (
            state
            if (state.device == device and state.dtype == dtype)
            else state.to(device=device, dtype=dtype)
        )
    )
    if threshold is None:
        threshold = _default_threshold(dtype)

    y_native = cast(
        Tensor, _sos_forward_op(x_native, sos_dev, sos_cpu, st.unsqueeze(0), int(threshold))
    )
    return _restore_shape(y_native, orig_shape, orig_dtype), st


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
    K = sos.size(0)
    device = x_native.device

    st = (
        torch.zeros((K, C, 2), device=device, dtype=dtype)
        if state is None
        else (
            state
            if (state.device == device and state.dtype == dtype)
            else state.to(device=device, dtype=dtype)
        )
    )
    sos_device = (
        sos if (sos.device == device and sos.dtype == dtype) else sos.to(device=device, dtype=dtype)
    )
    if sos_cpu is None:
        sos_cpu_f64 = (
            sos.detach().to(device="cpu", dtype=torch.float64)
            if sos.is_cuda
            else sos_device.detach()
        )
    elif sos_cpu.device.type != "cpu":
        sos_cpu_f64 = sos_cpu.detach().to(device="cpu", dtype=torch.float64)
    else:
        sos_cpu_f64 = sos_cpu

    if threshold is None:
        threshold = _default_threshold(dtype)

    y_native = cast(Tensor, _sos_forward_op(x_native, sos_device, sos_cpu_f64, st, int(threshold)))
    return _restore_shape(y_native, orig_shape, orig_dtype), st


def delay_line_forward(
    x: Tensor,
    delay_samples: int,
    decay: float,
    mix: float,
) -> Tensor:
    """Dispatch delay line to native kernel (Fluxion CPU or CUDA)."""
    if delay_samples < 0:
        raise ValueError(f"delay_samples must be non-negative, got {delay_samples}.")
    x_native, orig_shape, orig_dtype, _ = _normalize_2d(x)
    result_native = cast(
        Tensor, _delay_line_forward_op(x_native, int(delay_samples), float(decay), float(mix))
    )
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
    """Dispatch the compressor to the native kernel (Fluxion CPU or CUDA)."""
    x_native, orig_shape, orig_dtype, dtype = _normalize_2d(x)
    st = _cached_state(state, "detector", x_native)
    if st is None:
        st = torch.zeros((x_native.size(0), 3), device=x_native.device, dtype=dtype)

    result_native = cast(
        Tensor,
        _compressor_forward_op(
            x_native,
            st,
            float(threshold_db),
            float(inv_ratio),
            float(knee_db),
            float(makeup_db),
            float(attack_coeff),
            float(release_coeff),
            float(rms_coeff),
            int(detector),
        ),
    )
    if state is not None:
        state["detector"] = st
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
    if st is None:
        st = torch.zeros((x_native.size(0), 3), device=x_native.device, dtype=dtype)

    result_native = cast(
        Tensor,
        _expander_forward_op(
            x_native,
            st,
            float(threshold_db),
            float(slope),
            float(knee_db),
            float(floor_db),
            float(attack_coeff),
            float(release_coeff),
            float(rms_coeff),
            int(detector),
        ),
    )
    if state is not None:
        state["detector"] = st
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

    if st is None:
        st = torch.ones((x_native.size(0), 1), dtype=dtype, device=x_native.device)

    if x_native.size(1) == 0 or x_native.size(0) == 0:
        if state is not None:
            state["gain"] = st
        return _restore_shape(torch.empty_like(x_native), orig_shape, orig_dtype)

    peak_env: Tensor | None = None
    if x_native.is_cuda:  # pragma: no cover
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

    result_native = cast(
        Tensor,
        _limiter_forward_op(
            x_native,
            peak_env,
            st,
            float(threshold_lin),
            float(attack_coeff),
            float(release_coeff),
            lookahead,
        ),
    )
    if state is not None:
        state["gain"] = st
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
    if fs <= 0:
        raise ValueError(f"Sample rate (fs) must be positive, got {fs}.")
    x_native, orig_shape, orig_dtype, dtype = _normalize_2d(x)
    C = x_native.size(0)
    device = x_native.device

    scratch = _cached_state(state, "scratch", x_native)
    fstore = _cached_state(state, "fstore", x_native)
    idx = _cached_state(state, "idx", x_native, expected_dtype=torch.int32)
    same_fs = state is not None and state.get("_fs_marker") == int(fs)
    if scratch is None or fstore is None or idx is None or not same_fs:
        scratch_len = _reverb_scratch_len(int(fs))
        scratch = torch.zeros((C, scratch_len), device=device, dtype=dtype)
        fstore = torch.zeros((C, _REVERB_NUM_COMBS), device=device, dtype=dtype)
        idx = torch.zeros((C, _REVERB_NUM_IDX), device=device, dtype=torch.int32)

    result_native = cast(
        Tensor,
        _reverb_forward_op(
            x_native,
            scratch,
            fstore,
            idx,
            int(fs),
            float(feedback),
            float(damp),
            float(input_gain),
            float(allpass_fb),
            float(wet),
            float(dry),
        ),
    )

    if state is not None:
        state["scratch"] = scratch
        state["fstore"] = fstore
        state["idx"] = idx
        state["_fs_marker"] = int(fs)
    return _restore_shape(result_native, orig_shape, orig_dtype)
