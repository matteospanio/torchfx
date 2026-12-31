"""CUDA Graph capture for fixed-shape streaming filter chains (Roadmap Epic C1).

When a stateful SOS cascade is streamed over fixed-size chunks (e.g. a GPU
``StreamProcessor``), every chunk issues the *same* sequence of CUDA kernels — a
``K``-section cascade is ~``4*K`` launches per chunk. For short chunks that launch
overhead dominates: the parallel scan measures ~135 us of pure launch/dispatch
overhead on an RTX 3070 regardless of chunk length. Capturing the per-chunk forward
into a :class:`torch.cuda.CUDAGraph` once and replaying it collapses that to a single
graph launch.

This works because the native SOS kernel updates its DF1 state *in place*
(``sos_forward_cuda``), so the captured graph carries streaming state across replays
through stable buffer addresses — no per-chunk re-issue, no per-chunk allocation.

Example
-------
>>> import torch
>>> from torchfx.filter import HiButterworth, LoButterworth
>>> from torchfx.filter.fused import FusedSOSCascade
>>> from torchfx.realtime.cuda_graph import CudaGraphRunner
>>> chain = FusedSOSCascade(
...     HiButterworth(80, order=2, fs=48000), LoButterworth(8000, order=4, fs=48000)
... )
>>> example = torch.randn(2, 1024, device="cuda")           # doctest: +SKIP
>>> runner = CudaGraphRunner(chain, example)                # doctest: +SKIP
>>> for chunk in chunks:                                    # doctest: +SKIP
...     y = runner.run(chunk).clone()

"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    import torch.nn as nn


class CudaGraphRunner:
    """Capture a fixed-shape GPU forward into a CUDA graph and replay it.

    Parameters
    ----------
    module : nn.Module
        A GPU filter/cascade whose ``forward`` updates its state in place (the
        native SOS path does). The captured graph reuses the module's state
        buffers, so streaming continuity is preserved across :meth:`run` calls.
    example : Tensor
        A representative input chunk on CUDA. Its shape, dtype, and device fix the
        graph; every :meth:`run` input must match.
    warmup : int, default 3
        Eager iterations on a side stream before capture, so coefficient caches and
        scratch allocations are established (required for stable capture).

    Notes
    -----
    The captured filter must have static coefficients — the SOS taps are baked into
    the graph at capture time. Call :meth:`reset_state` to restart streaming from a
    zero state (e.g. between files). The returned tensor from :meth:`run` is the
    module's *shared* output buffer; clone it before the next :meth:`run`.

    """

    def __init__(self, module: nn.Module, example: torch.Tensor, warmup: int = 3) -> None:
        if not example.is_cuda:
            raise ValueError("CudaGraphRunner requires a CUDA example input.")
        if warmup < 1:
            raise ValueError("warmup must be >= 1 so allocations exist before capture.")

        self.module = module
        self._static_in = example.clone()
        self._closed = False

        # Warm up on a side stream on the example's device so coefficient caches,
        # state buffers, and scratch are allocated before capture records anything.
        with torch.cuda.device(example.device), torch.no_grad():
            side = torch.cuda.Stream(device=example.device)  # type: ignore[no-untyped-call]
            side.wait_stream(torch.cuda.current_stream(example.device))
            with torch.cuda.stream(side):
                warm_out = self.module(self._static_in)
                for _ in range(warmup - 1):
                    warm_out = self.module(self._static_in)
            torch.cuda.current_stream(example.device).wait_stream(side)

            # Copy output into a persistent buffer *inside* the captured region so
            # each replay's result lands in a stable tensor we own.
            self._static_out = torch.empty_like(warm_out)
            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph):
                out = self.module(self._static_in)
                self._static_out.copy_(out)

    def __enter__(self) -> CudaGraphRunner:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: object,
    ) -> None:
        self.close()

    def close(self) -> None:
        """Release the captured CUDA graph resources."""
        if not self._closed:
            self._closed = True
            self._graph.reset()

    def reset_state(self) -> None:
        """Zero all captured streaming state tensors in place to restart a new stream.

        Does not call ``module.reset_state()`` — that may drop coefficients or
        rebind the state buffers the graph was captured against; instead every
        existing state tensor across ``module.modules()`` is zeroed in place.

        """
        for mod in self.module.modules():
            for name in ("_state", "_state_x", "_state_y"):
                buf = getattr(mod, name, None)
                if isinstance(buf, torch.Tensor):
                    buf.zero_()
            stream_state = getattr(mod, "_stream_state", None)
            if isinstance(stream_state, dict):
                for val in stream_state.values():
                    if isinstance(val, torch.Tensor):
                        val.zero_()

    def run(self, chunk: torch.Tensor) -> torch.Tensor:
        """Process one fixed-shape chunk via graph replay.

        Returns the module's shared output buffer (clone it before the next call).

        """
        if self._closed:
            raise RuntimeError("CudaGraphRunner has been closed.")
        if chunk.shape != self._static_in.shape:
            raise ValueError(
                f"chunk shape {tuple(chunk.shape)} does not match captured shape "
                f"{tuple(self._static_in.shape)}"
            )
        if chunk.dtype != self._static_in.dtype:
            raise ValueError(
                f"chunk dtype {chunk.dtype} does not match captured dtype {self._static_in.dtype}"
            )
        if chunk.device != self._static_in.device:
            raise ValueError(
                f"chunk device {chunk.device} does not match captured device "
                f"{self._static_in.device}"
            )
        self._static_in.copy_(chunk)
        self._graph.replay()
        return self._static_out
