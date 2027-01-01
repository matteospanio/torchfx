"""Differentiable SOS cascade: a hand-derived VJP over the native biquad kernel.

The deterministic filters run under ``@torch.no_grad()`` for speed. To train filter
coefficients (DDSP) we need gradients, but naively unrolling the IIR recursion under
autograd is ~30x slower and memory-heavy. Instead we wrap a *single* biquad in a
``torch.autograd.Function`` whose backward is the analytic adjoint — reusing the same
fast native forward kernel — and let autograd compose a cascade from K of them.

Backward (adjoint method). For ``y[n] = b0 x[n] + b1 x[n-1] + b2 x[n-2]
- a1 y[n-1] - a2 y[n-2]`` (a0 normalised to 1, so the kernel ignores ``a[0]``):

* costate ``mu`` solves the time-reversed all-pole recursion driven by ``grad_y``,
  i.e. ``mu = flip(allpole(a; flip(grad_y)))`` — one native call with ``b = [1,0,0]``;
* ``grad_x = flip(fir(b; flip(mu)))`` — one native call with ``a = [1,0,0]``;
* ``grad_b[j] = sum_n mu[n] x[n-j]``  (j = 0,1,2);
* ``grad_a = [0, -sum_n mu[n] y[n-1], -sum_n mu[n] y[n-2]]``  (a0 has no effect).

See PROJECT.md §13: RBJ cookbook, torchlpc, and "Differentiable All-Pole Filters".
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from torchfx._ops import biquad_forward


class BiquadFunction(torch.autograd.Function):
    """Differentiable single biquad: native forward, hand-derived analytic backward.

    ``apply(x, b, a)`` filters ``x`` (``[..., T]``) by the biquad with numerator
    ``b = [b0, b1, b2]`` and denominator ``a = [a0, a1, a2]`` (``a0`` ignored, as in
    the native kernel). Gradients flow to ``x``, ``b`` and ``a[1:]``.
    """

    @staticmethod
    def forward(ctx: Any, x: Tensor, b: Tensor, a: Tensor) -> Tensor:
        # The native kernel wants 2D [C, T]; flatten any leading dims ([B, C, T] etc.)
        # to [N, T] and restore the shape on the way out — same convention as the other
        # dispatchers in torchfx._ops.
        x2 = x.reshape(-1, x.shape[-1])
        with torch.no_grad():
            y2, _ = biquad_forward(x2, b, a, None)
        ctx.save_for_backward(x2, y2, b, a)
        ctx.x_shape = x.shape
        return y2.reshape(x.shape)

    @staticmethod
    def backward(ctx: Any, grad_y: Tensor) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
        need_x, need_b, need_a = ctx.needs_input_grad
        if not (need_x or need_b or need_a):
            return None, None, None

        x2, y2, b, a = ctx.saved_tensors
        gy2 = grad_y.reshape(-1, grad_y.shape[-1])
        T = gy2.shape[-1]
        ones = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64, device="cpu")
        with torch.no_grad():
            mu, _ = biquad_forward(gy2.flip(-1), ones, a, None)  # all-pole adjoint
            mu = mu.flip(-1)

        grad_x: Tensor | None = None
        if need_x:
            # Anti-causal 3-tap FIR adjoint directly on mu (avoids 2 flips + native call):
            # grad_x[n] = b0 * mu[n] + b1 * mu[n+1] + b2 * mu[n+2]
            b_x = b.to(dtype=mu.dtype, device=mu.device)
            gx = mu * b_x[0]
            if T > 1:
                gx[..., :-1].add_(mu[..., 1:] * b_x[1])
            if T > 2:
                gx[..., :-2].add_(mu[..., 2:] * b_x[2])
            grad_x = gx.reshape(ctx.x_shape).to(x2.dtype)

        grad_b: Tensor | None = None
        if need_b:
            zero_b = torch.zeros((), dtype=b.dtype, device=b.device)
            gb0 = (mu * x2).sum().to(dtype=b.dtype, device=b.device)
            gb1 = (
                (mu[..., 1:] * x2[..., :-1]).sum().to(dtype=b.dtype, device=b.device)
                if T > 1
                else zero_b
            )
            gb2 = (
                (mu[..., 2:] * x2[..., :-2]).sum().to(dtype=b.dtype, device=b.device)
                if T > 2
                else zero_b
            )
            grad_b = torch.stack([gb0, gb1, gb2])

        grad_a: Tensor | None = None
        if need_a:
            zero_a = torch.zeros((), dtype=a.dtype, device=a.device)
            ga1 = (
                -(mu[..., 1:] * y2[..., :-1]).sum().to(dtype=a.dtype, device=a.device)
                if T > 1
                else zero_a
            )
            ga2 = (
                -(mu[..., 2:] * y2[..., :-2]).sum().to(dtype=a.dtype, device=a.device)
                if T > 2
                else zero_a
            )
            grad_a = torch.stack([zero_a, ga1, ga2])

        return grad_x, grad_b, grad_a


def differentiable_sos_cascade(x: Tensor, sos: Tensor) -> Tensor:
    """Filter ``x`` through a ``[K, 6]`` SOS cascade, differentiably.

    Each section is a :class:`BiquadFunction`; autograd chains their per-section VJPs
    into the full cascade gradient, w.r.t. both ``x`` and the coefficients in ``sos``.

    Parameters
    ----------
    x : Tensor
        Input of shape ``[..., T]`` (e.g. ``[C, T]`` or ``[B, C, T]``).
    sos : Tensor
        Second-order sections, shape ``[K, 6]`` (``[b0, b1, b2, a0, a1, a2]`` rows).

    Returns
    -------
    Tensor
        Filtered signal, same shape as ``x``.

    Examples
    --------
    >>> import torch
    >>> from torchfx.ddsp import differentiable_sos_cascade
    >>> sos = torch.tensor([[0.5, 0.5, 0.0, 1.0, 0.0, 0.0]], requires_grad=True)
    >>> x = torch.randn(1, 64, dtype=torch.float64, requires_grad=True)
    >>> y = differentiable_sos_cascade(x, sos.double())
    >>> y.sum().backward()

    """
    y = x
    for k in range(sos.shape[0]):
        y = BiquadFunction.apply(y, sos[k, :3], sos[k, 3:])  # type: ignore[no-untyped-call]
    return y
