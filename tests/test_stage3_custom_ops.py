"""Stage 3B + 3C tests: ``torch.library.custom_op``, ``torch.compile``, ``torch.export``,
and zero-``torchfx_ext`` CUDA Driver API dispatch via ``fluxion-dsp``.
"""

from __future__ import annotations

import importlib.util

import pytest
import torch

import torchfx
from torchfx import _ops
from torchfx.effect import Compressor, Expander, Limiter, Reverb
from torchfx.filter import HiButterworth, LoButterworth
from torchfx.filter.fused import FusedSOSCascade


class TestCustomOpRegistration:
    def test_all_custom_ops_registered(self) -> None:
        for name in (
            "sos_forward",
            "delay_line_forward",
            "compressor_forward",
            "expander_forward",
            "limiter_forward",
            "reverb_forward",
        ):
            assert hasattr(torch.ops.torchfx, name), f"Missing custom op torchfx::{name}"

    def test_no_compiled_torchfx_ext_module(self) -> None:
        assert importlib.util.find_spec("torchfx.torchfx_ext") is None


class TestTorchCompileCPU:
    def test_compile_sos_custom_op_fullgraph(self) -> None:
        filt = LoButterworth(1000, order=4, fs=48000)
        filt.compute_coefficients()
        assert filt._sos is not None
        sos = filt._sos.to(dtype=torch.float32)
        sos_cpu = filt._sos

        def fn(x: torch.Tensor, st: torch.Tensor) -> torch.Tensor:
            return torch.ops.torchfx.sos_forward(x, sos, sos_cpu, st, 2048)

        compiled = torch.compile(fn, backend="aot_eager", fullgraph=True)
        x = torch.randn(2, 256, dtype=torch.float32)
        st_eager = torch.zeros(sos.size(0), 2, 2, dtype=torch.float32)
        st_comp = st_eager.clone()

        y_eager = fn(x, st_eager)
        y_comp = compiled(x, st_comp)
        torch.testing.assert_close(y_comp, y_eager)
        torch.testing.assert_close(st_comp, st_eager)

    def test_compile_delay_custom_op_fullgraph(self) -> None:
        def fn(x: torch.Tensor) -> torch.Tensor:
            return torch.ops.torchfx.delay_line_forward(x, 32, 0.5, 0.7)

        compiled = torch.compile(fn, backend="aot_eager", fullgraph=True)
        x = torch.randn(2, 256, dtype=torch.float32)
        torch.testing.assert_close(compiled(x), fn(x))

    def test_compile_dynamics_and_reverb_custom_ops_fullgraph(self) -> None:
        x = torch.randn(2, 256, dtype=torch.float32)

        def comp_fn(inp: torch.Tensor, st: torch.Tensor) -> torch.Tensor:
            return torch.ops.torchfx.compressor_forward(
                inp, st, -18.0, 0.25, 6.0, 0.0, 0.9, 0.99, 0.99, 0
            )

        st1 = torch.zeros(2, 3, dtype=torch.float32)
        st2 = st1.clone()
        torch.testing.assert_close(
            torch.compile(comp_fn, backend="aot_eager", fullgraph=True)(x, st2),
            comp_fn(x, st1),
        )

        def exp_fn(inp: torch.Tensor, st: torch.Tensor) -> torch.Tensor:
            return torch.ops.torchfx.expander_forward(
                inp, st, -30.0, 2.0, 4.0, -60.0, 0.9, 0.99, 0.99, 1
            )

        st1 = torch.zeros(2, 3, dtype=torch.float32)
        st2 = st1.clone()
        torch.testing.assert_close(
            torch.compile(exp_fn, backend="aot_eager", fullgraph=True)(x, st2),
            exp_fn(x, st1),
        )

        def lim_fn(inp: torch.Tensor, st: torch.Tensor) -> torch.Tensor:
            return torch.ops.torchfx.limiter_forward(inp, None, st, 0.5, 0.9, 0.99, 8)

        st1 = torch.ones(2, 1, dtype=torch.float32)
        st2 = st1.clone()
        torch.testing.assert_close(
            torch.compile(lim_fn, backend="aot_eager", fullgraph=True)(x, st2),
            lim_fn(x, st1),
        )

        scratch_len = _ops._reverb_scratch_len(48000)

        def rev_fn(
            inp: torch.Tensor, sc: torch.Tensor, fstore: torch.Tensor, idx: torch.Tensor
        ) -> torch.Tensor:
            return torch.ops.torchfx.reverb_forward(
                inp, sc, fstore, idx, 48000, 0.84, 0.2, 0.015, 0.5, 0.3, 0.7
            )

        sc1 = torch.zeros(2, scratch_len, dtype=torch.float32)
        fs1 = torch.zeros(2, 8, dtype=torch.float32)
        ix1 = torch.zeros(2, 12, dtype=torch.int32)
        sc2, fs2, ix2 = sc1.clone(), fs1.clone(), ix1.clone()
        torch.testing.assert_close(
            torch.compile(rev_fn, backend="aot_eager", fullgraph=True)(x, sc2, fs2, ix2),
            rev_fn(x, sc1, fs1, ix1),
        )


class TestTorchExportCPU:
    def test_export_sos_and_delay_module(self) -> None:
        filt = LoButterworth(1000, order=4, fs=48000)
        filt.compute_coefficients()
        assert filt._sos is not None

        class ExportableChain(torch.nn.Module):
            def __init__(self, sos_f64: torch.Tensor) -> None:
                super().__init__()
                self.register_buffer("sos", sos_f64.to(dtype=torch.float32))
                self.register_buffer("sos_cpu", sos_f64.clone())
                self.register_buffer("state", torch.zeros(sos_f64.size(0), 2, 2))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                y = torch.ops.torchfx.sos_forward(x, self.sos, self.sos_cpu, self.state, 2048)
                return torch.ops.torchfx.delay_line_forward(y, 16, 0.4, 0.5)

        mod = ExportableChain(filt._sos)
        x = torch.randn(2, 128, dtype=torch.float32)
        ep = torch.export.export(mod, (x,))
        mod_ref = ExportableChain(filt._sos)
        torch.testing.assert_close(ep.module()(x), mod_ref(x))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
class TestStage3CUDA:
    def test_cuda_driver_backend_active_without_torchfx_ext(self) -> None:
        assert torchfx.is_native_available() is True
        assert torchfx.is_cuda_extension_available() is True
        assert importlib.util.find_spec("torchfx.torchfx_ext") is None

    @pytest.mark.parametrize("chunk", [1024, 4096])
    def test_cuda_graph_seq_and_parallel_scan(self, chunk: int) -> None:
        from torchfx.realtime.cuda_graph import CudaGraphRunner

        fs = 48000
        g = torch.Generator().manual_seed(chunk)
        warm = torch.randn(2, chunk, generator=g, dtype=torch.float32).cuda()
        chunks = [torch.randn(2, chunk, generator=g, dtype=torch.float32).cuda() for _ in range(4)]

        def make_mod() -> FusedSOSCascade:
            return FusedSOSCascade(
                HiButterworth(80, order=2, fs=fs),
                LoButterworth(6000, order=4, fs=fs),
            )

        eager = make_mod()
        for _ in range(3):
            eager(warm.clone())
        eager_out = [eager(c.clone()) for c in chunks]

        graphed = make_mod()
        runner = CudaGraphRunner(graphed, warm.clone(), warmup=3)
        graphed_out = [runner.run(c).clone() for c in chunks]

        for e, go in zip(eager_out, graphed_out, strict=True):
            torch.testing.assert_close(go, e, rtol=1e-3, atol=3e-4)

    def test_cuda_graph_dynamics_and_reverb(self) -> None:
        from torchfx.realtime.cuda_graph import CudaGraphRunner

        fs = 48000
        g = torch.Generator().manual_seed(7)
        warm = torch.randn(2, 512, generator=g, dtype=torch.float32).cuda()
        chunks = [torch.randn(2, 512, generator=g, dtype=torch.float32).cuda() for _ in range(3)]

        for factory in (
            lambda: Compressor(threshold=-18.0, ratio=4.0, fs=fs),
            lambda: Expander(threshold=-25.0, ratio=2.0, fs=fs),
            lambda: Limiter(threshold=-6.0, fs=fs),
            lambda: Reverb(room_size=0.5, damping=0.4, mix=0.3, fs=fs),
        ):
            eager = factory()
            for _ in range(3):
                eager(warm.clone())
            eager_out = [eager(c.clone()) for c in chunks]

            graphed = factory()
            runner = CudaGraphRunner(graphed, warm.clone(), warmup=3)
            graphed_out = [runner.run(c).clone() for c in chunks]

            for e, go in zip(eager_out, graphed_out, strict=True):
                torch.testing.assert_close(go, e, rtol=1e-4, atol=1e-4)

    def test_compile_cuda_sos_fullgraph(self) -> None:
        filt = LoButterworth(1000, order=4, fs=48000)
        filt.compute_coefficients()
        assert filt._sos is not None
        sos_cpu = filt._sos
        sos_cuda = sos_cpu.to(device="cuda", dtype=torch.float32)

        def fn(x: torch.Tensor, st: torch.Tensor) -> torch.Tensor:
            return torch.ops.torchfx.sos_forward(x, sos_cuda, sos_cpu, st, 2048)

        compiled = torch.compile(fn, backend="aot_eager", fullgraph=True)
        x = torch.randn(2, 4096, device="cuda", dtype=torch.float32)
        st1 = torch.zeros(sos_cuda.size(0), 2, 2, device="cuda", dtype=torch.float32)
        st2 = st1.clone()
        torch.testing.assert_close(compiled(x, st2), fn(x, st1))
        torch.testing.assert_close(st2, st1)
