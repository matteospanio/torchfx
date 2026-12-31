"""Regression tests for Stage 1A fixes across DSP, DDSP, realtime, and CLI."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import soundfile as sf
import torch
from typer.testing import CliRunner

import torchfx as fx
from torchfx._config import apply_fs
from torchfx.cli.app import app
from torchfx.cli.commands.compile import load_compiled, save_compiled
from torchfx.cli.commands.preset import _preset_path
from torchfx.cli.parsing import parse_pipeline
from torchfx.ddsp import LearnableLowpass, multires_stft_loss
from torchfx.effect import (
    Compressor,
    Delay,
    Expander,
    Gain,
    Limiter,
    PingPongDelayStrategy,
)
from torchfx.filter import DesignableFIR, LoButterworth, SOSFilter
from torchfx.realtime import StreamConfig, StreamProcessor, TensorRingBuffer


def test_designable_fir_no_redundant_redesign_and_freeze() -> None:
    fir = DesignableFIR(cutoff=2000.0, num_taps=65, fs=48000, conv_mode="auto")
    x = torch.randn(2, 1024)
    calls = 0
    orig = fir.compute_coefficients

    def spy() -> None:
        nonlocal calls
        calls += 1
        orig()

    fir.compute_coefficients = spy  # type: ignore[method-assign]
    _ = fir(x)
    _ = fir(x)
    assert calls == 0

    fir.cutoff = 4000.0
    _ = fir(x)
    assert calls == 1

    fir.freeze()
    fir.cutoff = 6000.0
    _ = fir(x)
    assert calls == 1


def test_dynamics_param_mutation_refreshes_coeffs() -> None:
    x = torch.randn(1, 2048)
    comp = Compressor(threshold=-20.0, ratio=2.0, fs=48000)
    _ = comp(x)
    old_inv_ratio = comp._inv_ratio
    comp.ratio = 8.0
    _ = comp(x)
    assert comp._inv_ratio == pytest.approx(1.0 / 8.0)
    assert comp._inv_ratio != old_inv_ratio

    exp = Expander(threshold=-30.0, ratio=2.0, floor=-40.0, fs=48000)
    _ = exp(x)
    exp.ratio = 4.0
    exp.floor = -60.0
    _ = exp(x)
    assert exp._slope == pytest.approx(3.0)
    assert exp._floor_db == pytest.approx(-60.0)

    lim = Limiter(threshold=-6.0, lookahead=0.002, release=0.05, fs=48000)
    _ = lim(x)
    lim.threshold = -12.0
    _ = lim(x)
    assert lim._thr_lin == pytest.approx(10.0 ** (-12.0 / 20.0))


def test_gain_power_zero_no_domain_error() -> None:
    g = Gain(0.0, gain_type="power")
    x = torch.ones(2, 64)
    assert torch.all(g(x) == 0.0)
    assert g._linear_gain() == 0.0


def test_batch_process_rejects_pingpong_delay() -> None:
    waves = [fx.Wave(torch.randn(2, 512), 48000) for _ in range(2)]
    delay = Delay(delay_samples=64, strategy=PingPongDelayStrategy())
    with pytest.raises(ValueError, match="PingPongDelayStrategy"):
        fx.batch_process(waves, delay)


def test_sos_filter_rejects_fs_mismatch() -> None:
    sos = torch.tensor([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]], dtype=torch.float64)
    filt = SOSFilter(sos, fs=48000)
    with pytest.raises(ValueError, match="SOSFilter"):
        apply_fs(filt, 44100)


def test_ddsp_3d_stft_loss_and_cutoff_clamping() -> None:
    x = torch.randn(2, 2, 4096)
    y = torch.randn(2, 2, 4096)
    loss = multires_stft_loss(x, y)
    assert loss.ndim == 0 and torch.isfinite(loss)

    lp = LearnableLowpass(cutoff=1000.0, fs=48000)
    with torch.no_grad():
        lp._log_cutoff.fill_(20.0)  # exp(20) >> Nyquist
    out = lp(torch.randn(1, 512))
    assert torch.isfinite(out).all()


def test_stream_processor_overlap_no_duplicate_tail_and_stateful_guard(tmp_path: Path) -> None:
    in_path = tmp_path / "in.wav"
    out_path = tmp_path / "out.wav"
    data = np.linspace(-0.5, 0.5, 2500, dtype=np.float32)[:, None]
    sf.write(str(in_path), data, 48000)

    proc = StreamProcessor(effects=[Gain(1.0)], chunk_size=1000, overlap=200)
    proc.process_file(in_path, out_path)
    out, _ = sf.read(str(out_path), dtype="float32", always_2d=True)
    assert out.shape == data.shape

    with pytest.raises(ValueError, match="overlap > 0"):
        StreamProcessor(effects=[LoButterworth(1000, order=2)], chunk_size=1000, overlap=100)


def test_ring_buffer_read_into_and_validation() -> None:
    buf = TensorRingBuffer(capacity=100, channels=2)
    assert buf.capacity == 128  # power of 2 via bit-length
    src = torch.arange(200, dtype=torch.float32).reshape(2, 100)
    assert buf.write(src) == 100
    dst = torch.empty(2, 40)
    assert buf.peek_into(dst) == 40
    torch.testing.assert_close(dst, src[:, :40])
    assert buf.available_read == 100
    assert buf.read_into(dst) == 40
    assert buf.available_read == 60

    with pytest.raises(ValueError):
        buf.write(torch.zeros(2, 2, 10))
    with pytest.raises(ValueError):
        buf.read(-1)


def test_sounddevice_keyword_status_and_short_frames() -> None:
    from torchfx.realtime.sounddevice_backend import SoundDeviceBackend

    with patch("torchfx.realtime.sounddevice_backend.get_sounddevice", return_value=MagicMock()):
        backend = SoundDeviceBackend()
    backend._config = StreamConfig(sample_rate=48000, buffer_size=64, channels_in=2, channels_out=2)
    seen: list[tuple[int, object]] = []

    def cb(in_t: torch.Tensor, out_t: torch.Tensor, frames: int, *, status: object = None) -> None:
        seen.append((frames, status))
        out_t.copy_(in_t)

    sd_cb = backend._make_sd_callback(cb)  # type: ignore[arg-type]
    indata = np.ones((32, 2), dtype=np.float32)
    outdata = np.zeros((32, 2), dtype=np.float32)
    sd_cb(indata, outdata, 32, None, None)
    assert seen == [(32, None)]
    np.testing.assert_allclose(outdata, indata)


def test_cli_security_parsing_and_compile_fusion(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Invalid preset name"):
        _preset_path("../escape")

    chain = parse_pipeline("gain 2.0 --clamp lowpass --cutoff 1000 --q 0.707")
    assert len(list(chain.children())) == 2

    fxg = tmp_path / "sub" / "fused.fxg"
    save_compiled(
        "lowpass --cutoff 800 --q 0.707 | highpass --cutoff 100 --q 0.707",
        fs=48000,
        path=fxg,
    )
    loaded = load_compiled(fxg)
    # Two contiguous biquads fuse into a single SOSFilter node
    children = list(loaded.children())
    assert len(children) == 1
    assert isinstance(children[0], SOSFilter)
    assert children[0]._sos.shape == (2, 6)


def test_cli_record_ctrl_c_preserves_partial_audio(tmp_path: Path) -> None:
    runner = CliRunner()
    calls = 0

    def read_chunk(n: int) -> tuple[np.ndarray, bool]:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise KeyboardInterrupt
        return np.ones((n, 1), dtype=np.float32) * 0.25, False

    mock_sd = MagicMock()
    mock_stream = MagicMock()
    mock_stream.read.side_effect = read_chunk
    mock_sd.InputStream.return_value.__enter__.return_value = mock_stream
    mock_sd.InputStream.return_value.__exit__.return_value = False

    out = tmp_path / "partial.wav"
    with patch("torchfx.realtime._compat.get_sounddevice", return_value=mock_sd):
        result = runner.invoke(app, ["record", str(out), "--duration", "5", "-r", "8000"])
    assert result.exit_code == 0
    assert out.exists()
    audio, sr = sf.read(str(out), dtype="float32", always_2d=True)
    assert sr == 8000
    assert audio.shape[0] == 4096
