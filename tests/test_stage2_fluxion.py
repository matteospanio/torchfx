"""Stage 2 tests: Fluxion Rust CPU backend, stability certification, JSON .fxg,
multichannel RtChain realtime fast path, Wave.resample, and extended effects.
"""

from __future__ import annotations

import json
import warnings

from unittest.mock import MagicMock

import pytest
import torch

import torchfx as fx
from torchfx.cli.commands.compile import load_compiled, save_compiled
from torchfx.cli.parsing import EFFECT_REGISTRY, parse_effect_string
from torchfx.ddsp import LearnableLowpass
from torchfx.effect import (
    Chorus,
    Flanger,
    Loudnorm,
    Overdrive,
    Phaser,
    PitchShift,
    TimeStretch,
    Tremolo,
)
from torchfx.filter import FusedSOSCascade, SOSFilter
from torchfx.filter.biquad import BiquadLPF
from torchfx.filter.iir import HiButterworth, LoButterworth
from torchfx.realtime import RealtimeProcessor, StreamConfig
from torchfx.realtime.backend import AudioBackend


def test_certify_stable_and_unstable():
    fs = 48_000
    lpf = LoButterworth(1000, order=4, fs=fs)
    verdict, margin = lpf.certify()
    assert verdict == "certified-stable"
    assert margin > 0.0

    bq = BiquadLPF(1000, q=0.707, fs=fs)
    v_bq, m_bq = bq.certify()
    assert v_bq == "certified-stable" and m_bq > 0.0

    fused = FusedSOSCascade(lpf, HiButterworth(100, order=2, fs=fs))
    v_f, m_f = fused.certify()
    assert v_f == "certified-stable" and m_f > 0.0

    chain = LoButterworth(1000, order=4, fs=fs) | HiButterworth(100, order=2, fs=fs)
    v_c, m_c = chain.certify()
    assert v_c == "certified-stable" and m_c > 0.0

    learnable = LearnableLowpass(cutoff=1000.0, fs=fs)
    v_l, m_l = learnable.certify()
    assert v_l == "certified-stable" and m_l > 0.0

    # Unstable pole at z = 2.0: a1 = -2, a2 = 0.
    unstable = SOSFilter(torch.tensor([[1.0, 0.0, 0.0, 1.0, -2.0, 0.0]], dtype=torch.float64))
    v_u, m_u = unstable.certify()
    assert v_u != "certified-stable"
    assert m_u < 0.0


def test_fxg_json_roundtrip_pure_sos_and_mixed(tmp_path):
    import fluxion

    fs = 48_000
    x = torch.randn(2, 1024)

    # 1. Pure-SOS pipeline -> standard Fluxion JSON .fxg (interoperable with fluxion.load_fxg).
    sos_path = tmp_path / "pure_sos.fxg"
    save_compiled(
        "lobutterworth --cutoff 1200 --order 4 | hibutterworth --cutoff 100 --order 2",
        fs,
        sos_path,
    )
    raw = json.loads(sos_path.read_text(encoding="utf-8"))
    assert raw["kind"] == "graph" and "payload" in raw
    assert fluxion.load_fxg(str(sos_path)) is not None

    loaded_sos = load_compiled(sos_path)
    ref_chain = (LoButterworth(1200, order=4, fs=fs) | HiButterworth(100, order=2, fs=fs)).compile(
        fs
    )
    ref_out = ref_chain(x)
    torch.testing.assert_close(loaded_sos(x), ref_out, atol=1e-5, rtol=1e-5)

    # FilterChain.export_fxg / from_fxg
    sos_path2 = tmp_path / "chain_export.fxg"
    verdict, margin = ref_chain.export_fxg(str(sos_path2), fs)
    assert verdict == "certified-stable" and margin > 0.0
    reloaded = fx.FilterChain.from_fxg(str(sos_path2))
    torch.testing.assert_close(reloaded(x), ref_out, atol=1e-5, rtol=1e-5)

    # 2. Mixed pipeline (SOS + non-SOS effect) -> TorchFX v2 JSON envelope.
    mix_path = tmp_path / "mixed.fxg"
    save_compiled("lobutterworth --cutoff 1200 --order 2 | reverb --mix 0.3", fs, mix_path)
    raw_mix = json.loads(mix_path.read_text(encoding="utf-8"))
    assert raw_mix["version"] == 2 and raw_mix["kind"] == "torchfx-graph"
    loaded_mix = load_compiled(mix_path)
    assert loaded_mix(x).shape == x.shape

    # 3. Legacy v1 torch.save fallback emits DeprecationWarning.
    legacy_path = tmp_path / "legacy.fxg"
    torch.save(
        {
            "version": 1,
            "fs": fs,
            "nodes": [{"kind": "effect", "name": "gain", "kwargs": {"gain": 0.5}}],
        },
        str(legacy_path),
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        legacy_chain = load_compiled(legacy_path)
    assert any(issubclass(w.category, DeprecationWarning) for w in caught)
    torch.testing.assert_close(legacy_chain(x), x * 0.5)


def test_realtime_processor_fluxion_rtchain_fast_path():
    fs = 48_000
    buf = 128
    cfg = StreamConfig(sample_rate=fs, buffer_size=buf, channels_in=2, channels_out=2)
    lpf = LoButterworth(1000, order=4, fs=fs)
    proc = RealtimeProcessor(
        effects=[lpf],
        backend=MagicMock(spec=AudioBackend),
        config=cfg,
        start_worker=False,
        prime_output=False,
    )
    assert proc._rt_chain is not None

    torch.manual_seed(0)
    full = torch.randn(2, buf * 4)
    ref = LoButterworth(1000, order=4, fs=fs)(full)

    out_chunks = []
    for i in range(4):
        proc._input_buffer.write(full[:, i * buf : (i + 1) * buf])
        assert proc.process_pending() == 1
        out_chunks.append(proc._output_buffer.read(buf))
    streamed = torch.cat(out_chunks, dim=1)
    torch.testing.assert_close(streamed, ref, atol=1e-4, rtol=1e-4)

    # Parameter update and reset work without error.
    proc.set_parameter("0.cutoff", 2500.0)
    proc._input_buffer.write(full[:, :buf])
    assert proc.process_pending() == 1
    _ = proc._output_buffer.read(buf)
    proc.reset_state()


def test_wave_resample():
    torch.manual_seed(7)
    w = fx.Wave(torch.randn(2, 4800), fs=48_000)
    w_same = w.resample(48_000)
    assert w_same.fs == 48_000
    torch.testing.assert_close(w_same.ys, w.ys)

    w_down = w.resample(16_000)
    assert w_down.fs == 16_000
    assert w_down.ys.shape == (2, 1600)

    w_up = w_down.resample(32_000)
    assert w_up.fs == 32_000
    assert w_up.ys.shape == (2, 3200)


def test_stage2_fluxion_effects_and_cli_registry():
    fs = 48_000
    torch.manual_seed(123)
    x = torch.randn(2, 4096) * 0.25

    for cls, kwargs in [
        (Chorus, {"rate": 1.5, "mix": 0.5}),
        (Flanger, {"rate": 0.5, "feedback": 0.3}),
        (Phaser, {"rate": 0.5, "depth": 0.5}),
        (Overdrive, {"gain": 12.0, "colour": 0.2}),
        (Tremolo, {"rate": 5.0, "depth": 0.5}),
        (PitchShift, {"cents": 200.0}),
        (Loudnorm, {"target": -16.0, "ceiling": -1.0}),
    ]:
        eff = cls(**kwargs, fs=fs)
        y = eff(x)
        assert y.shape == x.shape
        assert torch.isfinite(y).all()

    ts = TimeStretch(ratio=1.5, fs=fs)
    y_ts = ts(x)
    assert y_ts.shape[0] == 2
    assert y_ts.shape[1] > x.shape[1]
    assert torch.isfinite(y_ts).all()

    # CLI registry includes all 8 new effects.
    for name in (
        "chorus",
        "flanger",
        "phaser",
        "overdrive",
        "tremolo",
        "pitchshift",
        "timestretch",
        "loudnorm",
    ):
        assert name in EFFECT_REGISTRY
        inst = parse_effect_string(name)
        assert isinstance(inst, fx.FX)

    # batch_process rejects Loudnorm (programme-wide coupled LUFS).
    waves = [fx.Wave(torch.randn(1, 2048), fs), fx.Wave(torch.randn(1, 2048), fs)]
    with pytest.raises(ValueError, match="Loudnorm"):
        fx.batch_process(waves, Loudnorm(fs=fs))
