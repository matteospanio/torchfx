"""``torchfx record`` — capture audio from a microphone.

Requires the optional ``sounddevice`` package (install group ``realtime``).

"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import typer


def record_cmd(
    output: str = typer.Argument(..., help="Output file path (e.g. recording.wav)."),
    duration: float = typer.Option(
        ...,
        "--duration",
        "-t",
        help="Recording duration in seconds.",
    ),
    sample_rate: int = typer.Option(
        44100,
        "--sample-rate",
        "-r",
        help="Sample rate in Hz.",
    ),
    channels: int = typer.Option(
        1,
        "--channels",
        "-C",
        help="Number of input channels.",
    ),
    device_id: int | None = typer.Option(  # noqa: UP007
        None,
        "--input-device",
        help="PortAudio input device index.",
    ),
    effect: list[str] = typer.Option(  # noqa: B008
        [],
        "--effect",
        "-e",
        help="Effect to apply after recording (repeatable).",
    ),
) -> None:
    """Record audio from the default input device.

    \b
    Examples
    --------
      torchfx record out.wav --duration 10
      torchfx record out.wav -t 5 -r 48000 -C 2
      torchfx record out.wav -t 10 -e normalize -e "reverb:room_size=0.3"

    """
    import numpy as np
    import torch

    from torchfx.realtime._compat import get_sounddevice
    from torchfx.wave import Wave

    sd = get_sounddevice()

    total_frames = int(duration * sample_rate)
    blocksize = 4096

    typer.echo(
        f"● Recording {duration:.1f}s  "
        f"({channels} ch, {sample_rate} Hz) — press Ctrl-C to stop early."
    )

    chunks: list[np.ndarray[Any, Any]] = []
    captured = 0
    try:
        with sd.InputStream(
            samplerate=sample_rate,
            channels=channels,
            dtype="float32",
            device=device_id,
            blocksize=blocksize,
        ) as stream:
            while captured < total_frames:
                to_read = min(blocksize, total_frames - captured)
                data, _overflowed = stream.read(to_read)
                chunks.append(np.asarray(data, dtype=np.float32).copy())
                captured += len(data)
    except KeyboardInterrupt:
        typer.echo("\n⏹ Recording stopped early.")

    if not chunks:
        audio = np.zeros((0, channels), dtype=np.float32)
    else:
        audio = np.concatenate(chunks, axis=0)

    # Convert (samples, channels) → (channels, samples)
    tensor = torch.from_numpy(audio.T.copy())
    wave = Wave(tensor, fs=sample_rate)

    # Apply optional post-processing effects
    if effect:
        from torchfx.cli.parsing import parse_effect_list

        for fx in parse_effect_list(effect):
            wave = wave | fx

    out_path = Path(output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wave.save(out_path)

    recorded_sec = wave.duration("sec")
    typer.echo(f"✓ Saved {recorded_sec:.1f}s to {out_path}")
