"""``torchfx compile`` — freeze an effect pipeline into a portable ``.fxg`` artifact.

The artifact stores each node either as a precomputed ``[K, 6]`` SOS matrix (filters,
designed once at compile time) or as a re-instantiable effect spec (reverb, normalize,
…). Loading it skips coefficient design entirely — handy for deployment / repeated runs.

"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import typer

from torchfx.cli.parsing import EFFECT_REGISTRY, parse_pipeline_specs

if TYPE_CHECKING:
    from torchfx.chain import FilterChain
    from torchfx.effect import FX

#: Bump when the on-disk artifact layout changes.
ARTIFACT_VERSION = 1


def save_compiled(pipeline: str, fs: int, path: str | Path) -> None:
    """Compile *pipeline* at *fs* and write a frozen ``.fxg`` artifact to *path*."""
    import torch

    from torchfx.filter.fused import build_fused_plan

    raw_effects: list[FX] = []
    specs: list[tuple[str, dict[str, Any]]] = parse_pipeline_specs(pipeline)
    effect_meta: dict[int, tuple[str, dict[str, Any]]] = {}
    for name, kwargs in specs:
        cls, _ = EFFECT_REGISTRY[name]
        try:
            fx = cls(**kwargs)
        except TypeError as exc:
            raise ValueError(f"Invalid parameters for effect '{name}': {exc}") from exc
        fx.compile(fs)  # eager coefficient design
        raw_effects.append(fx)
        effect_meta[id(fx)] = (name, kwargs)

    # Fuse contiguous SOS stages so the compiled artifact stores one fused SOS
    # matrix per contiguous filter run.
    nodes: list[dict[str, Any]] = []
    for stage in build_fused_plan(raw_effects):
        sos = getattr(stage, "_sos", None)
        if sos is not None:
            nodes.append({"kind": "sos", "sos": sos.detach().cpu()})
        else:
            name, kwargs = effect_meta[id(stage)]
            nodes.append({"kind": "effect", "name": name, "kwargs": kwargs})

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"version": ARTIFACT_VERSION, "fs": fs, "nodes": nodes}, str(out_path))


def load_compiled(path: str | Path) -> FilterChain:
    """Load a ``.fxg`` artifact into a frozen :class:`~torchfx.chain.FilterChain`."""
    import torch

    from torchfx.chain import FilterChain
    from torchfx.filter import SOSFilter

    data = torch.load(str(path), weights_only=True)
    if not isinstance(data, dict) or data.get("version") != ARTIFACT_VERSION:
        ver = data.get("version") if isinstance(data, dict) else type(data).__name__
        raise ValueError(f"Unsupported .fxg version {ver!r} (expected {ARTIFACT_VERSION}).")
    if "fs" not in data or "nodes" not in data or not isinstance(data["nodes"], list):
        raise ValueError("Malformed .fxg artifact: missing 'fs' or 'nodes'.")
    fs = int(data["fs"])
    nodes: list[FX] = []
    for nd in data["nodes"]:
        if not isinstance(nd, dict) or "kind" not in nd:
            raise ValueError("Malformed node entry in .fxg artifact.")
        if nd["kind"] == "sos":
            nodes.append(SOSFilter(nd["sos"], fs=fs))
        elif nd["kind"] == "effect":
            name = nd.get("name")
            if name not in EFFECT_REGISTRY:
                raise ValueError(f"Unknown effect {name!r} in .fxg artifact.")
            cls, _ = EFFECT_REGISTRY[name]
            fx = cls(**nd.get("kwargs", {}))
            cast(Any, fx).fs = fs
            nodes.append(fx)
        else:
            raise ValueError(f"Unknown node kind {nd['kind']!r} in .fxg artifact.")
    return FilterChain(*nodes).freeze()


def compile_cmd(
    pipeline: str = typer.Argument(
        ...,
        help='Effect pipeline, e.g. "lowpass --cutoff 800 | reverb --mix 0.4".',
    ),
    output: str = typer.Option(..., "--output", "-o", help="Output .fxg artifact path."),
    fs: int = typer.Option(48000, "--fs", help="Sampling rate to design coefficients for."),
) -> None:
    """Freeze an effect pipeline into a portable ``.fxg`` artifact.

    \b
    Example
    -------
      torchfx compile "lowpass --cutoff 800 | reverb --mix 0.4" --fs 48000 -o chain.fxg

    """
    try:
        save_compiled(pipeline, fs, output)
    except ValueError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"✓ compiled pipeline → {output} (fs={fs})")
