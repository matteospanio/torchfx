"""``torchfx compile`` — freeze an effect pipeline into a portable JSON ``.fxg`` artifact.

Pure-SOS pipelines are written in standard Fluxion ``.fxg`` JSON via
``fluxion.save_biquad_fxg`` (interoperable with Fluxion CLI / Rust / C / WASM).
Mixed pipelines (containing reverb, dynamics, etc.) are written in TorchFX's
versioned JSON envelope (``version: 2, kind: "torchfx-graph"``). Legacy v1
``torch.save`` artifacts remain loadable with a :class:`DeprecationWarning`.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import typer

from torchfx.cli.parsing import EFFECT_REGISTRY, parse_pipeline_specs

if TYPE_CHECKING:
    from torchfx.chain import FilterChain
    from torchfx.effect import FX

#: Current TorchFX mixed-graph JSON envelope version.
ARTIFACT_VERSION = 2
_LEGACY_VERSION = 1


def _sos6_to_5(sos: Any) -> np.ndarray[Any, Any]:
    """Convert a ``[K, 6]`` ``[b0, b1, b2, a0, a1, a2]`` SOS tensor to ``[K, 5]`` f32."""
    arr = np.asarray(sos.detach().cpu().numpy(), dtype=np.float64)
    a0 = arr[:, 3:4]
    if np.any(a0 != 1.0):
        arr = arr / a0
    return np.ascontiguousarray(arr[:, [0, 1, 2, 4, 5]], dtype=np.float32)


def _extract_fluxion_biquads(node: Any, out: list[list[float]]) -> None:
    """Recursively extract ``biquad`` ops from a Fluxion ``.fxg`` JSON graph."""
    if not isinstance(node, dict):
        raise ValueError("Unsupported Fluxion .fxg graph node.")
    if "op" in node:
        op_name = node["op"]
        if op_name != "biquad":
            raise ValueError(
                f"Fluxion .fxg contains non-biquad op {op_name!r}; "
                "use fluxion.load_fxg() directly for general Fluxion graphs."
            )
        p = node.get("params", [])
        if len(p) != 5:
            raise ValueError(f"Expected 5 biquad params in .fxg, got {len(p)}.")
        out.append([float(p[0]), float(p[1]), float(p[2]), 1.0, float(p[3]), float(p[4])])
    elif "series" in node:
        for child in node["series"]:
            _extract_fluxion_biquads(child, out)
    elif "Op" in node:
        op = node["Op"]
        if op.get("kind") != "Biquad":
            raise ValueError(f"Fluxion .fxg contains non-biquad op {op.get('kind')!r}.")
        p = op.get("params", [])
        out.append([float(p[0]), float(p[1]), float(p[2]), 1.0, float(p[3]), float(p[4])])
    elif "Series" in node:
        for child in node["Series"]:
            _extract_fluxion_biquads(child, out)
    else:
        raise ValueError(f"Unrecognized Fluxion .fxg graph structure: {list(node.keys())}")


def export_chain_fxg(
    chain: FilterChain,
    fs: int,
    path: str | Path,
    *,
    force: bool = False,
) -> tuple[str, float]:
    """Export a :class:`~torchfx.chain.FilterChain` to JSON ``.fxg``."""
    import fluxion

    from torchfx.filter.fused import build_fused_plan

    chain.compile(fs)
    plan = build_fused_plan(list(chain.children()))
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if len(plan) == 1:
        sos = getattr(plan[0], "_sos", None)
        if sos is not None:
            sos5 = _sos6_to_5(sos)
            verdict, margin = fluxion.save_biquad_fxg(str(out_path), sos5, fs=int(fs), force=force)
            return str(verdict), float(margin)

    raise ValueError(
        "FilterChain.export_fxg() supports pure-SOS filter chains; "
        "for mixed pipelines with CLI specs, use save_compiled(pipeline, fs, path)."
    )


def save_compiled(pipeline: str, fs: int, path: str | Path, *, force: bool = False) -> None:
    """Compile *pipeline* at *fs* and write a frozen JSON ``.fxg`` artifact to *path*."""
    import fluxion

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

    plan = build_fused_plan(raw_effects)
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Pure-SOS pipelines write standard Fluxion JSON .fxg (portable across CLI/Rust/WASM).
    if len(plan) == 1:
        sos = getattr(plan[0], "_sos", None)
        if sos is not None:
            sos5 = _sos6_to_5(sos)
            fluxion.save_biquad_fxg(str(out_path), sos5, fs=int(fs), force=force)
            return

    # Mixed pipelines write TorchFX v2 JSON envelope (no pickle).
    nodes: list[dict[str, Any]] = []
    for stage in plan:
        sos = getattr(stage, "_sos", None)
        if sos is not None:
            nodes.append({"kind": "sos", "sos": sos.detach().cpu().tolist()})
        else:
            name, kwargs = effect_meta[id(stage)]
            nodes.append({"kind": "effect", "name": name, "kwargs": kwargs})

    payload = {
        "version": ARTIFACT_VERSION,
        "kind": "torchfx-graph",
        "fs": int(fs),
        "nodes": nodes,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _reconstruct_torchfx_nodes(data: dict[str, Any]) -> FilterChain:
    import torch

    from torchfx.chain import FilterChain
    from torchfx.filter import SOSFilter

    if "fs" not in data or "nodes" not in data or not isinstance(data["nodes"], list):
        raise ValueError("Malformed .fxg artifact: missing 'fs' or 'nodes'.")
    fs = int(data["fs"])
    nodes: list[FX] = []
    for nd in data["nodes"]:
        if not isinstance(nd, dict) or "kind" not in nd:
            raise ValueError("Malformed node entry in .fxg artifact.")
        if nd["kind"] == "sos":
            sos_raw = nd["sos"]
            sos_t = (
                sos_raw
                if isinstance(sos_raw, torch.Tensor)
                else torch.tensor(sos_raw, dtype=torch.float64)
            )
            nodes.append(SOSFilter(sos_t, fs=fs))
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


def load_compiled(path: str | Path) -> FilterChain:
    """Load a ``.fxg`` artifact (Fluxion JSON, TorchFX v2 JSON, or legacy v1)."""
    import torch

    from torchfx.chain import FilterChain
    from torchfx.filter import SOSFilter

    src = Path(path)
    raw_bytes = src.read_bytes()

    # Try UTF-8 JSON first (Fluxion .fxg or TorchFX v2 JSON envelope).
    try:
        data = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        data = None

    if isinstance(data, dict):
        if data.get("kind") == "torchfx-graph":
            if data.get("version") != ARTIFACT_VERSION:
                raise ValueError(
                    f"Unsupported .fxg version {data.get('version')!r} "
                    f"(expected {ARTIFACT_VERSION})."
                )
            return _reconstruct_torchfx_nodes(data)
        if data.get("kind") == "graph" and "payload" in data:
            # Standard Fluxion JSON .fxg — validate via fluxion.load_fxg and extract biquads.
            import fluxion

            fluxion.load_fxg(str(src))
            rows: list[list[float]] = []
            _extract_fluxion_biquads(data["payload"], rows)
            if not rows:
                raise ValueError("Fluxion .fxg graph contains no biquad sections.")
            fs_val = data.get("fs")
            sos_t = torch.tensor(rows, dtype=torch.float64)
            return FilterChain(SOSFilter(sos_t, fs=int(fs_val) if fs_val else None)).freeze()
        raise ValueError(
            f"Unsupported .fxg version {data.get('version')!r} (expected {ARTIFACT_VERSION})."
        )

    # Legacy v1 torch.save fallback.
    legacy = torch.load(str(src), weights_only=True)
    if not isinstance(legacy, dict) or legacy.get("version") != _LEGACY_VERSION:
        ver = legacy.get("version") if isinstance(legacy, dict) else type(legacy).__name__
        raise ValueError(f"Unsupported .fxg version {ver!r} (expected {ARTIFACT_VERSION}).")
    warnings.warn(
        "Loading a legacy v1 binary .fxg artifact; re-compile with `torchfx compile` "
        "to upgrade to the portable JSON .fxg format.",
        DeprecationWarning,
        stacklevel=2,
    )
    return _reconstruct_torchfx_nodes(legacy)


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
