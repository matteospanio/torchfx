"""Entry point for ``python -m torchfx.cli`` and the ``torchfx`` console script."""

from __future__ import annotations

import sys


def main() -> None:
    """Launch the TorchFX CLI application."""
    try:
        from torchfx.cli.app import app
    except ImportError as exc:
        print(
            f"TorchFX CLI dependencies are not installed ({exc}).\n"
            "Install them with: pip install 'torchfx[cli]'",
            file=sys.stderr,
        )
        raise SystemExit(1) from exc
    app()


if __name__ == "__main__":
    main()
