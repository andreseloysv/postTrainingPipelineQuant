"""The runs that come with the project. Any other TOML file works too: `reflexive run my.toml`."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

from reflexive.config import Config, load

FOLDER = Path(__file__).parent
_ORDER = ("fast", "laptop", "orders", "fills", "teacher", "restart", "twice", "real", "gpu")


def find(name: str) -> Path | None:
    path = FOLDER / f"{name}.toml"
    return path if name in _ORDER and path.exists() else None


def missing(config: Config) -> str | None:
    """What this computer lacks for a run, or None."""
    if config.backend == "mlx" and importlib.util.find_spec("mlx_lm") is None:
        return "Needs a Mac with Apple Silicon and the model runtime: uv sync --extra mlx"
    if config.backend == "tinker":
        if importlib.util.find_spec("tinker") is None:
            return "Needs the client of the training service: uv sync --extra tinker"
        if not os.environ.get("TINKER_API_KEY"):
            return "Needs TINKER_API_KEY. The service bills every run."
    return None


def listing() -> list[dict]:
    out = []
    for name in _ORDER:
        try:
            config = load(FOLDER / f"{name}.toml")
        except ValueError as error:  # a typo in one file must not take the page down
            out.append({"file": name, "name": f"{name}.toml", "says": "", "quick": False, "missing": f"Cannot be read: {error}"})
            continue
        out.append(
            {
                "file": name,
                "name": config.name,
                "says": config.says,
                "quick": config.backend == "linear",
                "missing": missing(config),
            }
        )
    return out
