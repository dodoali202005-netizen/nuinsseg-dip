
"""Integrated optimized A/B/C pipelines."""

import json
import numpy as np

from pathlib import Path
from src.optimize_pipelines import run_candidate
from src.morphology import measure


ROOT = Path(__file__).resolve().parents[1]

CONFIG_DIR = ROOT / "configs"


def load_config(name):

    if name not in ("A", "B", "C"):
        raise ValueError(f"Unknown pipeline: {name}")

    path = CONFIG_DIR / f"pipeline_{name}_optimized.json"

    if not path.exists():
        raise FileNotFoundError(
            f"Missing optimized configuration: {path}"
        )

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def run(gray, name="A", config=None):

    """Return intermediate stages and object measurements."""

    if gray.ndim != 2 or gray.dtype != np.uint8:
        raise ValueError("Expected uint8 grayscale")

    if name not in ("A", "B", "C"):
        raise ValueError(f"Unknown pipeline: {name}")

    parameters = load_config(name)

    if config is not None:
        parameters.update(config)

    stages, measurements = run_candidate(
        gray,
        name,
        parameters
    )

    # Preserve compatibility with the original API.
    # Measurements do not modify the segmentation mask.

    if measurements is None:
        measurements = measure(stages["mask"])

    return stages, measurements
