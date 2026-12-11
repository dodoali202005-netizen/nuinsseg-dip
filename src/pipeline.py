"""Integrated optimized A/B/C pipelines."""

import json
import time
import numpy as np

from pathlib import Path

from src.optimize_pipelines import (
    run_candidate,
    timed_stage
)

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


def run(gray, name="A", config=None, timings=None):

    """Return intermediate stages and measurements."""

    if gray.ndim != 2 or gray.dtype != np.uint8:
        raise ValueError("Expected uint8 grayscale")

    if name not in ("A", "B", "C"):
        raise ValueError(f"Unknown pipeline: {name}")

    if timings is not None:
        timings.clear()
        total_start = time.perf_counter()

    parameters = timed_stage(
        timings,
        "configuration",
        load_config,
        name
    )

    if config is not None:
        parameters.update(config)

    stages, measurements = run_candidate(
        gray,
        name,
        parameters,
        timings=timings
    )

    # Measurements for Pipelines A and B

    if measurements is None:

        measurements = timed_stage(
            timings,
            "measurements",
            measure,
            stages["mask"]
        )

    if timings is not None:

        timings["total"] = (
            time.perf_counter() - total_start
        )

        stage_sum = sum(
            value
            for key, value in timings.items()
            if key != "total"
        )

        timings["overhead"] = max(
            0.0,
            timings["total"] - stage_sum
        )

    return stages, measurements