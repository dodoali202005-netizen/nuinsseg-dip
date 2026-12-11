import importlib.util

from pathlib import Path

import numpy as np
import pytest

from src.pipeline import run, load_config
from src.morphology import measure


ROOT = Path(__file__).resolve().parents[1]

BACKUP = (
    ROOT
    / "archive"
    / "pre_runtime_analysis"
    / "optimize_pipelines.py"
)

spec = importlib.util.spec_from_file_location(
    "legacy_optimize_pipelines",
    BACKUP
)

legacy = importlib.util.module_from_spec(spec)

spec.loader.exec_module(legacy)


EXPECTED_STAGES = {
    "A": {
        "configuration",
        "enhancement",
        "thresholding",
        "measurements",
        "total",
        "overhead"
    },

    "B": {
        "configuration",
        "enhancement",
        "filtering",
        "sharpening",
        "thresholding",
        "measurements",
        "total",
        "overhead"
    },

    "C": {
        "configuration",
        "enhancement",
        "filtering",
        "sharpening",
        "thresholding",
        "morphology",
        "hole_filling",
        "small_object_removal",
        "measurements",
        "total",
        "overhead"
    }
}


def create_image(kind):

    if kind == "random":

        return np.random.default_rng(42).integers(
            0, 256,
            (128, 128),
            dtype=np.uint8
        )

    if kind == "constant":

        return np.full(
            (128, 128),
            120,
            dtype=np.uint8
        )

    if kind == "synthetic":

        image = np.full(
            (128, 128),
            200,
            dtype=np.uint8
        )

        y, x = np.ogrid[:128, :128]

        image[
            (x - 40)**2 + (y - 40)**2 <= 15**2
        ] = 40

        image[
            (x - 85)**2 + (y - 85)**2 <= 20**2
        ] = 70

        return image

    raise ValueError(kind)


@pytest.mark.parametrize(
    "pipeline", ["A", "B", "C"]
)
@pytest.mark.parametrize(
    "kind", ["random", "constant", "synthetic"]
)
def test_legacy_regression(pipeline, kind):

    image = create_image(kind)

    config = load_config(pipeline)

    old_stages, old_measurements = (
        legacy.run_candidate(
            image.copy(),
            pipeline,
            config
        )
    )

    if old_measurements is None:

        old_measurements = measure(
            old_stages["mask"]
        )

    timings = {}

    new_stages, new_measurements = run(
        image.copy(),
        pipeline,
        timings=timings
    )

    assert old_stages.keys() == new_stages.keys()

    for stage in old_stages:

        np.testing.assert_array_equal(
            old_stages[stage],
            new_stages[stage]
        )

    assert old_measurements == new_measurements


@pytest.mark.parametrize(
    "pipeline", ["A", "B", "C"]
)
def test_timing_keys(pipeline):

    image = create_image("synthetic")

    timings = {}

    run(image, pipeline, timings=timings)

    assert set(timings) == EXPECTED_STAGES[pipeline]


@pytest.mark.parametrize(
    "pipeline", ["A", "B", "C"]
)
def test_nonnegative_timings(pipeline):

    image = create_image("random")

    timings = {}

    run(image, pipeline, timings=timings)

    assert all(
        np.isfinite(value) and value >= 0
        for value in timings.values()
    )

    assert timings["total"] > 0


@pytest.mark.parametrize(
    "pipeline", ["A", "B", "C"]
)
def test_total_runtime(pipeline):

    image = create_image("random")

    timings = {}

    run(image, pipeline, timings=timings)

    stage_sum = sum(
        value
        for key, value in timings.items()
        if key != "total"
    )

    assert np.isclose(
        stage_sum,
        timings["total"],
        rtol=0,
        atol=1e-6
    )


@pytest.mark.parametrize(
    "pipeline", ["A", "B", "C"]
)
def test_timing_optional(pipeline):

    image = create_image("synthetic")

    stages1, measurements1 = run(
        image.copy(),
        pipeline
    )

    timings = {}

    stages2, measurements2 = run(
        image.copy(),
        pipeline,
        timings=timings
    )

    assert stages1.keys() == stages2.keys()

    for stage in stages1:

        np.testing.assert_array_equal(
            stages1[stage],
            stages2[stage]
        )

    assert measurements1 == measurements2


def test_reused_timing_dictionary():

    image = create_image("synthetic")

    timings = {}

    run(image, "C", timings=timings)

    assert "morphology" in timings

    run(image, "A", timings=timings)

    assert "morphology" not in timings

    assert set(timings) == EXPECTED_STAGES["A"]