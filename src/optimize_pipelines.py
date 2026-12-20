"""Grid-search optimization and execution helpers for Pipelines A, B, and C."""

import csv
import json
import time
import numpy as np

from pathlib import Path
from datetime import date
from itertools import product
from uuid import uuid4
from scipy import ndimage as ndi

from src.data import (
    discover_pairs,
    split_dev_test,
    load_image,
    load_mask
)

from src.metrics import iou, dice

from src.enhancement import stretch, gamma

from src.run_stage_comparisons import log_transform
from src.run_smoothing_comparison import smooth
from src.run_sharpening_comparison import sharpen
from src.run_frequency_comparison import frequency_filter
from src.run_threshold_comparison import apply_threshold
from src.run_morphology_comparison import apply_morphology

from src.morphology import measure


AUTHOR = "Donia"
SEED = 42

EXP = Path("experiments")
CONFIGS = Path("configs")

EXP.mkdir(exist_ok=True)
CONFIGS.mkdir(exist_ok=True)


# =====================================
# ENHANCEMENT
# =====================================

def enhance(gray, method):
    """Apply a development-set intensity enhancement step.

    Args:
        gray: 2D uint8 grayscale image with intensities in ``[0, 255]``.
        method: One of ``'raw'``, ``'log'``, ``'stretch'``, or ``'gamma'`` (power=0.7).

    Returns:
        2D uint8 enhanced grayscale image in ``[0, 255]``.

    Raises:
        ValueError: If ``method`` is not recognized.
    """

    if method == "raw":
        return gray.copy()

    if method == "log":
        return log_transform(gray)

    if method == "stretch":
        return stretch(gray)

    if method == "gamma":
        return gamma(gray, 0.7)

    raise ValueError(method)


# =====================================
# NOISE REMOVAL
# =====================================

def denoise(image, method):
    """Apply spatial or frequency-domain denoising before sharpening.

    ``'gaussian3'`` and ``'median3'`` use 3x3 kernels (replicate borders for
    Gaussian; OpenCV medianBlur border handling for median). ``'ideal60'`` uses
    an unpadded ideal low-pass DFT filter with cutoff ``D0=60``.

    Args:
        image: 2D uint8 grayscale image in ``[0, 255]``.
        method: One of ``'gaussian3'``, ``'median3'``, or ``'ideal60'``.

    Returns:
        2D uint8 denoised grayscale image in ``[0, 255]``.

    Raises:
        ValueError: If ``method`` is not recognized.
    """

    if method == "gaussian3":
        return smooth(image, "gaussian", 3)

    if method == "median3":
        return smooth(image, "median", 3)

    if method == "ideal60":
        return frequency_filter(
            image,
            "ideal",
            60,
            "lowpass"
        )

    raise ValueError(method)


# =====================================
# CANDIDATE PIPELINE
# =====================================

def timed_stage(timings, stage, function, *args, **kwargs):
    """Execute ``function(*args, **kwargs)`` and optionally record its wall time.

    Args:
        timings: Mutable dict mapping stage names to elapsed seconds, or ``None``
            to skip timing.
        stage: Key under which elapsed time is stored in ``timings``.
        function: Callable to invoke.
        *args: Positional arguments forwarded to ``function``.
        **kwargs: Keyword arguments forwarded to ``function``.

    Returns:
        Return value of ``function(*args, **kwargs)``.
    """

    if timings is None:
        return function(*args, **kwargs)

    start = time.perf_counter()

    result = function(*args, **kwargs)

    timings[stage] = time.perf_counter() - start

    return result


def run_candidate(gray, name, config, timings=None):
    """Execute Pipeline A, B, or C with the provided parameter dictionary.

    Pipeline A applies enhancement + Otsu thresholding. Pipeline B adds
    denoising, optional Sobel sharpening, and adaptive thresholding. Pipeline C
    adds morphology, optional 4-connected hole filling, small-object removal,
    and 8-connected component measurements.

    Args:
        gray: 2D uint8 grayscale image with intensities in ``[0, 255]``.
        name: Pipeline identifier (``'A'``, ``'B'``, or ``'C'``).
        config: Dict of stage hyperparameters for the selected pipeline.
        timings: Optional mutable dict populated with per-stage durations in seconds.

    Returns:
        Tuple ``(stages, measurements)`` where ``stages`` maps stage names to
        2D uint8/bool arrays and ``measurements`` is a dict for Pipeline C or
        ``None`` for Pipelines A and B.

    Raises:
        ValueError: If ``gray`` is not 2D uint8 or ``name`` is invalid.
    """

    if gray.ndim != 2 or gray.dtype != np.uint8:
        raise ValueError("Expected uint8 grayscale")

    stages = {"raw": gray}

    # Enhancement

    enhanced = timed_stage(
        timings,
        "enhancement",
        enhance,
        gray,
        config["enhancement"]
    )

    stages["enhanced"] = enhanced

    # Pipeline A

    if name == "A":

        mask = timed_stage(
            timings,
            "thresholding",
            apply_threshold,
            enhanced,
            "otsu"
        )

        stages["segmented"] = mask.copy()
        stages["mask"] = mask

        return stages, None

    # Frequency filtering / noise removal

    filtered = timed_stage(
        timings,
        "filtering",
        denoise,
        enhanced,
        config["denoise"]
    )

    stages["filtered"] = filtered

    # Sharpening

    strength = config["sharpen_strength"]

    if strength == 0:

        sharpened = timed_stage(
            timings,
            "sharpening",
            filtered.copy
        )

    else:

        sharpened = timed_stage(
            timings,
            "sharpening",
            sharpen,
            filtered,
            "sobel",
            strength
        )

    stages["sharpened"] = sharpened

    # Adaptive thresholding

    mask = timed_stage(
        timings,
        "thresholding",
        apply_threshold,
        sharpened,
        config.get("threshold", "adaptive_mean"),
        block_size=config["block"],
        offset=config["offset"]
    )

    stages["segmented"] = mask.copy()

    # Pipeline B

    if name == "B":

        stages["mask"] = mask

        return stages, None

    # Pipeline C

    if name != "C":
        raise ValueError(name)

    # Morphology

    mask = timed_stage(
        timings,
        "morphology",
        apply_morphology,
        mask,
        config["morphology"],
        size=config["morph_size"],
        shape=config["morph_shape"]
    )

    stages["morphology"] = mask.copy()

     # Configurable hole filling

    if config.get("fill_holes", True):
        mask = timed_stage(
            timings,
            "hole_filling",
            ndi.binary_fill_holes,
            mask
        )

    stages["filled"] = mask.copy()

    # Small object removal

    mask = timed_stage(
        timings,
        "small_object_removal",
        apply_morphology,
        mask,
        "remove_small_objects",
        min_area=config["min_area"]
    )

    stages["mask"] = mask

    # Object measurements

    measurements = timed_stage(
        timings,
        "measurements",
        measure,
        mask
    )

    return stages, measurements

# =====================================
# PIPELINE A CONFIGURATIONS
# =====================================

def configs_a():
    """Return the 4 enhancement-only candidate configurations for Pipeline A."""

    return [
        {"enhancement": method}
        for method in [
            "raw",
            "stretch",
            "log",
            "gamma"
        ]
    ]


# =====================================
# PIPELINE B CONFIGURATIONS
# =====================================

def configs_b():
    """Return the 24 candidate hyperparameter configs for Pipeline B."""

    configurations = []

    for denoise_method, strength, block, offset in product(
        ["gaussian3", "median3", "ideal60"],
        [0.0, 1.0],
        [35, 55],
        [2, 5]
    ):

        configurations.append({

            "enhancement": "log",

            "denoise": denoise_method,

            "sharpen_strength": strength,

            "threshold": "adaptive_mean",

            "block": block,

            "offset": offset

        })

    return configurations


# =====================================
# PIPELINE C CONFIGURATIONS
# =====================================

def configs_c(best_b):
    """Return 36 Pipeline C post-processing configs extending ``best_b``.

    Args:
        best_b: Best Pipeline B configuration dictionary.

    Returns:
        List of 36 config dicts varying morphology method, kernel size/shape,
        and minimum component area with ``fill_holes=True``.
    """

    configurations = []

    for method, size, shape, area in product(
        ["erosion", "opening", "open_close"],
        [3, 5, 7],
        ["square", "ellipse"],
        [20, 100]
    ):

        config = best_b.copy()

        config.update({

            "morphology": method,

            "morph_size": size,

            "morph_shape": shape,

            "fill_holes": True,

            "min_area": area

        })

        configurations.append(config)

    return configurations


# =====================================
# VERIFY DEVELOPMENT SPLIT
# =====================================

def get_development():
    """Load and verify the 463-image development split against baselines_dev.csv.

    Returns:
        List of development record dicts ``{organ, image, mask}``.

    Raises:
        ValueError: If total count != 665, dev count != 463, or membership differs.
    """

    pairs = discover_pairs("data/raw")

    if len(pairs) != 665:

        raise ValueError(
            f"Expected 665 pairs, found {len(pairs)}"
        )

    dev, _ = split_dev_test(pairs)

    if len(dev) != 463:

        raise ValueError(
            f"Expected 463 dev images, found {len(dev)}"
        )

    with open(
        EXP / "baselines_dev.csv",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        expected = {
            (row["organ"], row["image"])
            for row in csv.DictReader(file)
        }

    actual = {
        (
            record["organ"],
            Path(record["image"]).name
        )
        for record in dev
    }

    if actual != expected:

        raise ValueError(
            "Development membership mismatch"
        )

    return dev


# =====================================
# EVALUATE ONE CONFIGURATION
# =====================================

def evaluate(dev, name, config):
    """Evaluate one candidate config on the dev set and persist per-image/log CSVs.

    Args:
        dev: List of development dataset record dicts.
        name: Pipeline identifier (``'A'``, ``'B'``, or ``'C'``).
        config: Hyperparameter dictionary for ``run_candidate``.

    Returns:
        Dict containing ``run_id``, ``pipeline``, ``config``, ``mean_iou``,
        ``std_iou``, ``mean_dice``, ``total_sec``, and ``images``.
    """

    run_id = uuid4().hex[:12]

    rows = []

    for record in dev:

        gray = load_image(
            record["image"],
            "gray"
        )

        gt = load_mask(
            record["mask"]
        )

        start = time.perf_counter()

        stages, measurements = run_candidate(
            gray,
            name,
            config
        )

        elapsed = time.perf_counter() - start

        mask = stages["mask"]

        rows.append([

            record["organ"],

            Path(record["image"]).name,

            float(iou(mask, gt)),

            float(dice(mask, gt)),

            elapsed

        ])

    mean_iou = float(
        np.mean([row[2] for row in rows])
    )

    std_iou = float(
        np.std([row[2] for row in rows])
    )

    mean_dice = float(
        np.mean([row[3] for row in rows])
    )

    total_sec = float(
        sum(row[4] for row in rows)
    )

    # Per-image results

    with open(
        EXP / f"{run_id}_dev.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "organ",
            "image",
            "iou",
            "dice",
            "sec"
        ])

        writer.writerows(rows)

    # Master experiment log

    with open(
        EXP / "experiment_log.csv",
        "a",
        newline="",
        encoding="utf-8"
    ) as file:

        csv.writer(file).writerow([

            run_id,

            date.today().isoformat(),

            AUTHOR,

            name,

            "full",

            "optimization_candidate",

            json.dumps(config, sort_keys=True),

            SEED,

            total_sec,

            mean_iou

        ])

    return {

        "run_id": run_id,

        "pipeline": name,

        "config": config,

        "mean_iou": mean_iou,

        "std_iou": std_iou,

        "mean_dice": mean_dice,

        "total_sec": total_sec,

        "images": len(rows)

    }


# =====================================
# OPTIMIZE ONE PIPELINE
# =====================================

def optimize(dev, name, configurations):
    """Evaluate all candidate configs for one pipeline and save the best JSON.

    Args:
        dev: List of development dataset record dicts.
        name: Pipeline identifier (``'A'``, ``'B'``, or ``'C'``).
        configurations: Iterable of candidate hyperparameter dicts.

    Returns:
        Result dict of the highest mean-IoU candidate configuration.
    """

    results = []

    print("\n" + "=" * 65)

    print(f"OPTIMIZING PIPELINE {name}")

    print("Configurations:", len(configurations))

    print("=" * 65)

    for index, config in enumerate(
        configurations,
        start=1
    ):

        result = evaluate(
            dev,
            name,
            config
        )

        results.append(result)

        print(

            f"[{index}/{len(configurations)}] "

            f"IoU={result['mean_iou']:.4f} | "

            f"Dice={result['mean_dice']:.4f} | "

            f"Time={result['total_sec']:.2f}s"

        )

        print(json.dumps(config))

    results.sort(
        key=lambda row: row["mean_iou"],
        reverse=True
    )

    best = results[0]

    # Save comparison table

    output = EXP / f"pipeline_{name}_optimization.csv"

    with open(
        output,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([

            "run_id",

            "pipeline",

            "parameters",

            "mean_iou",

            "std_iou",

            "mean_dice",

            "total_sec",

            "images"

        ])

        for result in results:

            writer.writerow([

                result["run_id"],

                result["pipeline"],

                json.dumps(result["config"]),

                result["mean_iou"],

                result["std_iou"],

                result["mean_dice"],

                result["total_sec"],

                result["images"]

            ])

    # Save optimized candidate separately

    config_path = (
        CONFIGS / f"pipeline_{name}_optimized.json"
    )

    config_path.write_text(

        json.dumps(
            best["config"],
            indent=4
        ),

        encoding="utf-8"

    )

    print("\nBEST PIPELINE", name)

    print("Mean IoU:", best["mean_iou"])

    print("Mean Dice:", best["mean_dice"])

    print("Parameters:")

    print(
        json.dumps(
            best["config"],
            indent=4
        )
    )

    print("Saved:", output)

    print("Saved:", config_path)

    return best


# =====================================
# FINAL SUMMARY
# =====================================

def save_summary(results):
    """Compare optimized pipeline scores with initial baselines and save summary CSV.

    Args:
        results: Sequence of best-result dicts for Pipelines A, B, and C.
    """

    initial_iou = {

        "A": 0.33367469541846023,

        "B": 0.24405010309184186,

        "C": 0.3016711891473945

    }

    output = EXP / "optimized_pipelines_summary.csv"

    with open(
        output,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([

            "pipeline",

            "initial_iou",

            "optimized_iou",

            "improvement",

            "mean_dice",

            "std_iou",

            "total_sec",

            "run_id",

            "parameters"

        ])

        for result in results:

            name = result["pipeline"]

            before = initial_iou[name]

            after = result["mean_iou"]

            writer.writerow([

                name,

                before,

                after,

                after - before,

                result["mean_dice"],

                result["std_iou"],

                result["total_sec"],

                result["run_id"],

                json.dumps(result["config"])

            ])

    print("\n" + "=" * 65)

    print("FINAL OPTIMIZATION SUMMARY")

    print("=" * 65)

    for result in results:

        name = result["pipeline"]

        before = initial_iou[name]

        after = result["mean_iou"]

        print(

            f"Pipeline {name}: "

            f"{before:.4f} -> {after:.4f} | "

            f"Change: {(after-before)*100:+.2f} pp | "

            f"Dice: {result['mean_dice']:.4f}"

        )

    print("\nSaved:", output)


# =====================================
# MAIN
# =====================================

def main():
    """Run grid-search optimization for Pipelines A, B, and C on the dev set only."""

    dev = get_development()

    print("Development images:", len(dev))

    print("Development split verified.")

    print("Test set will not be processed.")

    a_configs = configs_a()

    b_configs = configs_b()

    best_a = optimize(
        dev,
        "A",
        a_configs
    )

    best_b = optimize(
        dev,
        "B",
        b_configs
    )

    c_configs = configs_c(
        best_b["config"]
    )

    best_c = optimize(
        dev,
        "C",
        c_configs
    )

    save_summary([
        best_a,
        best_b,
        best_c
    ])

    total_configs = (

        len(a_configs)

        + len(b_configs)

        + len(c_configs)

    )

    print("\nOPTIMIZATION COMPLETED")

    print("Configurations:", total_configs)

    print(
        "Image evaluations:",
        total_configs * len(dev)
    )

    print("Original pipeline files unchanged.")


if __name__ == "__main__":

    main()
