
"""Run an optimized pipeline on one raw image."""

import argparse
import json
import cv2

from pathlib import Path

from src.data import load_image
from src.pipeline import run, load_config


def main():
    """Parse CLI arguments, run the selected pipeline on one image, and save outputs."""

    parser = argparse.ArgumentParser()

    parser.add_argument("image")

    parser.add_argument(
        "--pipeline",
        choices=["A", "B", "C"],
        default="C"
    )

    parser.add_argument(
        "--out",
        default="experiments/demo"
    )

    args = parser.parse_args()

    out = Path(args.out)

    out.mkdir(
        parents=True,
        exist_ok=True
    )

    config = load_config(args.pipeline)

    gray = load_image(
        args.image,
        "gray"
    )

    stages, measurements = run(
        gray,
        args.pipeline,
        config
    )

    for name, image in stages.items():

        if image.dtype == bool:

            image = image.astype("uint8") * 255

        path = out / f"{name}.png"

        if not cv2.imwrite(str(path), image):
            raise IOError(f"Could not save {path}")

        print("Saved:", path)

    (out / "measurements.json").write_text(
        json.dumps(measurements, indent=2),
        encoding="utf-8"
    )

    (out / "parameters.json").write_text(
        json.dumps(config, indent=2),
        encoding="utf-8"
    )

    print("\nPipeline:", args.pipeline)

    print("Connected components:", measurements["count"])

    print("Foreground area:", measurements["area"])

    print("Output folder:", out)

    print("PIPELINE COMPLETED")


if __name__ == "__main__":
    main()
