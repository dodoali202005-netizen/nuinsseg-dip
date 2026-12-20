
"""Generate representative external segmentation evidence."""

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from src.data import load_image
from src.metrics import iou
from src.optimize_pipelines import run_candidate

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data/external/MoNuSeg"

OUT = ROOT / "results/bonus/generalization/examples"
OUT.mkdir(parents=True, exist_ok=True)

config = json.loads(
    (ROOT / "configs/pipeline_final.json").read_text()
)

data = pd.read_csv(
    ROOT / "experiments/bonus/external_per_image.csv"
)

data = data[data["method"] == "frozen_C"]

median = data["iou"].median()

cases = {
    "best": data.loc[data["iou"].idxmax()],
    "representative": data.loc[
        (data["iou"] - median).abs().idxmin()
    ],
    "worst": data.loc[data["iou"].idxmin()]
}

for case, row in cases.items():

    path = next(DATA.rglob(row["image"]))

    original = cv2.cvtColor(
        cv2.imread(str(path)),
        cv2.COLOR_BGR2RGB
    )

    gray = load_image(path, "gray")

    gt = cv2.imread(
        str(DATA / "generated_masks" / f"{path.stem}.png"),
        cv2.IMREAD_GRAYSCALE
    ) > 0

    stages, _ = run_candidate(
        gray, "C", config.copy()
    )

    pred = stages["mask"].astype(bool)

    assert abs(iou(pred, gt) - row["iou"]) < 1e-8

    overlay = original.copy()

    tp = pred & gt
    fp = pred & ~gt
    fn = ~pred & gt

    overlay[tp] = [0, 200, 80]
    overlay[fp] = [255, 50, 50]
    overlay[fn] = [40, 100, 255]

    overlay = cv2.addWeighted(
        original, 0.4, overlay, 0.6, 0
    )

    fig, axes = plt.subplots(
        1, 4, figsize=(16, 5)
    )

    panels = [
        (original, "Original image", None),
        (gt, "Ground truth", "gray"),
        (pred, "Frozen Pipeline C", "gray"),
        (overlay, "Error overlay", None)
    ]

    for ax, (img, title, cmap) in zip(axes, panels):
        ax.imshow(img, cmap=cmap)
        ax.set_title(title)
        ax.axis("off")

    fig.suptitle(
        f"{case.title()} case | "
        f"IoU = {row['iou']:.4f} | "
        f"Dice = {row['dice']:.4f}"
    )

    fig.text(
        0.5, 0.04,
        "Green: True Positive | Red: False Positive | "
        "Blue: False Negative",
        ha="center"
    )

    fig.text(
        0.5, 0.01,
        path.stem,
        ha="center", fontsize=9
    )

    fig.tight_layout(rect=[0, 0.08, 1, 0.93])

    fig.savefig(
        OUT / f"{case}_case.png",
        dpi=180
    )

    plt.close(fig)

    print(
        f"{case}: {path.name} | "
        f"IoU = {row['iou']:.4f}"
    )

print("PASS: 3 visual evidence panels generated")
