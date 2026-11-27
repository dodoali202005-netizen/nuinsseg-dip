"""Loading, splitting and controlled degradation. The ONLY place images are read."""
from pathlib import Path

import cv2
import numpy as np

IMG_DIR_NAME = "tissue images"   # check against your unzipped folder names
MASK_DIR_NAME = "mask binary"    # binary nuclei masks (0 / 255)
IMG_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff")


def load_image(path, mode="rgb"):
    """Load an image as uint8. mode: 'rgb' (H, W, 3) or 'gray' (H, W).

    OpenCV reads BGR, so we convert here once; no other module reloads images.
    """
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    if mode == "gray":
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def load_mask(path):
    """Load a ground-truth mask as a boolean array (True = nucleus)."""
    m = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if m is None:
        raise FileNotFoundError(path)
    if m.ndim == 3:
        m = m[..., 0]
    return m > 0


def discover_pairs(root):
    """Return a sorted list of dicts {organ, image, mask} found under root."""
    root = Path(root)
    pairs = []
    for img_dir in sorted(root.rglob(IMG_DIR_NAME)):
        organ = img_dir.parent.name
        mask_dir = img_dir.parent / MASK_DIR_NAME
        for img in sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS):
            cands = list(mask_dir.glob(img.stem + ".*")) if mask_dir.exists() else []
            if cands:
                pairs.append({"organ": organ, "image": img, "mask": cands[0]})
    return pairs


def split_dev_test(pairs, test_fraction=0.30, seed=42):
    """Stratified (per organ) development / test split with a fixed seed."""
    rng = np.random.default_rng(seed)
    dev, test = [], []
    for organ in sorted({p["organ"] for p in pairs}):
        group = [p for p in pairs if p["organ"] == organ]
        idx = rng.permutation(len(group))
        n_test = int(round(test_fraction * len(group)))
        test += [group[i] for i in idx[:n_test]]
        dev += [group[i] for i in idx[n_test:]]
    return dev, test


def degrade(img, kind, level, seed):
    """Add known noise to a uint8 image. kind: gaussian | salt_pepper | speckle | poisson.

    level: sigma (gaussian, speckle, in 0-255 units) or probability (salt_pepper).
    """
    rng = np.random.default_rng(seed)
    x = img.astype(np.float64)
    if kind == "gaussian":
        x = x + rng.normal(0.0, level, x.shape)
    elif kind == "speckle":
        x = x + x * rng.normal(0.0, level / 255.0, x.shape)
    elif kind == "poisson":
        x = rng.poisson(np.clip(x, 0, 255)).astype(np.float64)
    elif kind == "salt_pepper":
        r = rng.random(x.shape)
        x[r < level / 2] = 0
        x[(r >= level / 2) & (r < level)] = 255
    else:
        raise ValueError(kind)
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)
