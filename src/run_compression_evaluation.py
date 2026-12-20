"""Measure lossless compression on frozen test predictions."""

import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.compression import (
    rle_encode,
    rle_decode,
    huffman_encode,
    huffman_decode,
)
from src.data import load_image
from src.evaluate import verify_split
from src.optimize_pipelines import run_candidate


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "pipeline_final.json"
OUT = ROOT / "experiments" / "bonus"


def main():
    """Evaluate compression without modifying core results."""
    OUT.mkdir(parents=True, exist_ok=True)

    config_bytes = CONFIG.read_bytes()
    config_hash = hashlib.sha256(config_bytes).hexdigest()
    config = json.loads(config_bytes)

    records = verify_split()
    assert len(records) == 202

    rows = []

    for index, record in enumerate(records, start=1):
        gray = load_image(record["image"], "gray")

        stages, _ = run_candidate(gray, "C", config)
        mask = stages["mask"].astype(np.uint8)

        original_bytes = mask.nbytes

        start = time.perf_counter()
        rle = rle_encode(mask)
        rle_ms = (time.perf_counter() - start) * 1000

        start = time.perf_counter()
        rle_restored = rle_decode(rle)
        rle_decode_ms = (time.perf_counter() - start) * 1000

        start = time.perf_counter()
        huffman = huffman_encode(mask)
        huffman_ms = (time.perf_counter() - start) * 1000

        start = time.perf_counter()
        huffman_restored = huffman_decode(huffman)
        huffman_decode_ms = (time.perf_counter() - start) * 1000

        packed = np.packbits(mask.ravel())

        packed_restored = np.unpackbits(packed)
        packed_restored = packed_restored[:mask.size]
        packed_restored = packed_restored.reshape(mask.shape)

        ok, png = cv2.imencode(
            ".png",
            mask * 255,
            [cv2.IMWRITE_PNG_COMPRESSION, 9],
        )

        assert ok

        png_restored = cv2.imdecode(
            png, cv2.IMREAD_GRAYSCALE
        ) > 0

        methods = [
            ("RLE", len(rle), rle_restored,
             rle_ms, rle_decode_ms),
            ("Binary Huffman", len(huffman), huffman_restored,
             huffman_ms, huffman_decode_ms),
            ("Bit Packing", packed.nbytes, packed_restored,
             None, None),
            ("PNG", png.nbytes, png_restored,
             None, None),
        ]

        for method, compressed, restored, enc_ms, dec_ms in methods:
            exact = np.array_equal(mask, restored)

            assert exact, f"Reconstruction failed: {method}"

            rows.append({
                "organ": record["organ"],
                "image": record["image"].name,
                "method": method,
                "original_bytes": original_bytes,
                "compressed_bytes": compressed,
                "compression_ratio": original_bytes / compressed,
                "space_saving_pct":
                    100 * (1 - compressed / original_bytes),
                "lossless": exact,
                "encoding_ms": enc_ms,
                "decoding_ms": dec_ms,
            })

        if index % 25 == 0 or index == len(records):
            print(f"Processed {index}/{len(records)}")

    df = pd.DataFrame(rows)

    summary = df.groupby("method").agg(
        images=("image", "count"),
        original_bytes=("original_bytes", "sum"),
        compressed_bytes=("compressed_bytes", "sum"),
        mean_ratio=("compression_ratio", "mean"),
        mean_encoding_ms=("encoding_ms", "mean"),
        mean_decoding_ms=("decoding_ms", "mean"),
        lossless_images=("lossless", "sum"),
    ).reset_index()

    summary["overall_ratio"] = (
        summary["original_bytes"] / summary["compressed_bytes"]
    )

    summary["space_saving_pct"] = 100 * (
        1 - summary["compressed_bytes"] / summary["original_bytes"]
    )

    assert len(df) == 808
    assert df["lossless"].all()

    assert hashlib.sha256(
        CONFIG.read_bytes()
    ).hexdigest() == config_hash

    df.to_csv(OUT / "compression_per_image.csv", index=False)
    summary.to_csv(OUT / "compression_summary.csv", index=False)

    print("\nCOMPRESSION RESULTS")
    print(summary.to_string(index=False))
    print("\n808/808 exact reconstructions: PASS")
    print("Frozen configuration unchanged: PASS")


if __name__ == "__main__":
    main()
