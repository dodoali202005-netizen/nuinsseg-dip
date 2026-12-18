# Phase 4 — Final Evaluation and Validation

## 1. Overview

Phase 4 completed the quantitative evaluation, robustness analysis, failure inspection, and cross-platform reproducibility verification of the classical NuInsSeg-DIP segmentation system.

All parameter selection was performed using the development set before evaluating the held-out test set.

## 2. Dataset and Split Integrity

- Total images: 665
- Development images: 463
- Held-out test images: 202
- Split seed: 42
- Development/test overlap: 0
- Split manifest verification: PASS
- Test instance annotation coverage: PASS
- Dataset license: CC BY 4.0, verified through the Zenodo API.

## 3. Final Pipeline

Pipeline C was selected from the three optimized integrated pipelines and frozen before held-out test evaluation.

The final configuration is stored in `configs/pipeline_final.json`.

Processing stages:

1. Grayscale conversion.
2. Log transformation.
3. Ideal low-pass filtering with D0 = 60.
4. Sobel sharpening with strength = 1.0.
5. Adaptive mean thresholding with block size 55 and offset 5.
6. Opening followed by closing using a 5 × 5 elliptical kernel.
7. Hole filling.
8. Removal of objects smaller than 100 pixels.
9. Connected-component measurements.

The separate stagewise experimental reference is not identical to the selected final pipeline.

## 4. Controlled Ablation Studies

Six controlled ablations and one complete reference pipeline were evaluated on all 463 development images.

| Configuration | Mean IoU | IoU change |
|---|---:|---:|
| Complete Pipeline C | 0.418696 | 0.000000 |
| Without enhancement | 0.413366 | -0.005330 |
| Without filtering | 0.387401 | -0.031295 |
| Without sharpening | 0.412734 | -0.005962 |
| Without opening and closing | 0.417768 | -0.000928 |
| Without hole filling | 0.415768 | -0.002928 |
| Without small-object removal | 0.415069 | -0.003627 |

Removing the filtering stage produced the largest reduction in mean IoU. All six ablations reduced mean IoU relative to the complete reference pipeline.

## 5. Noise Robustness

Robustness was evaluated using two noise models, three severity levels, and three random seeds: 42, 123, and 2026.

A total of 18 robustness runs and 8,334 image evaluations were completed on the development set.

| Noise model | Severity | Mean IoU |
|---|---|---:|
| Gaussian | Low | 0.4174 |
| Gaussian | Medium | 0.4086 |
| Gaussian | High | 0.3844 |
| Salt and pepper | Low | 0.3391 |
| Salt and pepper | Medium | 0.2884 |
| Salt and pepper | High | 0.2614 |

The pipeline demonstrated greater robustness to Gaussian noise than impulse noise. Detailed seed-level results and standard deviations are available in the experiment CSV files.

## 6. Final Held-Out Test Results

| Metric | Result |
|---|---:|
| Test images | 202 |
| Mean IoU | 0.410177 |
| IoU standard deviation | 0.162268 |
| Median IoU | 0.433364 |
| Best IoU | 0.731487 |
| Worst IoU | 0.032283 |
| Mean Dice | 0.561410 |
| Dice standard deviation | 0.178090 |
| Mean true nuclei count | 45.539604 |
| Mean predicted component count | 53.554455 |
| Count MAE | 23.262376 |
| Count RMSE | 34.662803 |
| Count bias | +8.014851 |

The development-to-test mean IoU difference was approximately 0.85 percentage points.

Connected-component counts are estimates and do not necessarily correspond to individual nuclei.

## 7. Failure Analysis

The 20 lowest-IoU test cases were exported with intermediate processing stages, ground-truth masks, predictions, and error overlays.

Manual inspection identified:

- 14 predominantly over-segmented cases.
- 6 predominantly under-segmented cases.
- False positives caused by textured backgrounds and tissue boundaries.
- Incomplete segmentation of low-contrast nuclei.
- Difficulties associated with heterogeneous tissue structures.

Detailed observations and proposed improvements are documented in `docs/failure_analysis.md`.

Proposed improvements were not applied to the frozen pipeline after test evaluation.

## 8. Cross-Platform Reproducibility

The frozen pipeline was evaluated on Windows and Google Colab CPU using Python 3.11.9.

| Metric | Windows | Colab CPU |
|---|---:|---:|
| Mean IoU | 0.410177 | 0.410177 |
| Mean Dice | 0.561410 | 0.561410 |
| Mean runtime per image | 43.64 ms | 68.58 ms |
| Total processing time | 8.82 s | 13.85 s |
| Evaluation wall time | 13.04 s | 16.92 s |

The reported accuracy metrics matched to six decimal places.

The Colab CPU evaluation satisfied the 600-second runtime requirement. Evaluation wall time excludes initial annotation validation and failure visualization export.

Raw configuration hashes differed because Windows used CRLF line endings and Linux used LF line endings. Canonical JSON hashes and configuration parameters matched.

## 9. Automated Validation

The final local automated test execution produced:

- 185 passed.
- 0 failed.
- Execution time: 15.81 seconds.

The master experiment log contains 311 recorded entries.

## 10. Reproducibility Artifacts

- `configs/pipeline_final.json`
- `configs/split_manifest.csv`
- `experiments/experiment_log.csv`
- `experiments/ablation_summary.csv`
- `experiments/noise_robustness_summary.csv`
- `experiments/final_test_summary.csv`
- `experiments/final_test_per_image.csv`
- `experiments/final_test_per_organ.csv`
- `experiments/worst_20_test_images.csv`
- `experiments/colab_cpu_comparison.csv`
- `experiments/colab_cpu_verification.json`
- `docs/failure_analysis.md`

## 11. Conclusion

Phase 4 completed the frozen pipeline evaluation, controlled ablations, robustness experiments, manual failure analysis, and CPU runtime verification.

The system provides a reproducible classical image processing approach without machine learning or deep learning. Its limitations include tissue-dependent segmentation errors, sensitivity to impulse noise, and imperfect instance counting.

The project is intended for educational and research purposes, not clinical diagnosis.