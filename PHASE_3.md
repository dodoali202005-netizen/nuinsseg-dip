# Phase 3 — Pipeline Implementation and Validation

## 1. Checkpoint Overview

- Course: CSE281 — Digital Image Processing
- Project: NuInsSeg Classical Nuclei Segmentation
- Checkpoint: 3 — Stages Working
- Schedule: Weeks 11–12
- Technical status: Implemented and validated
- Individual contribution verification: Pending

The objective of Phase 3 is to implement three end-to-end classical image processing pipelines, validate NumPy implementations against reference libraries, document hand-worked examples, and establish reproducible development experiments.

## 2. Dataset

| Property | Value |
|---|---:|
| Total image-mask pairs | 665 |
| Development images | 463 |
| Held-out test images | 202 |
| Split seed | 42 |
| Image dimensions | 512 × 512 |
| Primary metric | IoU |
| Secondary metrics | Dice and count error |

Development membership is verified against historical baseline records.

The held-out test set has not been evaluated during Phase 3.

## 3. Implemented Processing Methods

### 3.1 Enhancement

- Negative transformation
- Log transformation
- Gamma correction
- Contrast stretching
- Histogram equalization
- CLAHE
- Mean smoothing
- Gaussian smoothing
- Median smoothing
- Laplacian sharpening
- Sobel-based sharpening

### 3.2 Restoration

Noise models:

- Gaussian noise
- Salt-and-pepper noise

Restoration methods:

- Mean filter
- Gaussian filter
- Median filter
- Minimum filter
- Maximum filter
- Midpoint filter
- Alpha-trimmed mean filter

A total of 48 restoration configurations were evaluated, including unprocessed references.

### 3.3 Frequency Domain

- Two-dimensional DFT and inverse DFT
- Centered frequency spectrum
- Ideal low-pass filtering
- Butterworth low-pass filtering
- Gaussian low-pass filtering
- Ideal high-pass emphasis
- Butterworth high-pass emphasis
- Gaussian high-pass emphasis
- Equivalent spatial and frequency-domain filtering

Cutoff frequencies: 10, 30 and 60 frequency bins.

Butterworth order: 2.

### 3.4 Segmentation

- Point detection
- Horizontal line detection
- Vertical line detection
- Diagonal line detection
- Roberts edge detection
- Prewitt edge detection
- Sobel edge detection
- Laplacian edge detection
- Laplacian of Gaussian response
- Fixed global thresholding
- Otsu thresholding
- Adaptive mean thresholding
- Adaptive Gaussian thresholding
- Morphological edge linking

The LoG implementation uses the absolute response rather than zero-crossing detection.

Hough-based detection was not selected because the target nuclei have irregular shapes and are not primarily straight-line structures.

### 3.5 Morphology and Measurements

- Erosion
- Dilation
- Opening
- Closing
- Opening followed by closing
- Closing followed by opening
- Hole filling
- Connecting broken objects
- Small-object removal
- Connected-component labeling
- Object count
- Foreground area
- Bounding boxes

Kernel sizes: 3 × 3, 5 × 5 and 7 × 7.

Kernel shapes: square and ellipse.

Connected-component counts are estimates and do not guarantee correct separation of individual nuclei.

## 4. Optimized Pipeline Architectures

### Pipeline A

Grayscale → Log transformation → Inverse Otsu thresholding → Binary mask → Measurements

### Pipeline B

Grayscale → Log transformation → Ideal low-pass filtering (D0 = 60) → Sobel sharpening (strength = 1.0) → Adaptive mean thresholding (block = 55, C = 5) → Binary mask → Measurements

### Pipeline C

Grayscale → Log transformation → Ideal low-pass filtering (D0 = 60) → Sobel sharpening (strength = 1.0) → Adaptive mean thresholding (block = 55, C = 5) → Opening followed by closing (5 × 5 ellipse) → Hole filling → Small-object removal (minimum area = 100) → Binary mask → Measurements

All three pipelines are accessible through `src/pipeline.py`.

Configuration files:

- `configs/pipeline_A_optimized.json`
- `configs/pipeline_B_optimized.json`
- `configs/pipeline_C_optimized.json`

## 5. Development Performance

| Method | Mean IoU | Mean Dice |
|---|---:|---:|
| Fixed threshold baseline | 0.16648 | — |
| Otsu + opening baseline | 0.34962 | 0.4718 |
| Optimized Pipeline A | 0.395284 | 0.520516 |
| Optimized Pipeline B | 0.405629 | 0.556754 |
| Optimized Pipeline C | 0.418696 | 0.569795 |
| Separate stagewise reference | 0.444619 | 0.575707 |

All three optimized pipelines outperform the historical Otsu baseline on the development set.

Pipeline C achieves the highest mean IoU and Dice among the three integrated pipelines.

The separate stagewise reference uses log transformation, ideal low-pass filtering, Sobel sharpening, inverse Otsu thresholding and 5 × 5 elliptical erosion.

It achieves higher development IoU than Pipeline C and remains a candidate for final configuration selection in Phase 4.

## 6. Count Evaluation

| Pipeline | Count MAE | Count RMSE |
|---|---:|---:|
| A | 472.5400 | 722.4771 |
| B | 139.1037 | 157.6262 |
| C | 23.4946 | 34.3967 |

Ground-truth instance counts were obtained from the modified instance-label masks.

Pipeline C substantially reduces count error compared with Pipelines A and B. However, counting errors remain significant.

Evidence: `experiments/count_evaluation_summary.csv`.

## 7. Spatial-Frequency Equivalence

Mean and Gaussian filters were compared in the spatial and frequency domains using kernel sizes 3, 5 and 7.

All six configurations produced identical rounded output pixels and segmentation masks under matching boundary conditions.

Maximum observed floating-point difference: approximately 5.68 × 10^-13.

Spatial correlation was faster than FFT-based correlation for the tested small kernels on the local computer.

Evidence: `experiments/spatial_frequency_comparison.csv`.

## 8. Point Detection, Line Detection and Edge Linking

Point and directional line masks were implemented and evaluated on the development set.

Morphological edge linking was evaluated using three structuring-element sizes and two shapes.

The best tested edge-linking configuration used a 7 × 7 square kernel.

Mean region IoU improved from approximately 0.3019 without linking to 0.3587 with linking.

However, boundary F1 decreased, indicating a trade-off between region reconstruction and boundary accuracy.

Evidence:

- `experiments/point_line_comparison.csv`
- `experiments/edge_linking_comparison.csv`

## 9. Resolution and Gray-Level Study

Spatial resolutions evaluated:

- 512 × 512
- 256 × 256
- 128 × 128
- 64 × 64

Gray-level configurations:

- 256 levels
- 64 levels
- 16 levels
- 4 levels
- 2 levels

All three pipelines were evaluated using fixed configurations.

Pipeline C maintained relatively stable performance at moderate spatial and gray-level reductions. Severe gray-level quantization substantially reduced segmentation accuracy.

Evidence: `experiments/resolution_comparison.csv`.

## 10. Runtime Analysis

All three pipelines were evaluated on the 463 development images.

| Pipeline | Mean runtime (ms) | P95 runtime (ms) | Total processing (s) |
|---|---:|---:|---:|
| A | 11.521 | 20.539 | 5.334 |
| B | 47.311 | 59.918 | 21.905 |
| C | 57.258 | 75.611 | 26.510 |

Total evaluation wall time: 69.24 seconds.

Main processing bottlenecks:

- Pipeline A: measurements, 54.40%.
- Pipeline B: filtering, 64.64%.
- Pipeline C: filtering, 50.17%.

All accuracy regression checks passed.

These measurements were obtained on a local Windows computer. Google Colab CPU performance remains to be verified.

Evidence:

- `experiments/runtime_pipeline_summary.csv`
- `experiments/runtime_stage_summary.csv`
- `experiments/runtime_environment.json`

## 11. NumPy Implementation Coverage

| Work package | Implemented numerical operations |
|---|---|
| Data and metrics | Gray-level quantization, IoU, Dice, MSE, PSNR |
| Enhancement | Negative, log, gamma, stretching, equalization, spatial correlation |
| Restoration and frequency | Order-statistic filters, spectrum, low-pass filters, FFT correlation |
| Segmentation | Otsu, Sobel, point and directional line responses |
| Morphology | Binary erosion, dilation, opening, closing and edge linking |

Reference validation uses OpenCV, SciPy and analytical numerical examples.

Frequency-domain validation uses SciPy FFT with matching mathematical filter equations.

Not every experimental processing stage uses its standalone NumPy implementation.

Individual implementation ownership must be established through genuine member contributions.

## 12. Automated Validation

Command:

    python -m pytest tests -q

Observed result:

    185 passed in 1.16 seconds

| Test group | Passed |
|---|---:|
| Original tests | 12 |
| NumPy validation | 65 |
| Count metrics | 13 |
| Spatial-frequency equivalence | 14 |
| Point and line detection | 10 |
| Edge linking | 16 |
| Resolution and gray levels | 27 |
| Pipeline timing | 22 |
| Log transformation | 6 |
| Total | 185 |

All recorded tests passed.

The tests establish correctness under the tested conditions, not exhaustive correctness for every possible input.

## 13. Experiment Tracking

Master experiment log:

`experiments/experiment_log.csv`

Recorded fields:

- Run ID
- Date
- Author
- Pipeline
- Stage
- Method
- Parameters
- Random seed
- Processing time
- Development IoU

Current inventory:

- 286 logged experiment runs.
- 132,418 logged image evaluations, including repeated runs.
- 463 development images per logged run.

Final per-run membership reconciliation remains a reproducibility check.

## 14. Visual Evidence

The results directory contains 50 PNG files, including 32 numbered visualization figures and 18 additional images.

The numbered figures cover:

- Enhancement and histograms
- Smoothing and sharpening
- Image restoration
- Frequency filtering and spectra
- Edge detection and linking
- Point and line detection
- Thresholding
- Morphology
- Intermediate pipeline outputs
- Ground-truth comparisons
- Error overlays
- Development performance
- Spatial-frequency equivalence
- Resolution and gray-level studies
- Runtime and accuracy trade-offs

Visualization directories:

- `results/visualizations/`
- `results/extended_visualizations/`

Manual visual-quality review remains necessary.

## 15. Hand-Worked Examples

Mathematical explanations, numerical examples and reference-validation information are documented in:

`docs/hand_worked_examples.md`

Additional examples cover point detection, line detection, edge linking, gray-level quantization, spatial resolution reduction and instance count error.

## 16. Runnable Pipeline

Example command:

    python -m src.run_pipeline "path/to/image.png" --pipeline C --out results/demo_C

The interface accepts a raw image and saves:

- Intermediate processing images
- Final binary segmentation mask
- Configuration parameters
- Connected-component measurements

Development-image demo runs for Pipelines A, B and C completed successfully.

## 17. Phase 3 Requirements Status

| Requirement | Status |
|---|---|
| Three end-to-end pipelines | Implemented and verified |
| Enhancement | Implemented and evaluated |
| Restoration | Implemented and evaluated |
| Frequency processing | Implemented and evaluated |
| Spatial-frequency equivalence | Verified |
| Segmentation | Implemented and evaluated |
| Morphology | Implemented and evaluated |
| Point and line detection | Implemented and evaluated |
| Edge linking | Implemented and evaluated |
| NumPy implementations | Available |
| Numerical validation | 185 tests passed |
| Hand-worked examples | Documented |
| Experiment log | 286 recorded runs |
| Resolution study | Completed |
| Per-stage runtime | Completed locally |
| Intermediate visualizations | Generated |
| Runnable pipeline | Verified locally |
| Individual member contributions | Pending |
| Dataset license verification | Completed in Phase 4; see docs/dataset_license.md |
| Clean repository reproducibility | Colab evaluation verified; see PHASE_4.md |
| Google Colab runtime | Verified in Phase 4 |

## 18. Proposed Team Responsibilities

- Member 1: Technical Lead, Data and Baselines
- Member 2: Enhancement
- Member 3: Restoration and Frequency
- Member 4: Segmentation
- Member 5: Morphology and Evaluation

Each member must contribute at least two NumPy implementations, validation evidence and at least one experiment.

Individual contribution records must reflect actual work, commits and pull requests.

## 19. Remaining Phase 4 Work

- Complete controlled ablation studies.
- Evaluate final-pipeline robustness using three noise levels and three random seeds per level.
- Select and freeze the final pipeline using development data only.
- Evaluate the held-out test set.
- Report final segmentation and counting metrics.
- Inspect at least 20 of the worst test images.
- Categorize failures and propose improvements.
- Verify Google Colab CPU runtime.
- Draft the technical report.

## 20. Phase 5 Work

- Final repository submission
- Technical report
- Presentation slides
- Live demonstration
- Individual technical defense

## 21. Academic Integrity and Limitations

AI assistance was used during implementation, debugging, experiment design, validation and documentation.

All team members must independently understand and verify their contributions.

The project is educational and is not intended for clinical diagnosis.

## 22. Checkpoint Conclusion

Phase 3 technical implementation is substantially complete.

Three integrated pipelines are operational, numerical validation tests pass, and development experiments are documented.

Final administrative closure requires genuine team contributions and repository reproducibility verification.

The held-out test set remains reserved for Phase 4.