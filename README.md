
# NuInsSeg-DIP | NUCLEUS Research Studio

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Tests](https://img.shields.io/badge/Tests-229%20passed-brightgreen)
![Method](https://img.shields.io/badge/Method-Classical%20DIP-orange)
![Bonuses](https://img.shields.io/badge/Bonuses-5%20implemented-brightgreen)

**CSE281 - Digital Image Processing**

[Live Interactive Demo](https://nucleus-vision.streamlit.app) |
[Final Evaluation](PHASE_4.md) |
[Team Contributions](CONTRIBUTIONS.md)

## Project Highlights

| Metric | Result |
|---|---:|
| NuInsSeg images | 665 |
| Development images | 463 |
| Held-out test images | 202 |
| Held-out mean IoU | 41.02% |
| Held-out mean Dice | 56.14% |
| External dataset mean IoU | 51.46% |
| External dataset mean Dice | 67.70% |
| Colab CPU evaluation time | 16.92 seconds |
| Automated tests passed | 229 |
| Bonus implementations | 5/5 |

## Classical Nuclei Segmentation and Morphological Analysis

A classical Digital Image Processing (DIP) project for CSE281,
focused on automated nuclei segmentation and morphological
analysis in H&E-stained histopathology images.

The project uses classical image processing techniques without
machine learning or deep learning models.

## Project Status

- Phase 1: Problem formulation and project setup completed.
- Phase 2: Exploratory image analysis and baselines completed.
- Phase 3: Algorithm implementation, development experiments,
  pipeline optimization and integration completed.
- Google Colab CPU verification completed.
- Phase 4: Ablation, robustness, held-out evaluation and failure analysis completed.

## Bonus Implementations

All five optional bonus features have been implemented.

| Bonus | Implementation | Result |
|---|---|---|
| Automated testing and CI | Pytest and GitHub Actions | 229 local tests passed |
| Lossless compression | RLE, Huffman, bit packing and PNG | 808 exact reconstructions |
| Public interactive demo | Streamlit Research Studio | Public deployment |
| Performance optimization | Cached frequency masks and FFT optimization | 14.76% pipeline runtime reduction |
| External generalization | MoNuSeg testing dataset | Mean IoU 0.514556 |

### Interactive Research Studio

Explore the public application:

https://nucleus-vision.streamlit.app

Features include:

- Interactive image upload and segmentation.
- Original image and prediction comparison.
- Intermediate pipeline stages.
- Connected-component measurements.
- Research analytics and benchmark comparisons.
- Lossless compression analysis.
- Failure analysis gallery.

### Lossless Compression

All 202 held-out predicted masks were evaluated.

| Method | Overall compression ratio | Storage saving |
|---|---:|---:|
| RLE | 17.13x | 94.16% |
| Binary Huffman | 8.00x | 87.50% |
| Bit packing | 8.00x | 87.50% |
| PNG | 50.21x | 98.01% |

All 808 reconstruction checks passed.

![Compression results](results/bonus/compression/compression_ratio.png)

[Compression documentation](docs/bonus_compression.md)

### Performance Optimization

| Metric | Before | After |
|---|---:|---:|
| Mean pipeline runtime | 47.857 ms | 40.795 ms |
| Mean IoU | 0.410177 | 0.410177 |
| Mean Dice | 0.561410 | 0.561410 |

- Runtime reduction: 14.76%.
- Speedup: 1.173x.
- All 202 held-out outputs remained identical.
- All 396 synthetic equivalence checks passed.

![Runtime comparison](results/bonus/performance/runtime_comparison.png)

[Performance documentation](docs/bonus_performance.md)

### External Dataset Generalization

The frozen pipeline was evaluated on all 14 MoNuSeg
testing images at their native 1000 x 1000 resolution.

No parameter retuning was performed.

| Method | Mean IoU | Mean Dice |
|---|---:|---:|
| Trivial threshold | 0.408483 | 0.570932 |
| Otsu + Opening | 0.382056 | 0.544154 |
| Frozen Pipeline C | 0.514556 | 0.677000 |

![Generalization results](results/bonus/generalization/dataset_comparison.png)

The external dataset is small and differs in resolution,
tissue composition and annotation conventions. These results
support generalization but do not establish universal performance.

[Generalization documentation](docs/bonus_generalization.md)

## Project Objectives

- Segment nuclei from histopathology images.
- Investigate classical image enhancement techniques.
- Compare spatial and frequency-domain filtering methods.
- Evaluate image restoration under synthetic noise.
- Compare edge detection and thresholding algorithms.
- Refine segmentation using mathematical morphology.
- Extract connected-component measurements.
- Evaluate segmentation using reproducible quantitative metrics.

## Dataset

The project uses the NuInsSeg dataset.

| Property | Description |
|---|---|
| Dataset | NuInsSeg |
| Total images | 665 |
| Image resolution | 512 x 512 |
| Image type | RGB H&E histopathology |
| Development set | 463 images |
| Held-out test set | 202 images |
| Ground truth | Manual nuclei annotations |
| Tissue diversity | 31 human and mouse organ types |
| Declared license | CC BY 4.0 |

Dataset source:
https://zenodo.org/records/10518968

Paper DOI:
https://doi.org/10.1038/s41597-024-03117-2

The CC BY 4.0 dataset license was independently verified
through the official Zenodo API.

The raw dataset is not included in the repository.

## Methodology

### Image Enhancement

- Negative transformation
- Log transformation
- Gamma correction
- Contrast stretching
- Histogram equalization
- CLAHE

### Spatial Filtering

- Mean filtering
- Gaussian filtering
- Median filtering
- Laplacian sharpening
- Sobel-based sharpening

### Image Restoration

Noise models:

- Gaussian noise
- Salt and pepper noise

Restoration methods:

- Mean filter
- Gaussian filter
- Median filter
- Min filter
- Max filter
- Midpoint filter
- Alpha-trimmed mean filter

### Frequency Domain Processing

- Discrete Fourier Transform
- Frequency spectrum visualization
- Ideal low-pass and high-pass filtering
- Butterworth low-pass and high-pass filtering
- Gaussian low-pass and high-pass filtering

### Edge Detection

- Roberts
- Prewitt
- Sobel
- Laplacian
- Laplacian of Gaussian response

### Thresholding

- Fixed global thresholding
- Otsu thresholding
- Adaptive mean thresholding
- Adaptive Gaussian thresholding

### Mathematical Morphology

- Erosion
- Dilation
- Opening
- Closing
- Opening followed by closing
- Closing followed by opening
- Hole filling
- Small-object removal
- Connected-component analysis

## Optimized Pipelines

### Pipeline A - Basic Segmentation

Grayscale image
-> Log transformation
-> Inverse Otsu thresholding
-> Binary mask

### Pipeline B - Enhanced Segmentation

Grayscale image
-> Log transformation
-> Ideal low-pass filtering (D0 = 60)
-> Sobel sharpening (strength = 1.0)
-> Adaptive mean thresholding (block = 55, C = 5)
-> Binary mask

### Pipeline C - Complete Segmentation

Grayscale image
-> Log transformation
-> Ideal low-pass filtering (D0 = 60)
-> Sobel sharpening (strength = 1.0)
-> Adaptive mean thresholding (block = 55, C = 5)
-> Opening and closing (5 x 5 elliptical kernel)
-> Hole filling
-> Remove objects smaller than 100 pixels
-> Final binary mask
-> Connected-component measurements

All three pipelines expose connected-component measurements
through the public pipeline interface.

## Evaluation Metrics

Segmentation:

- Intersection over Union (IoU)
- Dice coefficient

Restoration:

- Mean Squared Error (MSE)
- Peak Signal-to-Noise Ratio (PSNR)

Edge detection:

- Boundary precision
- Boundary recall
- Boundary F1-score

Morphological measurements:

- Connected-component count
- Foreground area
- Bounding boxes

Connected components are not necessarily individual nuclei.
Counting performance was evaluated against held-out instance annotations.

## Development Results

All reported segmentation results below are development-set
results calculated on 463 images.

### Historical Baselines

| Method | Mean IoU |
|---|---:|
| Fixed threshold 127 | 0.16648 |
| Otsu + 3x3 opening | 0.34962 |

### Pipeline Optimization Results

| Pipeline | Initial IoU | Optimized IoU | Optimized Dice |
|---|---:|---:|---:|
| A | 0.3337 | 0.395284 | 0.520516 |
| B | 0.2441 | 0.405629 | 0.556754 |
| C | 0.3017 | 0.418696 | 0.569795 |

Pipeline C achieved the highest mean IoU and Dice among
the three optimized A/B/C pipelines.

### Stagewise Experimental Reference

A separate stagewise configuration achieved:

- Mean IoU: 0.444619
- Mean Dice: 0.575707

Its stages are:

Log transformation
-> Ideal low-pass filtering (D0 = 60)
-> Sobel sharpening (strength = 1.0)
-> Inverse Otsu thresholding
-> Elliptical erosion (5 x 5)

This configuration is an experimental reference and is not
identical to optimized Pipeline C.

Pipeline C was frozen before held-out test evaluation.

## Development Verification

All three integrated pipelines reproduced their optimization
IoU and Dice results exactly.

| Pipeline | Processing time | Evaluation wall time | Status |
|---|---:|---:|---|
| A | 6.30 s | 11.38 s | PASS |
| B | 35.02 s | 44.07 s | PASS |
| C | 44.93 s | 53.94 s | PASS |

Total evaluation wall time: 109.39 seconds.

These measurements were obtained on the local Windows machine.
Google Colab CPU runtime verification passed.

## Experiment Summary

- 311 recorded experiment log entries.
- Extensive development experiments and held-out evaluation.
- 48 restoration configurations.
- 229 passing automated tests at the last local test execution.
- 27 documented hand-worked examples.
- 20 generated visualization figures.
- Three verified integrated pipelines.

These results include the final evaluation checkpoint.


## Final Held-Out Test Results

| Metric | Result |
|---|---:|
| Test images | 202 |
| Mean IoU | 0.410177 |
| IoU standard deviation | 0.162268 |
| Mean Dice | 0.561410 |
| Count MAE | 23.262376 |
| Count RMSE | 34.662803 |
| Windows evaluation time | 13.04 s |
| Colab CPU evaluation time | 16.92 s |

The Colab CPU evaluation passed the 600-second
runtime requirement.

Windows and Colab accuracy metrics matched to six
decimal places. Canonical configuration hashes matched.

## Held-Out Baseline Comparison

| Method | Mean IoU |
|---|---:|
| Fixed threshold 127 | 0.167890 |
| Otsu + 3x3 opening | 0.359349 |
| Frozen Pipeline C | 0.410177 |

Pipeline C improved mean IoU by 5.08 percentage points
over the Otsu baseline on the held-out test set.

## Final Evaluation and Documentation

- [Phase 4 results](PHASE_4.md)
- [Dataset license](docs/dataset_license.md)
- [Team contributions](CONTRIBUTIONS.md)
- [Failure analysis](docs/failure_analysis.md)
- [Reproducibility guide](docs/reproducibility.md)
- [Final requirements audit](docs/final_requirements_audit.md)
- [Code quality audit](docs/code_quality_audit.md)
- [Compression bonus](docs/bonus_compression.md)
- [Performance bonus](docs/bonus_performance.md)
- [Generalization bonus](docs/bonus_generalization.md)
- [Results notebook](notebooks/02_results.ipynb)

### Final Evaluation Commands

```bash
python -m src.run_ablation_studies
python -m src.run_noise_robustness
python -m src.evaluate
```

The evaluation command regenerates test outputs.
Preserve the existing manual failure analysis before rerunning it.


## Repository Structure

    nuinsseg-dip/
    |
    |-- .github/workflows/
    |-- .streamlit/
    |-- app/
    |-- benchmarks/
    |-- archive/
    |-- configs/
    |-- data/
    |-- docs/
    |-- experiments/
    |-- notebooks/
    |-- results/
    |   |-- visualizations/
    |   |-- extended_visualizations/
    |   |-- demo_A/
    |   |-- demo_B/
    |   |-- demo_C/
    |-- src/
    |-- tests/
    |-- README.md
    |-- PHASE_3.md
    |-- MILESTONES_1_2.md
    |-- requirements.txt

## Installation

Install the required dependencies:

```bash
python -m pip install -r requirements.txt
```

Download and extract the NuInsSeg dataset into:

    data/raw/NuInsSeg/

## Running the Tests

```bash
python -m pytest tests -v
```

Last recorded result:

    229 passed

## Running the Pipelines

```bash
python -m src.run_pipeline "path/to/image.png" --pipeline A --out results/demo_A
```

```bash
python -m src.run_pipeline "path/to/image.png" --pipeline B --out results/demo_B
```

```bash
python -m src.run_pipeline "path/to/image.png" --pipeline C --out results/demo_C
```

The output includes intermediate images, the final binary
mask, parameters and connected-component measurements.

## Development Verification

```bash
python -m src.run_experiments --author YOUR_NAME
```

The experiment runner checks the historical development
membership before evaluating the optimized pipelines.

The verification summary is saved in:

    experiments/final_development_verification.csv

## Generating Visualizations

```bash
python -m src.generate_visualizations
```

```bash
python -m src.generate_extended_visualizations
```

Figures include:

- Image enhancement comparisons
- Histograms
- Spatial filtering
- Image restoration
- Frequency spectra
- Edge detection
- Thresholding
- Mathematical morphology
- Pipeline intermediate outputs
- Ground-truth comparisons
- Error overlays
- Quantitative performance charts

The original visualization script includes the separate
stagewise experimental reference. The extended visualization
script includes the integrated optimized A/B/C comparison.

## Reproducibility

- Fixed random seed: 42.
- Historical development membership verification.
- Saved optimized JSON configurations.
- Per-image experiment results.
- Master experiment log.
- Automated NumPy and library validation.
- Hand-worked numerical examples.

## Data Leakage Prevention

All parameter selection and optimization are performed using
the development set.

The final Pipeline C configuration was frozen before evaluating the 202 held-out test images. No post-test parameter tuning was performed.

## Limitations

- Classical segmentation is sensitive to staining variation.
- Touching nuclei may be merged.
- Small-object removal may discard valid nuclei.
- Connected-component counts may differ from true instance counts.
- Frequency filtering may introduce ringing or boundary artifacts.
- Development performance does not guarantee test performance.

This project is educational and is not a clinical diagnostic tool.

## Academic Integrity and AI Assistance

AI assistance was used during code development, experiment
design, debugging, documentation and numerical validation.

Team members are responsible for reviewing, understanding,
executing and validating their actual contributions.

Contribution records must reflect work genuinely performed
by each team member.


## Supplemental mandatory evaluation
Run `python -m src.complete_test_evidence` with the original dataset and instance labels available. This exports held-out baseline comparisons and per-image/component measurement tables without overwriting official results. See `docs/final_requirements_audit.md` for verification status.

## Final Deliverables

- [Final Technical Report](report/NuInsSeg_Final_Report.pdf)
- [Final Presentation](report/NUCLEUS_Final_Presentation.pptx)
- [Live Research Studio](https://nucleus-vision.streamlit.app)
