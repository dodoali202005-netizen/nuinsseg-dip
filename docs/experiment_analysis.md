
# Experimental Analysis and Results

## 1. Experimental Objectives

The experiments investigate the effectiveness of classical
digital image processing techniques for nuclei segmentation
in histopathology images.

The main objectives are:

- Establish reproducible baseline performance.
- Compare alternative image processing algorithms.
- Investigate the effects of algorithm parameters.
- Identify effective preprocessing and segmentation methods.
- Optimize three different pipeline architectures.
- Analyze quantitative results and failure modes.
- Prevent data leakage during parameter selection.

## 2. Experimental Protocol

| Property | Value |
|---|---|
| Total dataset images | 665 |
| Development images | 463 |
| Held-out test images | 202 |
| Random seed | 42 |
| Primary segmentation metric | Mean IoU |
| Secondary segmentation metric | Mean Dice |
| Restoration metrics | MSE and PSNR |
| Edge metrics | Boundary precision, recall and F1 |
| Machine learning | Not used |

All parameter selection was performed using the development
set.

The historical development membership was verified before
running the comparison and optimization experiments.

The held-out test set remains reserved for final evaluation.

## 3. Experiment Inventory

| Experiment group | Configurations |
|---|---:|
| Baseline re-evaluation | 2 |
| Initial A/B/C pipelines | 3 |
| Intensity enhancement | 7 |
| Spatial smoothing | 10 |
| Sharpening | 7 |
| Initial restoration | 24 |
| Frequency filtering | 19 |
| Edge detection | 5 |
| Thresholding | 24 |
| Mathematical morphology | 42 |
| Pipeline A optimization | 4 |
| Pipeline B optimization | 24 |
| Pipeline C optimization | 36 |
| Integrated pipeline verification | 3 |
| Extended restoration | 24 |
| Total | 234 |

Each configuration was evaluated on 463 development images.

Total image evaluations:

234 x 463 = 108,342

This count includes repeated evaluations and verification
runs. It does not represent 108,342 unique images.

Historical baseline results are reported separately.

## 4. Baseline Experiments

| Method | Mean IoU |
|---|---:|
| Fixed threshold 127 | 0.16648 |
| Otsu + 3x3 opening | 0.34962 |

### Analysis

Fixed thresholding performs poorly because histopathology
images exhibit substantial intensity and staining variation.

Otsu thresholding improves performance by selecting a
threshold based on the image intensity distribution.

Morphological opening removes some small foreground artifacts.

The Otsu baseline provides a stronger reference for
subsequent algorithm comparisons.

## 5. Intensity Enhancement

### Compared Methods

- Original grayscale image
- Negative transformation
- Log transformation
- Gamma correction
- Contrast stretching
- Histogram equalization
- CLAHE

### Results

| Method | Mean IoU |
|---|---:|
| Original | 0.3496 |
| Negative | 0.3496 |
| Log transformation | 0.4112 |
| Gamma correction | 0.3676 |
| Contrast stretching | 0.3510 |
| Histogram equalization | 0.3085 |
| CLAHE | 0.3380 |

### Selected Method

Log transformation.

### Analysis

Log transformation achieved the highest mean IoU among
the tested intensity enhancement configurations.

It expands intensity differences in darker regions and
compresses differences in brighter regions.

The negative transformation produced equivalent
segmentation performance when threshold polarity was
adjusted appropriately.

Histogram equalization and CLAHE did not improve the
selected segmentation metric under the tested settings.

These results do not establish that CLAHE is unsuitable
for every possible parameter configuration.

### Improvement

Baseline IoU: approximately 0.3496

Log-enhanced IoU: approximately 0.4112

Absolute improvement: approximately 6.16 percentage points.

### Evidence

![Enhancement comparison](../results/visualizations/01_enhancement.png)

![Histograms](../results/extended_visualizations/13_histogram_comparison.png)

Results:

experiments/enhancement_comparison.csv

## 6. Spatial Smoothing

### Compared Methods

- No smoothing
- Mean filter
- Gaussian filter
- Median filter

Kernel sizes:

- 3x3
- 5x5
- 7x7

### Results

| Method | 3x3 | 5x5 | 7x7 |
|---|---:|---:|---:|
| Mean | 0.4099 | 0.4104 | 0.4073 |
| Gaussian | 0.4101 | 0.4102 | 0.4104 |
| Median | 0.4093 | 0.4107 | 0.4093 |

No smoothing: 0.4112 mean IoU.

### Selected Configuration

No additional spatial smoothing for the sequential
clean-image experiment.

### Analysis

None of the tested spatial smoothing configurations
improved mean IoU over the unsmoothed reference.

Smoothing may remove useful nuclear boundary details
along with unwanted intensity variations.

The differences are small, and statistical significance
has not been established.

This result applies to the tested clean-image workflow.
It does not imply that smoothing is ineffective for
synthetically degraded images.

### Evidence

![Smoothing](../results/visualizations/02_smoothing.png)

Results:

experiments/smoothing_comparison.csv

## 7. Sharpening

### Compared Methods

- No sharpening
- Laplacian sharpening
- Sobel-based sharpening

Sharpening strengths:

- 0.25
- 0.50
- 1.00

### Results

| Method | Strength | Mean IoU |
|---|---:|---:|
| None | 0 | 0.4112 |
| Laplacian | 0.25 | 0.4145 |
| Laplacian | 0.50 | 0.4165 |
| Laplacian | 1.00 | 0.4136 |
| Sobel | 0.25 | 0.4152 |
| Sobel | 0.50 | 0.4217 |
| Sobel | 1.00 | 0.4272 |

### Selected Configuration

Sobel-based sharpening with strength 1.0.

### Analysis

Sobel-based sharpening achieved the highest mean IoU.

The implementation subtracts a scaled gradient magnitude
from the intensity image to emphasize darker boundary
responses before inverse thresholding.

The tested Sobel configuration improved segmentation
more than the tested Laplacian configurations.

Excessive sharpening may amplify noise and introduce
false boundaries.

### Evidence

![Sharpening](../results/visualizations/03_sharpening.png)

Results:

experiments/sharpening_comparison.csv

## 8. Image Restoration

### Noise Models

Gaussian noise standard deviations:

- 10
- 20
- 30

Salt and pepper noise probabilities:

- 0.01
- 0.03
- 0.05

### Compared Methods

- No restoration
- Mean filter
- Gaussian filter
- Median filter
- Min filter
- Max filter
- Midpoint filter
- Alpha-trimmed mean filter

All restoration filters use a 3x3 neighborhood.

The alpha-trimmed mean removes one minimum and one
maximum value before averaging the remaining values.

The initial and extended restoration experiments use
matching noise seeds and segmentation stages.

Total restoration configurations:

2 noise models x 3 levels x 8 methods = 48

### Best Results

| Noise | Level | Best PSNR | PSNR (dB) | Best IoU method | IoU |
|---|---:|---|---:|---|---:|
| Gaussian | 10 | Mean | 36.7896 | Median | 0.4057 |
| Gaussian | 20 | Mean | 31.4136 | Mean | 0.3701 |
| Gaussian | 30 | Mean | 28.0730 | Mean | 0.3313 |
| Salt and pepper | 0.01 | Median | 44.4982 | Alpha-trimmed | 0.4304 |
| Salt and pepper | 0.03 | Median | 44.3717 | Alpha-trimmed | 0.4319 |
| Salt and pepper | 0.05 | Median | 44.1333 | Alpha-trimmed | 0.4334 |

### Best Dice Results

| Noise | Level | Method | Mean Dice |
|---|---:|---|---:|
| Gaussian | 10 | Min | 0.5401 |
| Gaussian | 20 | Median | 0.5067 |
| Gaussian | 30 | Alpha-trimmed | 0.4696 |
| Salt and pepper | 0.01 | Alpha-trimmed | 0.5575 |
| Salt and pepper | 0.03 | Alpha-trimmed | 0.5611 |
| Salt and pepper | 0.05 | Alpha-trimmed | 0.5660 |

### Gaussian Noise Analysis

Mean filtering achieved the highest mean PSNR at all
three tested Gaussian noise levels.

As noise intensity increased, restoration quality
and the best segmentation IoU decreased.

### Salt and Pepper Noise Analysis

Median filtering achieved the highest mean PSNR at
all three tested impulse noise levels.

Alpha-trimmed mean filtering achieved the highest
mean IoU and Dice at all three levels.

### Important Finding

The best restoration filter according to PSNR is not
necessarily the best filter according to segmentation
IoU or Dice.

Image fidelity and downstream segmentation quality
measure different properties.

The slight increase in alpha-trimmed segmentation IoU
across the tested impulse noise levels does not establish
that adding noise generally improves segmentation.

These experiments evaluate robustness to synthetic
degradation. They are not used as evidence of improved
clean-image pipeline performance.

### Evidence

![Gaussian restoration](../results/extended_visualizations/15_gaussian_restoration.png)

![Impulse noise restoration](../results/extended_visualizations/16_salt_pepper_restoration.png)

![Gaussian metrics](../results/extended_visualizations/17_gaussian_metrics.png)

![Impulse noise metrics](../results/extended_visualizations/18_salt_pepper_metrics.png)

Results:

- experiments/restoration_comparison.csv
- experiments/extended_restoration_comparison.csv
- experiments/combined_restoration_comparison.csv

## 9. Frequency Domain Filtering

### Compared Methods

- Ideal low-pass and high-pass
- Butterworth low-pass and high-pass
- Gaussian low-pass and high-pass
- No frequency filtering

Cutoff frequencies:

- D0 = 10
- D0 = 30
- D0 = 60

Butterworth order: 2.

High-pass experiments use high-frequency emphasis:
the filtered high-frequency response is added to
the original intensity image before clipping.

### Low-pass Results

| Filter | D0 = 10 | D0 = 30 | D0 = 60 |
|---|---:|---:|---:|
| Ideal | 0.3275 | 0.4240 | 0.4341 |
| Butterworth | 0.3380 | 0.4227 | 0.4334 |
| Gaussian | 0.3523 | 0.4204 | 0.4312 |

### High-pass Emphasis Results

| Filter | D0 = 10 | D0 = 30 | D0 = 60 |
|---|---:|---:|---:|
| Ideal | 0.4160 | 0.4082 | 0.4147 |
| Butterworth | 0.4295 | 0.4120 | 0.4183 |
| Gaussian | 0.4296 | 0.4156 | 0.4222 |

No frequency filtering: 0.4272 mean IoU.

### Selected Configuration

Ideal low-pass filter with D0 = 60.

### Analysis

A small cutoff removes a larger range of frequency
components and can suppress useful nuclear details.

The larger tested cutoff preserved more spatial
information while reducing high-frequency components.

Ideal low-pass filtering achieved the highest mean
IoU among the tested frequency configurations.

Butterworth low-pass filtering at D0 = 60 achieved
a very similar result.

No statistical significance claim is made for the
small difference between these filters.

Ideal filtering may produce ringing because of its
abrupt frequency-domain transition.

FFT filtering assumes periodic boundaries and may
produce boundary artifacts.

### Evidence

![Frequency filters](../results/visualizations/05_frequency.png)

![Frequency spectra](../results/extended_visualizations/14_frequency_spectrum_comparison.png)

Results:

experiments/frequency_comparison.csv

## 10. Edge Detection

### Compared Methods

- Roberts
- Prewitt
- Sobel
- Laplacian
- Laplacian of Gaussian

### Evaluation Protocol

Edge responses were normalized and thresholded.

Ground-truth boundaries were extracted from binary masks.

Boundary matching used a tolerance of two pixels.

A common closing, hole-filling and opening procedure
converted edge maps into candidate segmentation masks.

The Laplacian of Gaussian implementation uses the
absolute Laplacian response after Gaussian smoothing,
rather than zero-crossing detection.

### Results

| Method | Precision | Recall | Boundary F1 | Mask IoU |
|---|---:|---:|---:|---:|
| Roberts | 0.2108 | 0.9464 | 0.3130 | 0.2476 |
| Prewitt | 0.2752 | 0.8866 | 0.3929 | 0.3111 |
| Sobel | 0.2712 | 0.8906 | 0.3875 | 0.3086 |
| Laplacian | 0.0902 | 0.9857 | 0.1592 | 0.1757 |
| LoG | 0.1523 | 0.7650 | 0.2330 | 0.1870 |

### Best Edge Detector

Prewitt, according to mean boundary F1.

### Analysis

Prewitt achieved the highest mean boundary F1 among
the tested edge detection configurations.

Laplacian achieved very high recall but low precision,
indicating many detected responses away from the
reference boundaries.

The tested edge-to-region conversion did not outperform
the threshold-based segmentation reference.

Therefore, thresholding was retained as the main
segmentation strategy.

Sobel sharpening and Sobel edge detection are separate
experimental operations and should not be confused.

### Evidence

![Edge detection](../results/visualizations/06_edges.png)

Results:

experiments/edge_comparison.csv

## 11. Thresholding

### Compared Methods

- Fixed global thresholding
- Otsu thresholding
- Adaptive mean thresholding
- Adaptive Gaussian thresholding

Fixed thresholds:

100, 130, 160, 190 and 220.

Adaptive block sizes:

15, 35 and 55.

Adaptive offsets:

2, 5 and 10.

Total configurations:

1 Otsu + 5 fixed + 9 adaptive mean +
9 adaptive Gaussian = 24.

### Best Results by Method

| Method | Parameters | Mean IoU |
|---|---|---:|
| Otsu | Automatic | 0.4341 |
| Fixed global | T = 190 | 0.2947 |
| Adaptive mean | Block 55, C = 5 | 0.4055 |
| Adaptive Gaussian | Block 55, C = 2 | 0.3456 |

### Selected Stagewise Method

Inverse Otsu thresholding.

### Analysis

Otsu achieved the highest mean IoU in the controlled
thresholding comparison.

Adaptive mean thresholding achieved lower mean IoU
but showed lower variability in the selected comparison.

Otsu standard deviation: approximately 0.2409.

Best adaptive mean standard deviation: approximately 0.1597.

Adaptive mean thresholding was retained in Pipelines
B and C to preserve their local-thresholding design.

The stagewise reference retained Otsu thresholding.

### Evidence

![Thresholding](../results/visualizations/07_thresholding.png)

Results:

experiments/threshold_comparison.csv

## 12. Mathematical Morphology

### Compared Operations

- No morphology
- Erosion
- Dilation
- Opening
- Closing
- Opening followed by closing
- Closing followed by opening
- Hole filling
- Small-object removal

Structuring element sizes:

3x3, 5x5 and 7x7.

Structuring element shapes:

- Square
- Ellipse

Minimum object areas:

10, 20, 50 and 100 pixels.

### Selected Results

| Method | Parameters | Mean IoU |
|---|---|---:|
| Erosion | Ellipse 5x5 | 0.4446 |
| Erosion | Square 3x3 | 0.4445 |
| Erosion | Ellipse 3x3 | 0.4429 |
| Opening | Square 7x7 | 0.4406 |
| Opening then closing | Square 7x7 | 0.4386 |
| Small-object removal | Area 100 | 0.4340 |
| Closing then opening | Ellipse 3x3 | 0.4301 |
| None | - | 0.4300 |
| Closing | Ellipse 3x3 | 0.4283 |
| Hole filling | - | 0.4255 |
| Dilation | Ellipse 3x3 | 0.4124 |

### Selected Stagewise Configuration

Erosion using a 5x5 elliptical structuring element.

### Analysis

Erosion achieved the highest mean IoU in the tested
stagewise morphology configurations.

This suggests that reducing foreground extent helped
the tested segmentation masks overlap more accurately
with the reference masks.

The difference between elliptical 5x5 erosion and
square 3x3 erosion is very small.

Erosion may remove valid small nuclei or reduce
their measured areas.

The optimized Pipeline C uses a different morphology
configuration because it starts from adaptive mean
thresholding and follows a different architecture.

### Evidence

![Morphology](../results/visualizations/08_morphology.png)

Results:

experiments/morphology_comparison.csv

## 13. Sequential Stagewise Improvement

| Stage | Mean IoU |
|---|---:|
| Otsu baseline with opening | 0.3496 |
| Log enhancement | 0.4112 |
| Sobel sharpening | 0.4272 |
| Ideal low-pass filtering | 0.4341 |
| Elliptical erosion | 0.4446 |

The frequency filter is applied before Sobel sharpening
in the actual selected processing order.

Final stagewise configuration:

- Log transformation
- Ideal low-pass filter, D0 = 60
- Sobel sharpening, strength = 1.0
- Inverse Otsu thresholding
- Elliptical erosion, 5x5

Mean IoU: 0.444619

Mean Dice: 0.575707

Approximate absolute improvement over the Otsu baseline:

9.50 percentage points.

Approximate relative improvement:

27.17 percent.

This is a sequential development-based parameter search.
It does not guarantee a globally optimal configuration.

### Evidence

![Stagewise results](../results/visualizations/12_quantitative_results.png)

## 14. Pipeline Optimization

The optimization experiments preserve three different
pipeline architectures.

### Pipeline A

Four enhancement configurations were evaluated.

Selected enhancement:

Log transformation.

### Pipeline B

Twenty-four configurations were evaluated using:

- Gaussian, median or ideal low-pass filtering
- Sobel sharpening strengths 0 and 1
- Adaptive block sizes 35 and 55
- Adaptive offsets 2 and 5

Selected configuration:

- Log transformation
- Ideal low-pass filtering, D0 = 60
- Sobel sharpening, strength = 1.0
- Adaptive mean thresholding, block 55, C = 5

### Pipeline C

Thirty-six configurations were evaluated using:

- Erosion, opening or opening followed by closing
- Kernel sizes 3, 5 and 7
- Square and elliptical structuring elements
- Minimum component areas 20 and 100

The best Pipeline B configuration was used as input.

Hole filling was included in all tested C candidates.

Selected configuration:

- Opening followed by closing
- Elliptical 5x5 kernel
- Hole filling
- Minimum object area 100 pixels

### Optimization Results

| Pipeline | Initial IoU | Optimized IoU | Optimized Dice |
|---|---:|---:|---:|
| A | 0.3337 | 0.395284 | 0.520516 |
| B | 0.2441 | 0.405629 | 0.556754 |
| C | 0.3017 | 0.418696 | 0.569795 |

Pipeline B achieved the largest absolute improvement
relative to its initial configuration.

Pipeline C achieved the highest mean IoU and Dice
among the optimized A/B/C architectures.

The separate stagewise reference achieved higher
development IoU than all three optimized pipelines.

### Evidence

![Pipeline optimization](../results/extended_visualizations/20_pipeline_optimization_results.png)

Results:

- experiments/pipeline_A_optimization.csv
- experiments/pipeline_B_optimization.csv
- experiments/pipeline_C_optimization.csv
- experiments/optimized_pipelines_summary.csv

## 15. Integrated Pipeline Verification

The selected configurations were integrated into the
public pipeline interface and evaluated again on all
463 development images.

| Pipeline | IoU difference | Dice difference | Status |
|---|---:|---:|---|
| A | 0 | 0 | PASS |
| B | 0 | 0 | PASS |
| C | 0 | 0 | PASS |

The integrated pipeline results reproduced the
optimization results exactly in the recorded run.

### Runtime

| Pipeline | Processing time | Evaluation wall time |
|---|---:|---:|
| A | 6.30 s | 11.38 s |
| B | 35.02 s | 44.07 s |
| C | 44.93 s | 53.94 s |

Total evaluation wall time: 109.39 seconds.

These measurements were obtained on the local
Windows machine.

They do not establish Google Colab runtime.

Results:

experiments/final_development_verification.csv

## 16. Qualitative Evaluation

The project includes visual comparisons of:

- Original images
- Enhanced images
- Frequency-filtered images
- Edge maps
- Thresholded masks
- Morphologically refined masks
- Ground-truth masks
- Error overlays

Error overlay colors:

- Green: true positives
- Red: false positives
- Blue: false negatives

The best, median-ranked and worst development cases
were selected according to stagewise IoU.

These examples illustrate the range of development
performance and are not held-out test results.

### Evidence

![Complete pipeline](../results/visualizations/09_complete_pipeline.png)

![Development cases](../results/visualizations/11_best_median_worst.png)

![Optimized pipeline comparison](../results/extended_visualizations/19_optimized_pipelines_comparison.png)

## 17. Numerical Validation

The project includes NumPy implementations,
hand-worked examples and automated comparisons
against reference library operations.

Last recorded automated test result:

77 passed.

Hand-worked examples:

27 documented examples.

Reference libraries include OpenCV and SciPy.

Frequency-domain validation compares the NumPy
implementation with a SciPy FFT-based reference
using the same filter equations.

Validation uses matching boundary conditions where
required.

Standalone NumPy operations and experimental
pipelines do not always use the same border policy.

Passing tests support implementation correctness
for the tested cases, but do not prove correctness
for every possible input.

## 18. Reproducibility

Experiment records include:

- Run identifier
- Date
- Author
- Pipeline
- Processing stage
- Method
- Parameters
- Random seed
- Execution time
- Development metric

Per-image results are stored separately.

The master experiment log is:

experiments/experiment_log.csv

Repeated verification runs are retained rather than
replacing historical results.

The optimized parameters are stored in JSON files.

## 19. Limitations and Failure Modes

Potential limitations include:

- Uneven staining and illumination.
- Low foreground-background contrast.
- Touching or overlapping nuclei.
- Fragmented thresholded regions.
- False foreground structures.
- Removal of valid small nuclei.
- Morphological merging of nearby nuclei.
- Frequency-domain ringing.
- Sensitivity to parameter selection.

Connected-component counts are not equivalent to
verified instance-level nuclei counts.

The current results establish binary segmentation
performance, not validated instance separation.

Small differences between algorithms have not been
tested for statistical significance.

The experiments use a restricted parameter search
and do not guarantee a globally optimal solution.

## 20. Main Conclusions

1. Log transformation was the strongest tested
   intensity enhancement configuration.

2. Additional spatial smoothing did not improve
   the selected clean-image reference.

3. Sobel-based sharpening improved segmentation IoU.

4. Mean filtering achieved the highest PSNR for
   the tested Gaussian noise levels.

5. Median filtering achieved the highest PSNR for
   the tested salt and pepper noise levels.

6. Alpha-trimmed filtering achieved the highest
   segmentation IoU and Dice for the tested salt
   and pepper noise levels.

7. Ideal low-pass filtering with D0 = 60 achieved
   the highest IoU in the frequency comparison.

8. Prewitt achieved the highest boundary F1 among
   the tested edge detectors.

9. Otsu achieved the highest IoU in the controlled
   thresholding comparison.

10. Elliptical 5x5 erosion achieved the highest IoU
    in the stagewise morphology comparison.

11. Pipeline C achieved the highest IoU and Dice
    among the optimized A/B/C architectures.

12. The separate stagewise reference achieved the
    highest reported development IoU.

13. Restoration fidelity and segmentation quality
    should be evaluated separately.

## 21. Remaining Work

- Complete the final course requirements audit.
- Verify Google Colab CPU runtime.
- Verify dataset licensing independently.
- Complete remaining numerical validation gaps.
- Confirm work-package implementation coverage.
- Evaluate instance-level counting if required.
- Document actual team member contributions.
- Perform the required ablation studies.
- Freeze the final configuration using development data.
- Evaluate the held-out test set only after selection.

No held-out test performance is claimed in this document.
## Nuclei Count Evaluation

### Evaluation Methodology

Nuclei counting was evaluated on all 463 development images using the modified instance label masks provided by NuInsSeg (`label masks modify`).

The reference count was calculated as the number of unique non-zero instance IDs. Predicted counts were obtained using 8-connected component analysis of the final binary segmentation masks.

All three optimized pipelines were evaluated without changing their selected configurations.

### Quantitative Results

| Metric | Pipeline A | Pipeline B | Pipeline C |
|---|---:|---:|---:|
| Count MAE | 472.5400 | 139.1037 | 23.4946 |
| Count RMSE | 722.4771 | 157.6262 | 34.3967 |
| Count Bias | +471.4168 | +138.8186 | +7.2786 |
| Mean IoU | 0.395284 | 0.405629 | 0.418696 |
| Mean Dice | 0.520516 | 0.556754 | 0.569795 |
| Evaluation Time (s) | 8.23 | 19.06 | 22.66 |

### Results Interpretation

Pipeline C achieved the lowest counting error among the three optimized pipelines.

Compared with Pipeline A, Pipeline C reduced the mean absolute counting error by approximately 95.03%. Compared with Pipeline B, it reduced the error by approximately 83.11%.

The results support the importance of morphological post-processing, hole filling, and small object removal in reducing excessive connected components and improving nuclei counting.

For Pipeline C:

- Mean reference count: 46.4341 nuclei per image.
- Mean predicted count: 53.7127 nuclei per image.
- Mean absolute count error: 23.4946.
- Median absolute count error: 14.
- Mean signed count error: +7.2786.

### Limitations

Connected component counting cannot reliably distinguish touching or overlapping nuclei. Fragmented nuclei and false-positive regions may also produce overcounting.

Although Pipeline C substantially improved counting accuracy, its remaining absolute counting error is significant. Therefore, the method should not be considered suitable for clinical use without further validation.

### Reproducibility

Evaluation script: `src/run_count_evaluation.py`

Output files:

- `experiments/count_evaluation_A.csv`
- `experiments/count_evaluation_B.csv`
- `experiments/count_evaluation_C.csv`
- `experiments/count_evaluation_summary.csv`

A total of 1,389 pipeline-image evaluations were performed exclusively on the development set.

Regression checks confirmed that the mean IoU and Dice results remained unchanged after refactoring. The held-out test set was not evaluated during this experiment.

The reported execution times were measured locally and do not constitute verification of the Google Colab runtime requirement.
## Spatial vs Frequency Domain Filtering Equivalence

### Objective

This experiment validates the convolution theorem by comparing equivalent spatial-domain and frequency-domain filtering implementations under identical boundary conditions.

### Experimental Setup

- Dataset: 463 development images.
- Filters: Mean and Gaussian.
- Kernel sizes: 3×3, 5×5, and 7×7.
- Boundary condition: Reflect-101 padding.
- Spatial implementation: NumPy correlation.
- Frequency implementation: FFT multiplication followed by inverse FFT and valid-region extraction.
- Total paired comparisons: 2,778.
- Total filtering operations: 5,556.

Both implementations used identical preprocessing and downstream segmentation stages.

### Quantitative Results

| Filter | Kernel | Spatial Time (ms) | Frequency Time (ms) | Mean IoU | Mean Dice |
|---|---|---:|---:|---:|---:|
| Mean | 3×3 | 7.42 | 38.37 | 0.439203 | 0.572506 |
| Mean | 5×5 | 12.88 | 31.89 | 0.441657 | 0.572148 |
| Mean | 7×7 | 17.13 | 64.75 | 0.439846 | 0.569875 |
| Gaussian | 3×3 | 7.47 | 38.84 | 0.438816 | 0.572943 |
| Gaussian | 5×5 | 13.11 | 32.44 | 0.440040 | 0.572242 |
| Gaussian | 7×7 | 25.07 | 91.38 | 0.441497 | 0.572202 |

The spatial and frequency implementations achieved identical IoU and Dice scores for every tested configuration.

### Numerical Equivalence

- Maximum floating-point difference: 5.6843 × 10⁻¹³.
- Identical quantized image outputs: 100%.
- Identical segmentation masks: 100%.
- Quantized pixel MSE: 0.
- Quantized pixel PSNR: Infinity.

Numerical stabilization was applied before conversion to uint8 to prevent floating-point rounding differences.

### Performance Analysis

Spatial filtering was approximately 2.47 to 5.20 times faster than frequency-domain filtering for the tested kernel sizes.

The additional computational overhead of FFT operations and padding makes frequency-domain filtering less efficient for these particular small kernels and implementations.

However, these findings should not be generalized to larger kernels or alternative optimized implementations.

### Segmentation Performance

The Mean 5×5 filter achieved the highest mean IoU of 0.441657 within this experiment.

The Gaussian 3×3 filter achieved the highest mean Dice score of 0.572943.

The previously selected stage-wise configuration using ideal low-pass filtering achieved a higher mean IoU of 0.444619. Therefore, the existing optimized pipeline configurations were not modified.

### Validation and Reproducibility

Fourteen additional automated tests were implemented, increasing the total number of passing tests to 104.

Implementation files:

- `src/frequency.py`
- `src/enhancement.py`
- `src/run_spatial_frequency_comparison.py`
- `src/log_spatial_frequency_results.py`
- `src/generate_equivalence_visualizations.py`
- `tests/test_frequency_equivalence.py`

Results:

- `experiments/spatial_frequency_comparison.csv`
- Individual paired comparison CSV files.
- Twelve additional experiment log entries.

Visualizations:

- `results/extended_visualizations/21_spatial_frequency_runtime.png`
- `results/extended_visualizations/22_spatial_frequency_equivalence.png`

### Limitations

Runtime measurements were obtained on the local development machine and represent filtering operations only, rather than complete pipeline execution.

The experiment compares equivalent linear filtering implementations and does not imply that arbitrary radial frequency filters are identical to finite spatial kernels.

The held-out test set was not evaluated.


---

## Point and Line Detection Study

### Objective

Evaluate whether point detection and directional
line detection are suitable for nuclei segmentation.

### Experimental Setup

- Development images: 463
- Enhancement: logarithmic transformation
- Frequency filter: Ideal low-pass, D0 = 60
- Response thresholding: Otsu
- Boundary tolerance: 2 pixels
- Padding: Reflect-101
- Test set: Not evaluated

### Results

| Method | Boundary F1 | IoU | Dice |
|---|---:|---:|---:|
| Point | 0.1203 | 0.0989 | 0.1608 |
| Horizontal | 0.1026 | 0.0883 | 0.1456 |
| Vertical | 0.1055 | 0.0944 | 0.1546 |
| Diagonal 45 | 0.1754 | 0.1881 | 0.2961 |
| Diagonal 135 | 0.1755 | 0.1890 | 0.2971 |
| Combined Lines | 0.0891 | 0.0474 | 0.0819 |

### Analysis

Diagonal 135 achieved the highest IoU and
Boundary F1 among the tested point and line
detectors.

However, its mean boundary precision was only
0.1005, despite a mean recall of 0.9843.

The results suggest that these detectors produce
many irrelevant responses and are less suitable
for reconstructing complete nuclei regions.

Nuclei have irregular, approximately circular
or elliptical boundaries rather than exclusively
straight-line structures.

The tested point and line detectors were therefore
not selected for the optimized pipelines.

Hough transform was not selected because detecting
parametric lines or circles is not the primary
objective of this binary segmentation task.

### Validation

Point detection and four directional line
detectors were implemented using NumPy correlation.

Ten automated tests validated the implementations
against OpenCV and synthetic hand-worked examples.

### Reproducibility

- src/segmentation.py
- src/run_point_line_comparison.py
- tests/test_point_line_detection.py
- experiments/point_line_comparison.csv
- results/extended_visualizations/23_point_line_detection.png

---

## Edge Linking and Connecting Broken Objects

### Objective

Investigate whether morphological closing can
connect fragmented edges and improve the
reconstruction of nuclei regions.

### Experimental Setup

- Development images: 463
- Enhancement: logarithmic transformation
- Frequency filter: Ideal low-pass, D0 = 60
- Edge detector: Prewitt
- Kernel sizes: 3, 5 and 7
- Kernel shapes: Square and discrete disk
- Linking operation: Morphological closing
- Linking padding: Constant zero
- Boundary tolerance: 2 pixels
- Reconstruction: Hole filling followed by
  3x3 elliptical opening
- Test set: Not evaluated

### Results

| Method | Size | Boundary F1 | IoU | Dice |
|---|---:|---:|---:|---:|
| No linking | - | 0.3929 | 0.3019 | 0.4424 |
| Square | 3 | 0.3855 | 0.3280 | 0.4679 |
| Disk | 3 | 0.3889 | 0.3176 | 0.4577 |
| Square | 5 | 0.3698 | 0.3504 | 0.4870 |
| Disk | 5 | 0.3795 | 0.3377 | 0.4764 |
| Square | 7 | 0.3487 | 0.3587 | 0.4912 |
| Disk | 7 | 0.3631 | 0.3510 | 0.4872 |

### Connected Edge Components

| Configuration | Mean components |
|---|---:|
| No linking | 600.50 |
| Square 3 | 382.49 |
| Disk 3 | 467.02 |
| Square 5 | 239.26 |
| Disk 5 | 334.71 |
| Square 7 | 162.29 |
| Disk 7 | 252.90 |

### Best Configuration

- Method: Morphological closing
- Kernel: 7x7 square
- Mean IoU: 0.358678
- Mean Dice: 0.491173
- Mean Boundary F1: 0.348740

### Analysis

The best linking configuration improved mean
IoU from approximately 0.3019 to 0.3587.

This corresponds to an improvement of approximately
5.68 percentage points, or 18.8 percent relative
to the no-linking configuration.

The mean number of connected edge components
decreased by approximately 73 percent.

However, Boundary F1 decreased as the kernel
size increased.

This suggests a trade-off between boundary
localization and region reconstruction.

Larger kernels can connect fragmented boundaries
but may also incorrectly merge neighboring nuclei.

Connected edge component counts must not be
interpreted as ground-truth nuclei counts.

### Pipeline Decision

Although edge linking improved the tested
edge-based segmentation approach, its best
IoU remained below the optimized threshold-based
pipelines.

| Configuration | Mean IoU |
|---|---:|
| Best edge linking | 0.3587 |
| Optimized Pipeline A | 0.3953 |
| Optimized Pipeline B | 0.4056 |
| Optimized Pipeline C | 0.4187 |
| Best stagewise configuration | 0.4446 |

The existing optimized pipelines were retained.

### Validation

Morphological closing was implemented using
NumPy dilation followed by NumPy erosion.

Sixteen automated tests validated:

- Agreement with OpenCV using identical kernels.
- Agreement under identical zero-padding rules.
- Connection of nearby fragments.
- Preservation of sufficiently distant fragments.
- Empty masks.
- Identity kernels.
- Invalid parameters.

The disk-shaped NumPy kernel is not assumed
to be identical to every OpenCV elliptical kernel.

### Reproducibility

- src/morphology.py
- src/segmentation.py
- src/run_edge_linking_comparison.py
- tests/test_edge_linking.py
- experiments/edge_linking_comparison.csv
- results/extended_visualizations/24_edge_linking_comparison.png
- results/extended_visualizations/25_edge_linking_metrics.png

All experiments in this section used only
the development set.

---

## Spatial Resolution and Gray-Level Study

### Objective

Evaluate the robustness of the three optimized
pipelines under controlled reductions in spatial
resolution and gray-level resolution.

### Experimental Setup

- Development images: 463
- Pipelines: A, B and C
- Original resolution: 512x512
- Original gray levels: 256
- Pipeline parameters: Fixed
- Configurations per pipeline: 8
- Total experiments: 24
- Total image evaluations: 11,112
- Test set: Not evaluated

### Spatial Resolution Method

Images were downsampled using INTER_AREA
and upsampled to their original dimensions
using INTER_LINEAR.

The original ground-truth masks were preserved.

This evaluates the effect of losing spatial
information while maintaining the original
pipeline input dimensions.

### Spatial Resolution Results

| Resolution | Pipeline A IoU | Pipeline B IoU | Pipeline C IoU |
|---|---:|---:|---:|
| 512x512 | 0.3953 | 0.4056 | 0.4187 |
| 256x256 | 0.4045 | 0.4072 | 0.4179 |
| 128x128 | 0.4049 | 0.4085 | 0.4153 |
| 64x64 | 0.3839 | 0.3991 | 0.4007 |

### Spatial Resolution Dice Results

| Resolution | Pipeline A | Pipeline B | Pipeline C |
|---|---:|---:|---:|
| 512x512 | 0.5205 | 0.5568 | 0.5698 |
| 256x256 | 0.5296 | 0.5585 | 0.5692 |
| 128x128 | 0.5300 | 0.5604 | 0.5670 |
| 64x64 | 0.5106 | 0.5525 | 0.5529 |

### Spatial Resolution Analysis

Pipeline C achieved the highest mean IoU
at every tested spatial resolution.

Pipeline B experienced the smallest relative
IoU reduction at 64x64.

Pipelines A and B showed slight improvements
at moderate resolution reductions.

A possible explanation is the smoothing effect
introduced by downsampling and upsampling.

However, severe spatial degradation removes
important nuclei details.

### Gray-Level Quantization Method

Uniform quantization was applied using:

Q(x) = round(x * (L - 1) / 255)

y = round(255 * Q(x) / (L - 1))

where L represents the number of gray levels.

The image dimensions and uint8 representation
were preserved.

### Gray-Level Results

| Gray Levels | Pipeline A IoU | Pipeline B IoU | Pipeline C IoU |
|---|---:|---:|---:|
| 256 | 0.3953 | 0.4056 | 0.4187 |
| 64 | 0.3896 | 0.4042 | 0.4169 |
| 16 | 0.3555 | 0.3835 | 0.4081 |
| 4 | 0.1771 | 0.1520 | 0.1548 |
| 2 | 0.1656 | 0.0279 | 0.0261 |

### Gray-Level Dice Results

| Gray Levels | Pipeline A | Pipeline B | Pipeline C |
|---|---:|---:|---:|
| 256 | 0.5205 | 0.5568 | 0.5698 |
| 64 | 0.5142 | 0.5556 | 0.5681 |
| 16 | 0.4810 | 0.5359 | 0.5614 |
| 4 | 0.2618 | 0.2177 | 0.2184 |
| 2 | 0.2656 | 0.0505 | 0.0474 |

### Gray-Level Analysis

Pipeline C retained approximately 97.47 percent
of its original IoU at 16 gray levels.

Severe quantization caused substantial performance
degradation in all three pipelines.

Pipeline A performed better than B and C at
4 and 2 gray levels, although its absolute
segmentation performance remained poor.

The results demonstrate the importance of
intensity information for nuclei segmentation.

### Image Quality Results

| Degradation | Mean MSE | Mean PSNR (dB) |
|---|---:|---:|
| Original | 0.0000 | Infinity |
| Spatial 256 | 2.5063 | 44.3504 |
| Spatial 128 | 6.1226 | 40.3506 |
| Spatial 64 | 13.0150 | 37.3963 |
| Gray 64 | 1.5173 | 46.3204 |
| Gray 16 | 24.7728 | 34.2147 |
| Gray 4 | 473.3173 | 22.2197 |
| Gray 2 | 8313.2510 | 9.2438 |

MSE and PSNR were calculated between the
original and degraded input images.

These measurements are independent of the
segmentation pipeline.

### Regression Verification

All three original-image configurations
reproduced the previously verified mean IoU
within a tolerance of 1e-6.

- Pipeline A: PASS
- Pipeline B: PASS
- Pipeline C: PASS

### Limitations

- Spatial degradation was simulated digitally.
- Quantization does not represent every possible
  real-world acquisition problem.
- Pipeline parameters were not retuned.
- Processing time excludes image loading
  and degradation.
- Predicted component counts alone do not
  establish counting accuracy.
- The visualizations illustrate one development
  image rather than the complete dataset.
- No held-out test images were evaluated.

### Pipeline Decision

The existing optimized configurations were
retained.

Pipeline C achieved the strongest absolute
performance under moderate spatial and
gray-level degradation.

Pipeline A was more resistant to extreme
gray-level quantization.

### Reproducibility

- src/data.py
- tests/test_resolution_gray_levels.py
- src/run_resolution_comparison.py
- src/generate_resolution_visualizations.py
- experiments/resolution_comparison.csv
- results/extended_visualizations/26_spatial_resolution.png
- results/extended_visualizations/27_gray_level_resolution.png
- results/extended_visualizations/28_resolution_metrics.png
- results/extended_visualizations/29_resolution_image_quality.png

## Per-Stage Runtime Analysis

### Experimental Setup

Runtime measurements were performed on all 463 development images using the optimized configurations of Pipelines A, B, and C.

Python's `time.perf_counter()` was used to measure each processing stage. Three warm-up runs were performed before evaluating each pipeline.

The processing time includes configuration loading, image processing, object measurements, and internal overhead. Image loading and evaluation metrics were measured separately.

The held-out test set was not evaluated.

### Overall Runtime Results

| Metric | Pipeline A | Pipeline B | Pipeline C |
|---|---:|---:|---:|
| Mean IoU | 0.395284 | 0.405629 | 0.418696 |
| Mean Dice | 0.520516 | 0.556754 | 0.569795 |
| Mean runtime (ms) | 11.521 | 47.311 | 57.258 |
| Median runtime (ms) | 9.741 | 47.164 | 55.960 |
| P95 runtime (ms) | 20.539 | 59.918 | 75.611 |
| Total processing (s) | 5.334 | 21.905 | 26.510 |
| Evaluation wall time (s) | 10.208 | 27.251 | 31.782 |

### Per-Stage Mean Runtime (ms)

| Stage | Pipeline A | Pipeline B | Pipeline C |
|---|---:|---:|---:|
| Configuration | 0.321 | 0.383 | 0.376 |
| Enhancement | 4.586 | 5.104 | 4.777 |
| Filtering | N/A | 30.580 | 28.726 |
| Sharpening | N/A | 5.836 | 5.536 |
| Thresholding | 0.305 | 0.688 | 0.742 |
| Morphology | N/A | N/A | 0.827 |
| Hole filling | N/A | N/A | 8.957 |
| Small object removal | N/A | N/A | 3.833 |
| Measurements | 6.268 | 4.665 | 3.203 |
| Overhead | 0.040 | 0.054 | 0.280 |

### Bottleneck Analysis

- Pipeline A: object measurements account for 54.40% of processing time.
- Pipeline B: frequency-domain filtering accounts for 64.64%.
- Pipeline C: frequency-domain filtering accounts for 50.17%, followed by hole filling at 15.64%.

Pipeline A provides the fastest processing, while Pipeline C achieves the highest mean IoU and Dice among the three integrated pipelines.

Pipeline C requires approximately 21% more processing time than Pipeline B, illustrating the accuracy-runtime trade-off.

### Regression Validation

All three pipelines reproduced their previous development-set mean IoU and Dice values within the specified numerical tolerance.

The runtime instrumentation preserves the existing pipeline API and does not intentionally modify the image-processing algorithms.

### Limitations

The measurements were obtained on a local Windows computer. Runtime depends on hardware, software versions, image content, and system workload.

The results do not constitute verification of the Google Colab runtime requirement.

Final pipeline selection and held-out test evaluation remain reserved for Phase 4.

### Reproducibility

Scripts:

- `src/run_runtime_analysis.py`
- `src/generate_runtime_visualizations.py`

Results:

- `experiments/runtime_pipeline_summary.csv`
- `experiments/runtime_stage_summary.csv`
- `experiments/runtime_environment.json`

Figures:

- `results/extended_visualizations/30_runtime_comparison.png`
- `results/extended_visualizations/31_runtime_stage_breakdown.png`
- `results/extended_visualizations/32_accuracy_runtime_tradeoff.png`