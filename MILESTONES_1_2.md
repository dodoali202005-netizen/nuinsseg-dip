
# CSE281 - Milestones 1 and 2

## Milestone 1 - Topic Settled

### 1. Problem Statement

A pathology teaching laboratory needs an automated method
for identifying nuclei in H&E-stained histopathology images
without manually tracing every nucleus.

The project investigates classical digital image processing
techniques for generating binary nuclei masks and extracting
connected-component measurements.

Missed nuclei may underestimate cellularity, while false
detections may overestimate cellularity.

The project is educational and is not a clinical diagnostic
system.

### 2. Project Objectives

- Segment nuclei from histopathology images.
- Investigate classical image processing techniques.
- Compare alternative segmentation pipelines.
- Extract foreground area and connected-component measurements.
- Evaluate predictions against manual ground-truth masks.
- Establish a reproducible experimental workflow.

No machine learning or deep learning models are used.

### 3. Input and Output

| Property | Description |
|---|---|
| Input | RGB H&E histopathology image |
| Resolution | 512 x 512 pixels |
| Input data type | uint8 |
| Intensity range | 0-255 |
| Processing representation | Grayscale |
| Primary output | Boolean nuclei mask |
| Secondary output | Connected-component measurements |
| Measurements | Count, area and bounding boxes |
| Ground truth | Manual nuclei annotations |

Connected-component counts are not necessarily equivalent
to individual nucleus counts.

### 4. Dataset Selection

Dataset: NuInsSeg.

Source:
https://zenodo.org/records/10518968

Paper DOI:
https://doi.org/10.1038/s41597-024-03117-2

| Dataset property | Value |
|---|---|
| Total images | 665 |
| Development images | 463 |
| Held-out test images | 202 |
| Tissue diversity | 31 human and mouse organ types |
| Image resolution | 512 x 512 |
| Declared license | CC BY 4.0 |

The dataset contains real histopathology images with
manual nuclei annotations.

The declared license is recorded in the dataset
documentation. Independent verification remains pending.

### 5. Dataset Suitability

| Criterion | Assessment |
|---|---|
| Dataset size | 665 images |
| Ground-truth availability | Manual nuclei masks |
| Object-background separation | Required |
| Real-world image challenges | Present |
| Classical DIP applicability | Suitable |
| Machine learning requirement | None |
| Local execution feasibility | Demonstrated |
| Colab execution feasibility | Verification pending |

Real-world challenges include:

- Uneven staining.
- Low foreground-background contrast.
- Touching nuclei.
- Tissue artifacts.
- Out-of-focus regions.
- Variation across organs.

### 6. Evaluation Metrics

Primary metric:

Intersection over Union (IoU).

IoU = TP / (TP + FP + FN)

IoU penalizes both missed foreground pixels and false
foreground predictions.

Pixel accuracy alone may be misleading when background
pixels dominate the image.

Secondary metric:

Dice = 2TP / (2TP + FP + FN)

Additional experimental metrics:

- Mean Squared Error.
- Peak Signal-to-Noise Ratio.
- Boundary precision.
- Boundary recall.
- Boundary F1-score.
- Connected-component measurements.

Absolute instance-count error remains a separate
evaluation task requiring suitable instance annotations.

### 7. Proposed Team Structure

The five-member structure combines the technical lead
and data/baseline responsibilities.

| Member | Work package |
|---|---|
| Member 1 | Technical Lead, Data and Baselines |
| Member 2 | Enhancement |
| Member 3 | Restoration and Frequency |
| Member 4 | Segmentation |
| Member 5 | Morphology and Evaluation |

Actual member names, implementation ownership,
experiments and contributions must be documented
according to work genuinely performed.

---

## Milestone 2 - Baselines Ready

### 8. Exploratory Image Analysis

The exploratory analysis investigates:

- Foreground-background intensity differences.
- Histogram distributions.
- Staining variation across organs.
- Uneven illumination.
- Frequency-domain characteristics.
- Spatial resolution.
- Gray-level resolution.
- Ground-truth mask properties.

The analysis is documented in the existing notebooks
and associated figures.

### 9. Key Exploratory Finding

The archived exploratory analysis reported that
65.5 percent of development images have a
foreground-background mean intensity gap below 30.

This finding motivated investigation of contrast
enhancement and adaptive segmentation methods.

CLAHE was identified as a candidate technique,
not as a proven optimal enhancement method.

Subsequent Phase 3 experiments identified log
transformation as the strongest tested enhancement
configuration according to development IoU.

### 10. Dataset Organization

Expected dataset location:

    data/raw/NuInsSeg/

The data-loading implementation discovers tissue
images and their corresponding binary masks.

Subsequent development runs verified 665 image-mask
pairs and confirmed the historical development
membership of 463 images.

The split manifest is stored in:

    configs/split_manifest.csv

The raw dataset is not bundled with the repository.

### 11. Data Split Protocol

| Split | Images | Purpose |
|---|---:|---|
| Development | 463 | Experiments and parameter selection |
| Held-out test | 202 | Final evaluation |
| Total | 665 | Complete dataset |

Random seed: 42.

All subsequent optimization experiments use the
development set.

The held-out test set remains reserved until the
final configuration is selected and frozen.

### 12. Baseline Methods

#### Baseline 1 - Fixed Threshold

A fixed intensity threshold of 127 is used to
generate a binary segmentation mask.

Identifier:

    trivial_t127

This method establishes a simple reference without
image-specific threshold adaptation.

#### Baseline 2 - Otsu with Morphological Opening

Otsu thresholding automatically selects a threshold
from the image intensity distribution.

A 3x3 morphological opening is applied to reduce
small foreground artifacts.

Identifier:

    otsu_open3

### 13. Historical Baseline Results

| Method | Mean IoU | Population Std |
|---|---:|---:|
| Fixed threshold 127 | 0.16648 | 0.12655 |
| Otsu + 3x3 opening | 0.34962 | 0.23617 |

Both methods were evaluated on 463 development images.

Otsu with morphological opening provides the
stronger historical baseline.

The relatively large standard deviations indicate
substantial performance variation across images.

### 14. Baseline Reproducibility

The baseline experiments were subsequently repeated
using the verified local dataset.

The recorded rounded re-evaluation results were:

| Method | Mean IoU | Std |
|---|---:|---:|
| Fixed threshold 127 | 0.166 | 0.127 |
| Otsu + 3x3 opening | 0.350 | 0.236 |

The results agree with the historical baseline
values at the reported precision.

Historical results:

    experiments/baselines_dev.csv

Re-evaluation results:

    experiments/baselines_dev_recheck.csv

### 15. Initial Pipeline Design

The initial design investigated three architectures.

Pipeline A:

Grayscale -> contrast stretching -> Otsu -> mask.

Pipeline B:

Grayscale -> CLAHE -> Gaussian smoothing ->
adaptive Gaussian thresholding -> mask.

Pipeline C:

Pipeline B -> morphological opening and closing ->
hole filling -> small-object removal ->
connected-component measurements.

These architectures represented initial hypotheses.

Their parameters were subsequently evaluated and
optimized during Phase 3.

### 16. Transition to Phase 3

The exploratory findings and baseline experiments
motivated investigation of:

- Alternative intensity transformations.
- Spatial smoothing and sharpening.
- Noise restoration.
- Frequency-domain filtering.
- Edge detection.
- Global and adaptive thresholding.
- Mathematical morphology.

The initial pipeline configurations are preserved in:

    archive/initial_pipelines/

The optimized architectures and experimental results
are documented separately in:

- PHASE_3.md
- docs/pipeline_design.md
- docs/experiment_analysis.md

### 17. Subsequent Development Results

The following results were obtained during Phase 3
and are included here for historical context.

| Method | Mean Development IoU |
|---|---:|
| Fixed threshold baseline | 0.16648 |
| Otsu baseline | 0.34962 |
| Optimized Pipeline A | 0.395284 |
| Optimized Pipeline B | 0.405629 |
| Optimized Pipeline C | 0.418696 |
| Separate stagewise reference | 0.444619 |

These are development-set results, not final
held-out test results.

### 18. Verification Status

| Item | Status |
|---|---|
| Problem formulation | Completed |
| Dataset selection | Completed |
| Local dataset pairing | Verified |
| Development membership | Verified |
| Evaluation metric selection | Completed |
| Exploratory image analysis | Documented |
| Historical baselines | Available |
| Baseline re-evaluation | Completed |
| Initial pipeline design | Completed |
| Dataset license verification | Pending |
| Google Colab CPU runtime | Pending |
| Individual team contributions | Pending verification |
| Instance-level counting accuracy | Pending |
| Held-out test evaluation | Reserved |

### 19. Academic Integrity

AI assistance was used during project development,
debugging, experimental design and documentation.

Team members are responsible for understanding and
validating their implementations and experiments.

Individual contribution records must reflect
actual work performed.

### 20. Conclusion

Milestones 1 and 2 established the problem definition,
dataset, evaluation protocol, exploratory analysis,
baseline performance and initial pipeline designs.

These foundations supported the subsequent Phase 3
implementation and optimization experiments.

The held-out test set remains reserved for final
evaluation.

The project is intended for educational purposes.
