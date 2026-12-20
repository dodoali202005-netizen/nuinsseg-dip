
# Hand-worked Examples and Numerical Validation

## NuInsSeg — Classical Digital Image Processing
## CSE281 — Phase 3

## 1. Introduction

This document presents numerical examples for the
classical digital image processing algorithms
implemented in the NuInsSeg project.

The objectives are:

- Demonstrate the mathematical foundations.
- Verify NumPy implementations.
- Compare results with OpenCV and SciPy.
- Document numerical rounding and border handling.
- Improve reproducibility and explainability.

All historical Phase 3 tests passed; see Section 36 for the complete updated suite and traceability matrix.

---

## 2. Negative Transformation

Source: src/enhancement.py

Formula:

s = 255 - r

Input matrix:

    0    50   100
    120  150  200
    220  240  255

Calculations:

    255 - 0   = 255
    255 - 50  = 205
    255 - 150 = 105
    255 - 255 = 0

Expected output:

    255  205  155
    135  105   55
     35   15    0

Reference: cv2.bitwise_not

Validation: Automated reference comparison passed.

---

## 3. Gamma Correction

Source: src/enhancement.py

Formula:

s = round(255 * (r / 255)^gamma)

Gamma = 0.5

Input:

    0    64   255
    64   255    0
    255    0   64

For r = 64:

    s = 255 * sqrt(64 / 255)
    s = sqrt(16320)
    s = 127.75
    s = 128 after rounding

Expected output:

    0    128  255
    128  255    0
    255    0  128

Reference: cv2.LUT

Validation: PASSED.

---

## 4. Contrast Stretching

Source: src/enhancement.py

Formula:

s = round(255 * (r - r_min) / (r_max - r_min))

Input:

    50   100   150
    50   100   150
    50   100   150

Minimum = 50
Maximum = 150

Calculations:

    r = 50:
    s = 255 * (50 - 50) / 100 = 0

    r = 100:
    s = 255 * (100 - 50) / 100
    s = 127.5 -> 128

    r = 150:
    s = 255 * (150 - 50) / 100 = 255

Expected output:

    0   128   255
    0   128   255
    0   128   255

Reference: cv2.normalize

Validation: PASSED.

Constant images are preserved by our implementation.

---

## 5. Histogram Equalization

Source: src/enhancement.py

Input:

    0    0   10
    0   10   10
    20  20   20

Histogram:

| Intensity | Frequency | Cumulative count |
|-----------|-----------|------------------|
| 0         | 3         | 3                |
| 10        | 3         | 6                |
| 20        | 3         | 9                |

Number of pixels = 9

Minimum nonzero cumulative count = 3

Formula:

s = round(255 * (CDF(r) - CDF_min)
          / (N - CDF_min))

Calculations:

    r = 0:
    s = 255 * (3 - 3) / 6 = 0

    r = 10:
    s = 255 * (6 - 3) / 6
    s = 127.5 -> 128

    r = 20:
    s = 255 * (9 - 3) / 6 = 255

Expected output:

    0     0   128
    0   128   128
    255 255   255

Reference: cv2.equalizeHist

Validation: PASSED.

---

## 6. Log Transformation

Source: src/run_stage_comparisons.py

Formula:

s = round(c * ln(1 + r))

Where:

    c = 255 / ln(256)
    c approximately equals 45.986

Input:

    0     1     3
    7    15    31
    63  127   255

Example:

    r = 15

    s = 255 * ln(16) / ln(256)
    s = 127.5
    s = 128 after rounding

Expected output:

    0    32    64
    96  128   159
    191 223   255

Purpose:

Expand low-intensity values and compress
high-intensity values.

Validation status:

Validation: PASSED.

Six dedicated automated tests verify the hand-worked
example, OpenCV reference agreement, boundary values,
monotonicity, shape and data type.

---

## 7. Mean Filtering

Source: src/enhancement.py

Input neighborhood:

    0    0   10
    0   10   10
    20  20   20

Kernel:

    1/9 * [1 1 1
           1 1 1
           1 1 1]

Center pixel calculation:

    Sum = 0 + 0 + 10
        + 0 + 10 + 10
        + 20 + 20 + 20

    Sum = 90

    Output = 90 / 9
           = 10

Expected center pixel = 10

Reference: cv2.filter2D

Border handling: Reflect-101

Validation: PASSED for kernel sizes 3, 5 and 7.

---

## 8. Gaussian Filtering

Source: src/enhancement.py

Input neighborhood:

    30   40   50
    40  255   60
    50   60   70

Gaussian kernel:

    1/16 * [1 2 1
            2 4 2
            1 2 1]

Center calculation:

    Output = (30 + 80 + 50
              + 80 + 1020 + 120
              + 50 + 120 + 70) / 16

    Output = 1620 / 16
           = 101.25

Expected floating-point center = 101.25

Expected rounded intensity = 101

Reference: cv2.GaussianBlur

Border handling: Reflect-101

Validation: Library comparisons passed.

The Gaussian kernel is generated using OpenCV,
while correlation is performed using NumPy.

---

## 9. Laplacian Filtering

Source: src/enhancement.py

Input:

    30   40   50
    40  255   60
    50   60   70

Kernel:

    0   1   0
    1  -4   1
    0   1   0

Formula:

L = top + bottom + left + right - 4 * center

Calculation:

    L = 40 + 60 + 40 + 60 - 4 * 255
      = 200 - 1020
      = -820

Expected center response = -820

Reference: cv2.Laplacian

Validation: PASSED.

---

## 10. Sobel Edge Detection

Source: src/segmentation.py

Input:

    0    0   10
    0   10   10
    20  20   20

Horizontal kernel:

    -1   0   1
    -2   0   2
    -1   0   1

Vertical kernel:

    -1  -2  -1
     0   0   0
     1   2   1

Horizontal response:

    Gx = 10 + 20 - 20 + 20
       = 30

Vertical response:

    Gy = -10 + 20 + 40 + 20
       = 70

Gradient magnitude:

    G = sqrt(Gx^2 + Gy^2)
      = sqrt(30^2 + 70^2)
      = sqrt(5800)
      = 76.1577

Expected center magnitude = 76.1577

Reference: cv2.Sobel

Border handling: Reflect-101

Validation: PASSED.

---

## 11. Median Filtering

Source: src/restoration.py

Input neighborhood:

    30   40   50
    40  255   60
    50   60   70

Sorted values:

    30, 40, 40, 50, 50, 60, 60, 70, 255

The median is the fifth value.

Expected center output = 50

The impulse noise value of 255 is replaced
with a representative neighborhood value.

Reference: scipy.ndimage.median_filter

Validation: PASSED for sizes 3, 5 and 7.

---

## 12. Minimum Filtering

Source: src/restoration.py

Input:

    30   40   50
    40  255   60
    50   60   70

Formula:

s = minimum of neighborhood values

Expected center output = 30

Reference: scipy.ndimage.minimum_filter

Validation: PASSED.

---

## 13. Maximum Filtering

Source: src/restoration.py

Input:

    30   40   50
    40  255   60
    50   60   70

Formula:

s = maximum of neighborhood values

Expected center output = 255

Reference: scipy.ndimage.maximum_filter

Validation: PASSED.

---

## 14. Midpoint Filtering

Source: src/restoration.py

Input:

    30   40   50
    40  255   60
    50   60   70

Minimum = 30
Maximum = 255

Formula:

    s = (minimum + maximum) / 2

Calculation:

    s = (30 + 255) / 2
      = 142.5

NumPy uses round-to-nearest-even for ties.

Expected center output = 142

Reference: SciPy minimum and maximum filters.

Validation: PASSED.

---

## 15. Alpha-trimmed Mean Filtering

Source: src/restoration.py

Input:

    30   40   50
    40  255   60
    50   60   70

Sorted values:

    30, 40, 40, 50, 50, 60, 60, 70, 255

Remove one minimum and one maximum:

    40, 40, 50, 50, 60, 60, 70

Calculation:

    Sum = 370

    Output = 370 / 7
           = 52.8571

Expected rounded center output = 53

Reference: scipy.ndimage.generic_filter
with a trimmed-mean callback.

Validation: PASSED.

---

## 16. Fourier Spectrum

Source: src/frequency.py

Input:

    0   10   20
    30  40   50
    60  70   80

The DC coefficient is the sum of all pixels.

    F(0,0) = 360

After centering the spectrum using fftshift,
the DC coefficient is located at the center.

Log spectrum:

    S = ln(1 + abs(F))

Center spectrum value:

    S = ln(361)
      approximately 5.8889

Reference: scipy.fft

Validation: Spectrum reference comparison passed.

---

## 17. Ideal Low-pass Filtering

Source: src/frequency.py

Input:

    0   10   20
    30  40   50
    60  70   80

Transfer function:

    H(D) = 1 when D <= D0
    H(D) = 0 otherwise

Choose D0 = 0.5 frequency bins.

Centered frequency mask:

    0   0   0
    0   1   0
    0   0   0

Only the DC coefficient is retained.

    DC = 360

After inverse Fourier transformation:

    Output = 360 / 9
           = 40

Expected output:

    40   40   40
    40   40   40
    40   40   40

Reference: scipy.fft and ideal radial mask.

Validation: PASSED.

---

## 18. Butterworth Low-pass Filtering

Source: src/frequency.py

Formula:

    H(D) = 1 / (1 + (D / D0)^(2n))

Choose:

    D0 = 1
    n = 2

At D = 0:

    H(0) = 1

At D = 1:

    H(1) = 1 / (1 + 1)
         = 0.5

At D = sqrt(2):

    H = 1 / (1 + 4)
      = 0.2

Expected centered 3x3 transfer function:

    0.2   0.5   0.2
    0.5   1.0   0.5
    0.2   0.5   0.2

For a constant 3x3 image of intensity 100,
only the DC coefficient is nonzero.

Since H(0) = 1, the reconstructed image
remains constant at intensity 100.

Reference: scipy.fft and Butterworth mask.

Validation: PASSED.

---

## 19. Gaussian Low-pass Filtering

Source: src/frequency.py

Formula:

    H(D) = exp(-D^2 / (2 * D0^2))

Choose D0 = 1.

At D = 0:

    H(0) = 1

At D = 1:

    H(1) = exp(-0.5)
         = 0.6065

At D = sqrt(2):

    H = exp(-1)
      = 0.3679

Expected centered 3x3 transfer function:

    0.3679  0.6065  0.3679
    0.6065  1.0000  0.6065
    0.3679  0.6065  0.3679

A constant 3x3 input image of intensity 100
remains unchanged because the DC gain is 1.

Reference: scipy.fft and Gaussian mask.

Validation: PASSED.

---

## 20. Otsu Thresholding

Source: src/segmentation.py

Input:

    0     0     0
    0   200   200
    200 200   200

Histogram:

    Intensity 0   : 4 pixels
    Intensity 200 : 5 pixels

Class probabilities:

    w0 = 4/9
    w1 = 5/9

Class means:

    mu0 = 0
    mu1 = 200

Between-class variance:

    variance = w0 * w1 * (mu0 - mu1)^2

    variance = (4/9) * (5/9) * 40000

    variance = 800000 / 81

    variance approximately equals 9876.5432

Thresholds from 0 to 199 produce the same
class separation.

Our implementation selects the first maximum.

Selected threshold = 0

Dark foreground rule:

    mask = 1 if intensity <= threshold
    mask = 0 otherwise

Expected mask:

    1   1   1
    1   0   0
    0   0   0

Reference: cv2.threshold with THRESH_OTSU.

Validation: PASSED.

---

## 21. Binary Erosion

Source: src/morphology.py

Input:

    0 0 0 0 1
    0 1 1 1 0
    0 1 1 1 0
    0 1 1 1 0
    0 0 0 0 0

Structuring element:

    1 1 1
    1 1 1
    1 1 1

A pixel remains foreground only if every
selected neighborhood pixel is foreground.

At the center, all nine pixels are 1.

Expected output:

    0 0 0 0 0
    0 0 0 0 0
    0 0 1 0 0
    0 0 0 0 0
    0 0 0 0 0

Foreground area = 1 pixel.

Reference: cv2.erode

Border handling: Constant zero padding.

Validation: PASSED.

---

## 22. Binary Dilation

Source: src/morphology.py

Input:

    0 0 0 0 0
    0 0 0 0 0
    0 0 1 0 0
    0 0 0 0 0
    0 0 0 0 0

Structuring element:

    1 1 1
    1 1 1
    1 1 1

A pixel becomes foreground if at least one
selected neighborhood pixel is foreground.

Expected output:

    0 0 0 0 0
    0 1 1 1 0
    0 1 1 1 0
    0 1 1 1 0
    0 0 0 0 0

Foreground area = 9 pixels.

Reference: cv2.dilate

Border handling: Constant zero padding.

Validation: PASSED.

---

## 23. Morphological Opening

Formula:

    Opening = Dilation(Erosion(input))

Input:

    0 0 0 0 1
    0 1 1 1 0
    0 1 1 1 0
    0 1 1 1 0
    0 0 0 0 0

After erosion:

    0 0 0 0 0
    0 0 0 0 0
    0 0 1 0 0
    0 0 0 0 0
    0 0 0 0 0

After dilation:

    0 0 0 0 0
    0 1 1 1 0
    0 1 1 1 0
    0 1 1 1 0
    0 0 0 0 0

The isolated foreground pixel is removed.

Foreground area:

    Before = 10
    After  = 9

Reference: cv2.morphologyEx, MORPH_OPEN.

Validation: PASSED.

---

## 24. Morphological Closing

Formula:

    Closing = Erosion(Dilation(input))

Input:

    0 0 0 0 0
    0 1 1 1 0
    0 1 0 1 0
    0 1 1 1 0
    0 0 0 0 0

Structuring element: 3x3 square.

After dilation:

    1 1 1 1 1
    1 1 1 1 1
    1 1 1 1 1
    1 1 1 1 1
    1 1 1 1 1

After erosion with zero padding:

    0 0 0 0 0
    0 1 1 1 0
    0 1 1 1 0
    0 1 1 1 0
    0 0 0 0 0

The central hole is filled.

Reference: cv2.morphologyEx, MORPH_CLOSE.

Validation: Automated closing comparison passed.

---

## 25. Intersection over Union (IoU)

Ground truth:

    1 1 0
    1 0 0
    0 0 0

Prediction:

    1 1 0
    0 1 0
    0 0 0

Intersection:

    1 1 0
    0 0 0
    0 0 0

Union:

    1 1 0
    1 1 0
    0 0 0

Formula:

    IoU = Intersection / Union

Calculation:

    IoU = 2 / 4
        = 0.5

Expected IoU = 50%

---

## 26. Dice Similarity Coefficient

Using the previous masks:

    Ground truth area = 3
    Prediction area   = 3
    Intersection      = 2

Formula:

    Dice = 2 * Intersection
           / (Prediction area + Ground truth area)

Calculation:

    Dice = 2 * 2 / (3 + 3)
         = 4 / 6
         = 0.6667

Expected Dice = 66.67%

---

## 27. Mean Squared Error (MSE)

Original image:

    10 20 30
    40 50 60
    70 80 90

Restored image:

    12 20 28
    40 50 60
    70 80 90

Squared error:

    4 0 4
    0 0 0
    0 0 0

Formula:

    MSE = sum of squared errors / N

Calculation:

    MSE = 8 / 9
        = 0.8889

---

## 28. Peak Signal-to-Noise Ratio (PSNR)

For an 8-bit image:

    Maximum intensity = 255

Using the previous MSE:

    MSE = 8 / 9

Formula:

    PSNR = 10 * log10(255^2 / MSE)

Calculation:

    PSNR = 10 * log10(65025 / (8/9))

    PSNR approximately equals 48.64 dB

A higher PSNR indicates lower pixel-level
reconstruction error.

---

## 29. Border Handling and Numerical Precision

| Operation | Validation border policy |
|-----------|--------------------------|
| Spatial correlation | Reflect-101 |
| Gaussian filtering | Reflect-101 |
| Sobel | Reflect-101 |
| Order-statistic filtering | Reflect-101 |
| Binary morphology | Constant zero |
| Fourier filtering | No explicit spatial padding |

Important:

Some development experiments use replicate
padding or OpenCV default morphology borders.

The numerical validation tests compare the
NumPy implementation and reference library
using matching border policies.

These tests do not establish equivalence
between different border policies.

Numerical tolerances:

- Integer operations: exact equality.
- Floating-point correlation: atol = 1e-10.
- Frequency reconstruction: at most one
  intensity level difference.

---

## 30. Historical validation

Phase 3 initially reported 77 tests and later 185 tests. Phase 4 added three test-evidence checks and 17 traceability cases. The current suite passed 205 tests on Windows and in the independent archive review.

## 31. Development experiment summary

The 463-image development set was used for selection. The historical Phase 3 log contained 286 runs; the current log contains 311 runs. Optimized A/B/C mean IoU values are 0.395284, 0.405629 and 0.418696. The separate stagewise reference (0.444619) is not optimized C.

## 32. Final selection and evaluation

Pipeline C was frozen before evaluating 202 held-out images. Test mean IoU is 0.410177 and Dice is 0.561410. See PHASE_4.md. No test-set tuning was performed.

## 33. Scope of numerical validation

The tests establish agreement for the tested inputs and conventions, not exhaustive correctness for every input. Individual ownership requires contributor confirmation.

## 34. Additional Hand-Worked Examples (Frequency Correlation, Measurements, and Phase 3 Ops)

### Point Detection

Input neighborhood:

    0   0   0
    0 100   0
    0   0   0

Point detection kernel:

    -1 -1 -1
    -1  8 -1
    -1 -1 -1

Center response:

    R = abs(8 * 100)
      = 800

Expected center response: 800.

Reference: OpenCV filter2D.

### Horizontal Line Detection

Input neighborhood:

      0   0   0
    100 100 100
      0   0   0

Horizontal line kernel:

    -1 -1 -1
     2  2  2
    -1 -1 -1

Center response:

    R = abs(200 + 200 + 200)
      = 600

Expected horizontal response: 600.

Expected vertical response: 0.

Reference: OpenCV filter2D.

### Edge Linking

Two horizontal fragments with sufficient background padding:

    0 0 1 1 0 1 1 0 0

Apply binary closing using a 3x3 square structuring element.

Expected central row:

    0 0 1 1 1 1 1 0 0

Connected components before linking: 2.

Connected components after linking: 1.

The gap is filled through dilation followed by erosion.

### Gray-Level Quantization

Input intensities:

    0, 64, 128, 192, 255

Number of gray levels: 4.

Formula:

    q = round((r / 255) * 3)
    output = round(q * 255 / 3)

Expected output:

    0, 85, 170, 170, 255

The available intensity levels are 0, 85, 170 and 255.

### Spatial Resolution Reduction

Input:

      0  100
    100  200

Reduce the image to one pixel using area interpolation.

    Output = (0 + 100 + 100 + 200) / 4
           = 100

Resize back to the original dimensions.

Expected output:

    100 100
    100 100

### Instance Count Error

Ground-truth instance labels:

    0 1 1
    0 0 0
    2 2 3

Unique nonzero labels: 1, 2, 3.

Ground-truth count = 3.

Assume predicted count = 5.

    Absolute count error = abs(5 - 3)
                         = 2

    Signed count error = 5 - 3
                       = 2

The prediction overestimates the number of instances by two.

## 35. Frequency-Domain Correlation and Connected-Component Measurements

### Frequency-Domain Correlation (`frequency_correlate`)

Source: `src/frequency.py::frequency_correlate`

Input 5×5 image (`np.arange(25)`):

```
 0  1  2  3  4
 5  6  7  8  9
10 11 12 13 14
15 16 17 18 19
20 21 22 23 24
```

Kernel: 3×3 mean (`1/9`), reflect-101 padding, kernel flipped for correlation via linear FFT convolution (`fft_shape = (padded_h + kh - 1, padded_w + kw - 1)`), valid crop `[kh-1 : kh-1+h, kw-1 : kw-1+w]`.

- Center `[2, 2]`: `(6+7+8+11+12+13+16+17+18) / 9 = 108 / 9 = 12.0`
- Top-left `[0, 0]` (reflect-101 neighborhood `[[6,5,6],[1,0,1],[6,5,6]]`): `(6+5+6+1+0+1+6+5+6) / 9 = 36 / 9 = 4.0`
- Bottom-right `[4, 4]` (reflect-101 neighborhood `[[18,19,18],[23,24,23],[18,19,18]]`): `180 / 9 = 20.0`

Reference: `cv2.filter2D(..., cv2.CV_64F, ..., borderType=cv2.BORDER_REFLECT_101)` (`atol=1e-9`).

Validation: `tests/test_frequency_equivalence.py::test_hand_worked_example` and `tests/test_numpy_traceability.py::test_frequency_correlate_vs_opencv`.

### Connected-Component Measurements (`measure`)

Source: `src/morphology.py::measure`

Input 4×4 boolean mask (8-connectivity, `structure=np.ones((3, 3))`):

```
1 1 0 0
0 0 1 0
0 0 0 0
1 0 0 1
```

Component 1 connects `(0,0)`, `(0,1)`, and diagonally adjacent `(1,2)` -> `area = 3`, `bbox = [0, 0, 3, 2]` (exclusive max).
Component 2 is `(3,0)` -> `area = 1`, `bbox = [0, 3, 1, 4]`.
Component 3 is `(3,3)` -> `area = 1`, `bbox = [3, 3, 4, 4]`.
Totals: `count = 3`, `area = 5`.

Reference: `cv2.connectedComponentsWithStats(..., connectivity=8)` and `scipy.ndimage.label`.

Validation: `tests/test_numpy_traceability.py::test_measure_matches_opencv_connected_components`.

## 36. Operation Traceability Matrix

| Operation | Source function | Border / convention | Hand-worked example | Executable test(s) | Library reference |
|---|---|---|---|---|---|
| Negative | `src/enhancement.py::negative` | Point-wise, `uint8 [0, 255]` | §2 | `test_numpy_validation.py::test_negative`; `test_numpy_traceability.py::test_negative_hand_example` | `cv2.bitwise_not` |
| Gamma | `src/enhancement.py::gamma` | Point-wise, `rint` to `uint8` | §3 | `test_numpy_validation.py::test_gamma`, `test_gamma_by_hand` | `cv2.LUT` |
| Contrast stretch | `src/enhancement.py::stretch` | Point-wise, `rint` to `uint8` | §4 | `test_numpy_validation.py::test_contrast_stretch`, `test_constant_stretch`; `test_numpy_traceability.py::test_stretch_hand_example` | `cv2.normalize` (`atol=1` tie tolerance) |
| Histogram equalization | `src/enhancement.py::equalize` | Global CDF, `uint8 [0, 255]` | §5 | `test_stages.py::test_equalize`; `test_numpy_validation.py::test_equalization_extended`; `test_numpy_traceability.py::test_equalize_hand_example` | `cv2.equalizeHist` |
| Log transform | `src/run_stage_comparisons.py::log_transform` | Point-wise, `c=255/ln(256)` | §6 | `test_log_transform.py` (6 tests) | `cv2.log` |
| Mean correlation | `src/enhancement.py::correlate` | Reflect-101, `float64` | §7 | `test_stages.py::test_correlate`; `test_numpy_validation.py::test_mean_filter` | `cv2.filter2D` (`BORDER_REFLECT_101`) |
| Gaussian correlation | `src/enhancement.py::correlate` | Reflect-101, `float64` | §8 | `test_numpy_validation.py::test_gaussian_filter`; `test_numpy_traceability.py::test_gaussian_3x3_hand_example` | `cv2.GaussianBlur`, `cv2.filter2D` |
| Laplacian correlation | `src/enhancement.py::correlate` | Reflect-101, `float64` | §9 | `test_numpy_validation.py::test_laplacian`; `test_numpy_traceability.py::test_laplacian_3x3_hand_example` | `cv2.Laplacian` (`ksize=1`, `BORDER_REFLECT_101`) |
| Sobel gradient | `src/segmentation.py::sobel` | Reflect-101, `float64` | §10 | `test_stages.py::test_sobel`; `test_numpy_validation.py::test_sobel_extended`, `test_sobel_constant_image` | `cv2.Sobel` (`ksize=3`, `BORDER_REFLECT_101`) |
| Median filter | `src/restoration.py::order_filter` | Reflect-101, `uint8` | §11 | `test_stages.py::test_median`; `test_numpy_validation.py::test_median_filter`; `test_numpy_traceability.py::test_order_filters_hand_examples` | `scipy.ndimage.median_filter` (`mirror`), `cv2.medianBlur` |
| Min filter | `src/restoration.py::order_filter` | Reflect-101, `uint8` | §12 | `test_numpy_validation.py::test_min_filter`; `test_numpy_traceability.py::test_order_filters_hand_examples` | `scipy.ndimage.minimum_filter` (`mirror`) |
| Max filter | `src/restoration.py::order_filter` | Reflect-101, `uint8` | §13 | `test_numpy_validation.py::test_max_filter`; `test_numpy_traceability.py::test_order_filters_hand_examples` | `scipy.ndimage.maximum_filter` (`mirror`) |
| Midpoint filter | `src/restoration.py::order_filter` | Reflect-101, `rint` to `uint8` | §14 | `test_numpy_validation.py::test_midpoint_filter`; `test_numpy_traceability.py::test_order_filters_hand_examples` | `scipy.ndimage` min/max (`mirror`) |
| Alpha-trimmed mean | `src/restoration.py::order_filter` | Reflect-101, trim 1 low/1 high | §15 | `test_numpy_validation.py::test_alpha_trimmed_filter`; `test_numpy_traceability.py::test_order_filters_hand_examples` | `scipy.ndimage.generic_filter` (`mirror`) |
| Fourier spectrum | `src/frequency.py::spectrum` | Unpadded periodic DFT, `float64` | §16 | `test_numpy_validation.py::test_spectrum`; `test_numpy_traceability.py::test_spectrum_hand_example` | `scipy.fft.fft2` / `fftshift` |
| Ideal / Butterworth / Gaussian LPF | `src/frequency.py::lowpass` | Unpadded periodic DFT, `uint8` | §17–§19 | `test_numpy_validation.py::test_frequency_lowpass`, `test_frequency_constant_image`, `test_ideal_lowpass_dc_only`; `test_numpy_traceability.py::test_lowpass_butterworth_and_gaussian_hand_values` | `scipy.fft` + radial masks |
| Frequency correlation | `src/frequency.py::frequency_correlate` | Reflect-101 linear FFT, `float64` | §35 | `test_frequency_equivalence.py` (14 tests); `test_numpy_traceability.py::test_frequency_correlate_vs_opencv` | `cv2.filter2D` (`BORDER_REFLECT_101`), `correlate` |
| Otsu threshold | `src/segmentation.py::otsu` | Histogram 0–255, first max tie | §20 | `test_stages.py::test_otsu`; `test_numpy_validation.py::test_otsu_extended`, `test_otsu_by_hand` | `cv2.threshold` (`THRESH_OTSU`) |
| Binary erosion / dilation | `src/morphology.py::binary_op` | Constant zero padding, `bool` | §21–§22 | `test_stages.py::test_morphology`; `test_numpy_validation.py::test_binary_morphology`, `test_erosion_by_hand`; `test_numpy_traceability.py::test_dilation_and_closing_hand_examples` | `cv2.erode`, `cv2.dilate` (`BORDER_CONSTANT`, 0) |
| Opening / closing / edge linking | `src/morphology.py::binary_closing`, `connect_broken_objects`; `src/segmentation.py::link_edges` | Constant zero padding, `bool` | §23–§24, §34 | `test_numpy_validation.py::test_opening`, `test_closing`; `test_edge_linking.py` (16 tests); `test_numpy_traceability.py::test_dilation_and_closing_hand_examples` | `cv2.morphologyEx` (`BORDER_CONSTANT`, 0) |
| Connected-component measurement | `src/morphology.py::measure` | 8-connectivity, excl. bbox max | §35 | `test_complete_test_evidence.py::test_component_measurements`; `test_numpy_traceability.py::test_measure_matches_opencv_connected_components` | `cv2.connectedComponentsWithStats` (8-conn), `ndi.label` |
| Point & directional line detection | `src/segmentation.py::point_response`, `line_response` | Reflect-101, abs `float64` | §34 | `test_point_line_detection.py` (10 tests) | `cv2.filter2D` (`BORDER_REFLECT_101`) |
| Spatial resolution & gray quantization | `src/data.py::reduce_spatial_resolution`, `reduce_gray_levels` | `INTER_AREA`/`INTER_LINEAR`; uniform `rint` | §34 | `test_resolution_gray_levels.py` (27 tests); `test_numpy_traceability.py::test_gray_quantization_and_count_doc_examples` | `cv2.resize` |
| IoU, Dice, MSE, PSNR | `src/metrics.py` | Exact formulas (`float64`) | §25–§28 | `test_metrics.py` (4 tests); `test_numpy_traceability.py::test_metrics_doc_hand_examples` | Closed-form math |
| Instance count & count error | `src/metrics.py::instance_count`, `count_error` | Unique non-zero integer labels | §34 | `test_count_metrics.py` (13 tests); `test_numpy_traceability.py::test_gray_quantization_and_count_doc_examples` | Closed-form math |

## 37. Final Conclusion

The repository includes hand-worked mathematical examples, an operation traceability matrix for the listed operations, automated numerical validation, reference-library comparisons with matching border policies, and reproducible development and held-out experiments.

Individual implementation ownership and genuine team contributions are audited separately in `CONTRIBUTIONS.md` and `docs/final_technical_verification.md`.