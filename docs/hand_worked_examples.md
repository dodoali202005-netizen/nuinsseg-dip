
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

All 77 automated test cases passed successfully.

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

## 30. Automated Validation Results

Command:

    python -m pytest tests -v

Observed result:

    77 passed in 1.43 seconds

Extended validation command:

    python -m pytest tests/test_numpy_validation.py -v

Observed result:

    65 passed in 0.62 seconds

| Test suite | Passed | Failed |
|------------|--------|--------|
| Original tests | 12 | 0 |
| Extended tests | 65 | 0 |
| Total | 77 | 0 |

These results verify the tested cases.

They do not constitute exhaustive verification
of all possible inputs or parameter combinations.

---

## 31. Development Experiment Summary

Development images: 463

Experiment configurations evaluated: 143

Total image evaluations: 66,209

Original baseline Mean IoU: approximately 0.3496

Best development configuration:

- Log transformation
- Ideal low-pass filter, D0 = 60
- Sobel sharpening, strength = 1.0
- Otsu thresholding
- Erosion, 5x5 elliptical kernel

Best development Mean IoU:

    0.4446193479999384

Best development Mean Dice:

    0.5757072834407148

These are development-set results.

The held-out test set is not used for
parameter selection.

---

## 32. Conclusion

The hand-worked examples demonstrate the
mathematical foundations of the implemented
classical image processing operations.

The automated tests provide evidence of
agreement with reference implementations
under the tested conditions.

All 77 existing and extended test cases
passed successfully.

Further work includes documenting member
ownership, verifying work-package coverage,
generating visual evidence, and finalizing
the three candidate pipelines.
## 30. Automated Validation Results

Command:

    python -m pytest tests -q

Observed result:

    185 passed in 1.16 seconds

| Test suite | Passed |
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

All automated tests passed successfully under the tested conditions.

## 31. Development Experiment Summary

- Development images: 463.
- Held-out test images: 202.
- Logged experiment runs: 286.
- Logged image evaluations: 132,418, including repeated runs.

| Method | Mean IoU |
|---|---:|
| Fixed threshold baseline | 0.16648 |
| Otsu baseline | 0.34962 |
| Optimized Pipeline A | 0.395284 |
| Optimized Pipeline B | 0.405629 |
| Optimized Pipeline C | 0.418696 |
| Separate stagewise reference | 0.444619 |

The separate stagewise reference is not the same as optimized Pipeline C.

Final configuration selection remains reserved for Phase 4.

## 32. Additional Hand-Worked Examples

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

## 33. Conclusion

The repository includes mathematical examples, automated numerical validation, reference-library comparisons, and reproducible development experiments.

All 185 automated tests passed.

The three integrated pipelines are operational.

The held-out test set remains reserved for Phase 4.

Individual implementation ownership and genuine team contributions must be documented separately.