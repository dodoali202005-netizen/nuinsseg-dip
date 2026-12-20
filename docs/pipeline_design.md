
# Pipeline Design and Architecture

## 1. Problem Definition

The objective is to segment nuclei in H&E-stained
histopathology images using classical digital image
processing techniques.

The system produces binary segmentation masks and
connected-component measurements without machine learning.

## 2. Input and Output Specifications

| Property | Specification |
|---|---|
| Input image | RGB histopathology image |
| Resolution | 512 x 512 pixels |
| Input data type | uint8 |
| Intensity range | 0-255 |
| Processing image | Grayscale |
| Segmentation output | Boolean binary mask |
| Foreground | True (nucleus) |
| Background | False |
| Saved mask | uint8, values 0 and 255 |
| Measurements | Count, area and bounding boxes |

## 3. General System Architecture

```mermaid
flowchart TD
    A["OpenCV decoded BGR image\nuint8, 512x512x3, [0, 255]"] -->|"BGR2GRAY"| B["Grayscale Image\nuint8, 512x512, [0, 255]"]
    B --> C["Enhancement\nuint8, [0, 255]"]
    C --> D["Filtering / Sharpening\nuint8, [0, 255] (float64/32 internal)"]
    D --> E["Thresholding\nbool, {False, True}"]
    E --> F["Morphology & Refinement\nbool, {False, True}"]
    F --> G["Binary Mask\nbool (saved uint8 {0, 255})"]
    G --> H["Connected Components\n8-connectivity"]
    G --> I["Evaluation vs. GT Mask\nbool, {False, True}"]
    I --> J["IoU & Dice\nfloat, [0.0, 1.0]"]
    H --> K["dict: count (int), area (int),\nobjects (list of label/area/bbox)"]
```

This diagram represents the general architecture.
Individual pipelines may omit optional stages.

## 4. Pipeline A - Basic Segmentation

### Architecture

```mermaid
flowchart TD
    A["Grayscale Image\nuint8, 512x512, [0, 255]"] --> B["Log Transformation\nuint8, [0, 255]\n(float64 internal)"]
    B --> C["Inverse Otsu Thresholding\nbool, {False, True}"]
    C --> D["Binary Mask\nbool, 512x512, {False, True}"]
    D --> E["Connected-Component Measurements\ndict: count, area, objects"]
```

### Stage Specifications

| Stage | Method | Parameters | Output dtype & range |
|---|---|---|---|
| Input | Grayscale conversion | 8-bit | `uint8`, `[0, 255]` |
| Enhancement | Log transformation | c = 255 / ln(256) | `uint8`, `[0, 255]` |
| Segmentation | Inverse Otsu | Automatic threshold | `bool`, `{False, True}` |
| Measurement | Connected components | 8-connectivity | `dict` (`count: int`, `area: int`, `objects: list`) |

### Design Rationale

Pipeline A provides a simple spatial-domain reference.

Log transformation changes the intensity distribution
and expands differences among darker intensities.

Inverse Otsu thresholding automatically separates
darker candidate nuclei from brighter background regions.

### Development Performance

- Mean IoU: 0.395284
- Mean Dice: 0.520516

### Advantages

- Simple architecture.
- Low computational cost.
- Automatic threshold selection.
- Easy to interpret.

### Limitations

- Sensitive to uneven staining.
- No dedicated noise removal.
- No morphological refinement.
- Touching nuclei may remain merged.

## 5. Pipeline B - Enhanced Segmentation

### Architecture

```mermaid
flowchart TD
    A["Grayscale Image\nuint8, 512x512, [0, 255]"] --> B["Log Transformation\nuint8, [0, 255]\n(float64 internal)"]
    B --> C["2D DFT (fft2 + fftshift)\ncomplex128, 512x512"]
    C --> D["Ideal Low-pass Filter D0 = 60\ncomplex128, mask in {0.0, 1.0}"]
    D --> E["Inverse DFT + clip/rint\nuint8, [0, 255]"]
    E --> F["Sobel Sharpening (alpha = 1.0)\nuint8, [0, 255]\n(float32 internal)"]
    F --> G["Adaptive Mean Thresholding\nblock=55, C=5\nbool, {False, True}"]
    G --> H["Binary Mask\nbool, 512x512, {False, True}"]
    H --> I["Connected-Component Measurements\ndict: count, area, objects"]
```

### Stage Specifications

| Stage | Method | Parameters | Output dtype & range |
|---|---|---|---|
| Input | Grayscale conversion | 8-bit | `uint8`, `[0, 255]` |
| Enhancement | Log transformation | c = 255 / ln(256) | `uint8`, `[0, 255]` |
| Filtering | Ideal low-pass | D0 = 60 frequency bins | `uint8`, `[0, 255]` (`complex128` DFT) |
| Sharpening | Sobel magnitude | Strength = 1.0, scale = 0.25 | `uint8`, `[0, 255]` (`float32` internal) |
| Segmentation | Adaptive mean | Block = 55, C = 5 | `bool`, `{False, True}` |
| Measurement | Connected components | 8-connectivity | `dict` (`count: int`, `area: int`, `objects: list`) |

### Design Rationale

Pipeline B introduces frequency-domain filtering and
local thresholding to address noise, intensity variation
and weak nuclear boundaries.

The ideal low-pass filter suppresses frequency components
outside the selected cutoff radius.

Sobel-based sharpening subtracts a scaled gradient
magnitude from the enhanced image, emphasizing darker
boundary responses.

Adaptive mean thresholding calculates a local threshold
from a neighborhood around each pixel.

### Development Performance

- Mean IoU: 0.405629
- Mean Dice: 0.556754

### Advantages

- Local threshold adaptation.
- Suppression of high-frequency components.
- Enhanced boundary contrast.

### Limitations

- Higher computational cost than Pipeline A.
- Ideal filtering can introduce ringing.
- Local thresholding can generate fragmented regions.
- No dedicated morphological refinement.

## 6. Pipeline C - Complete Segmentation

### Architecture

```mermaid
flowchart TD
    A["Grayscale Image\nuint8, 512x512, [0, 255]"] --> B["Log Transformation\nuint8, [0, 255]"]
    B --> C["Ideal Low-pass Filter D0 = 60\nuint8, [0, 255]"]
    C --> D["Sobel Sharpening (alpha = 1.0)\nuint8, [0, 255]"]
    D --> E["Adaptive Mean (block=55, C=5)\nbool, {False, True}"]
    E --> F["Initial Binary Mask\nbool, {False, True}"]
    F --> G["Opening Ellipse 5x5\nbool, {False, True}"]
    G --> H["Closing Ellipse 5x5\nbool, {False, True}"]
    H --> I["Hole Filling (4-connected)\nbool, {False, True}"]
    I --> J["Remove Components < 100 px\nbool, {False, True}"]
    J --> K["Final Binary Mask\nbool (saved uint8 {0, 255})"]
    K --> L["Connected-Component Analysis\n8-connectivity"]
    L --> M["dict: count (int), area (int),\nobjects (label/area/bbox)"]
```

### Stage Specifications

| Stage | Method | Parameters | Output dtype & range |
|---|---|---|---|
| Input | Grayscale conversion | 8-bit | `uint8`, `[0, 255]` |
| Enhancement | Log transformation | c = 255 / ln(256) | `uint8`, `[0, 255]` |
| Filtering | Ideal low-pass | D0 = 60 frequency bins | `uint8`, `[0, 255]` (`complex128` DFT) |
| Sharpening | Sobel magnitude | Strength = 1.0, scale = 0.25 | `uint8`, `[0, 255]` (`float32` internal) |
| Segmentation | Adaptive mean | Block = 55, C = 5 | `bool`, `{False, True}` |
| Morphology | Opening | Ellipse 5x5 | `bool`, `{False, True}` |
| Morphology | Closing | Ellipse 5x5 | `bool`, `{False, True}` |
| Refinement | Hole filling | 4-connected SciPy default | `bool`, `{False, True}` |
| Refinement | Small-object removal | Minimum area = 100 px | `bool`, `{False, True}` |
| Measurement | Connected components | 8-connectivity | `dict` (`count: int`, `area: int`, `objects: list`) |

### Design Rationale

Pipeline C extends Pipeline B with morphological
post-processing.

Opening removes small foreground structures and can
break narrow connections.

Closing repairs small gaps but may merge nearby nuclei.

Hole filling removes enclosed background regions.

Small-object removal rejects connected components
with fewer than 100 foreground pixels.

### Development Performance

- Mean IoU: 0.418696
- Mean Dice: 0.569795

### Advantages

- More complete segmentation workflow.
- Reduced small foreground artifacts.
- Morphological measurements.
- Highest development IoU among optimized A/B/C pipelines.

### Limitations

- Small valid nuclei may be removed.
- Closing may merge neighboring nuclei.
- Hole filling may increase false positives.
- Connected components do not guarantee individual
  nucleus separation.

## 7. Mathematical Foundations

### Log Transformation

$$
s = c \ln(1+r)
$$

$$
c = \frac{255}{\ln(256)}
$$

Where r is the input pixel intensity and s is the
transformed intensity.

### Two-Dimensional Discrete Fourier Transform

$$
F(u,v)=\sum_{x=0}^{M-1}\sum_{y=0}^{N-1}
f(x,y)e^{-j2\pi(ux/M+vy/N)}
$$

### Ideal Low-pass Filter

$$
D(u,v)=\sqrt{(u-u_0)^2+(v-v_0)^2}
$$

$$
H(u,v)=
\begin{cases}
1 & D(u,v)\leq D_0\\
0 & D(u,v)>D_0
\end{cases}
$$

The optimized frequency cutoff is D0 = 60 bins.

$$
G(u,v)=H(u,v)F(u,v)
$$

The filtered image is reconstructed using the inverse DFT.

### Sobel Operator

$$
K_x=
\begin{bmatrix}
-1&0&1\\
-2&0&2\\
-1&0&1
\end{bmatrix}
$$

$$
K_y=
\begin{bmatrix}
-1&-2&-1\\
0&0&0\\
1&2&1
\end{bmatrix}
$$

$$
G=\sqrt{G_x^2+G_y^2}
$$

The sharpening implementation uses:

$$
s=\operatorname{clip}(f-\alpha G,0,255)
$$

The Sobel responses used in the sharpening implementation
are scaled by 0.25.

The optimized sharpening strength is alpha = 1.0.

### Otsu Thresholding

Otsu selects a threshold that maximizes between-class
variance.

$$
\sigma_B^2(t)=
\omega_0(t)\omega_1(t)
[\mu_0(t)-\mu_1(t)]^2
$$

Inverse thresholding assigns darker pixels to foreground.

### Adaptive Mean Thresholding

$$
T(x,y)=\mu_{\mathcal{N}}(x,y)-C
$$

Where the neighborhood size is 55 x 55 and C = 5.

The inverse binary mask is:

$$
M(x,y)=
\begin{cases}
1 & f(x,y)\leq T(x,y)\\
0 & f(x,y)>T(x,y)
\end{cases}
$$

### Morphological Erosion

$$
A\ominus B
$$

Erosion removes foreground pixels where the structuring
element does not fit completely.

### Morphological Dilation

$$
A\oplus B
$$

Dilation expands foreground regions.

### Morphological Opening

$$
A\circ B=(A\ominus B)\oplus B
$$

### Morphological Closing

$$
A\bullet B=(A\oplus B)\ominus B
$$

Pipeline C uses opening followed by closing with
a 5 x 5 elliptical structuring element.

## 8. Evaluation Metrics

### Intersection over Union

$$
IoU=\frac{TP}{TP+FP+FN}
$$

### Dice Coefficient

$$
Dice=\frac{2TP}{2TP+FP+FN}
$$

### Mean Squared Error

$$
MSE=\frac{1}{MN}
\sum_{x=0}^{M-1}\sum_{y=0}^{N-1}
[I(x,y)-K(x,y)]^2
$$

### Peak Signal-to-Noise Ratio

$$
PSNR=10\log_{10}
\left(\frac{255^2}{MSE}\right)
$$

### Boundary F1-score

$$
F_1=\frac{2PR}{P+R}
$$

Boundary matching uses a tolerance of two pixels
in the edge detection experiments.

## 9. Boundary Handling and Numerical Precision

| Operation | Boundary policy |
|---|---|
| NumPy spatial correlation | Reflect-101 |
| Experimental smoothing | Replicate |
| Experimental Sobel sharpening | Replicate |
| Adaptive thresholding | Replicate |
| Extended restoration comparison | Replicate |
| NumPy binary morphology | Constant zero |
| Optimized OpenCV morphology | OpenCV default |
| FFT filtering | Periodic boundary assumption |

NumPy validation tests use matching reference boundary
conditions.

The standalone NumPy implementations and experimental
pipelines do not always use identical border policies.

Floating-point arithmetic is used for transformations,
frequency reconstruction and gradient calculations.

Intermediate intensity images are clipped and converted
to uint8 where required.

Segmentation masks are represented as Boolean arrays.

## 10. Pipeline Comparison

| Property | A | B | C |
|---|---|---|---|
| Log transformation | Yes | Yes | Yes |
| Frequency filtering | No | Yes | Yes |
| Sobel sharpening | No | Yes | Yes |
| Otsu thresholding | Yes | No | No |
| Adaptive mean thresholding | No | Yes | Yes |
| Opening and closing | No | No | Yes |
| Hole filling | No | No | Yes |
| Small-object removal | No | No | Yes |
| Connected-component measurements | Yes | Yes | Yes |
| Mean IoU | 0.395284 | 0.405629 | 0.418696 |
| Mean Dice | 0.520516 | 0.556754 | 0.569795 |

## 11. Separate Stagewise Experimental Reference

The sequential stage-comparison experiments produced
another configuration with higher development IoU.

```mermaid
flowchart TD
    A[Grayscale Image] --> B[Log Transformation]
    B --> C[Ideal Low-pass D0 = 60]
    C --> D[Sobel Sharpening Strength = 1]
    D --> E[Inverse Otsu Thresholding]
    E --> F[Erosion Ellipse 5x5]
    F --> G[Binary Mask]
```

Development results:

- Mean IoU: 0.444619
- Mean Dice: 0.575707

This configuration is not identical to Pipeline C.

The A/B/C optimization experiments preserved their
different architectural objectives and searched a
restricted set of candidate configurations.

The stagewise reference should remain available for
development-based final configuration selection.

Neither result establishes held-out test performance.

## 12. Configuration Management

The optimized configurations are stored in:

- configs/pipeline_A_optimized.json
- configs/pipeline_B_optimized.json
- configs/pipeline_C_optimized.json

The initial pipeline implementation and configurations
are preserved in archive/initial_pipelines/.

The public pipeline interface is implemented in:

- src/pipeline.py

The command-line demonstration is implemented in:

- src/run_pipeline.py

The development verification runner is implemented in:

- src/run_experiments.py

The optimization experiments are implemented in:

- src/optimize_pipelines.py

## 13. Visual Evidence

The following figures document the pipeline architecture
and intermediate processing results.

### Stagewise Reference

![Stagewise pipeline](../results/visualizations/09_complete_pipeline.png)

### Prediction and Ground Truth

![Prediction](../results/visualizations/10_prediction_vs_ground_truth.png)

### Best, Median and Worst Development Cases

![Development cases](../results/visualizations/11_best_median_worst.png)

### Optimized A/B/C Comparison

![Optimized pipelines](../results/extended_visualizations/19_optimized_pipelines_comparison.png)

### Initial vs Optimized Results

![Optimization results](../results/extended_visualizations/20_pipeline_optimization_results.png)

## 14. Reproducibility and Limitations

All optimization results were calculated on the
463-image development set.

The held-out test set contains 202 images and was evaluated after freezing Pipeline C; see PHASE_4.md.

The optimized morphology uses OpenCV default border handling; the separate NumPy morphology reference uses explicit zero padding.

The current system performs binary segmentation and
connected-component measurement.

Final ablation studies and Colab runtime verification are complete (see PHASE_4.md). Instance-level segmentation accuracy is not claimed; connected-component counts are evaluated separately.

The project is intended for educational use and is not
a clinical diagnostic system.
