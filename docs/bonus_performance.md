\# Bonus 4 â€” Performance Optimization



\## Objective



Reduce the execution time of the classical image processing pipeline without changing its segmentation outputs or frozen configuration.



\## Optimization Techniques



\- Frequency transfer function caching using LRU Cache.

\- Reusing frequency masks across images with identical dimensions and filter parameters.

\- Eliminating redundant FFT shift and inverse shift operations.

\- Preserving the original filtering equations and boundary assumptions.



\## Performance Results



| Metric | Original | Optimized |

|---|---:|---:|

| Main frequency filter runtime | 22.276 ms | 15.887 ms |

| Full pipeline runtime | 47.857 ms | 40.795 ms |

| Mean IoU | 0.410177 | 0.410177 |

| Mean Dice | 0.561410 | 0.561410 |



\- Frequency filtering runtime reduction: \*\*28.68%\*\*

\- Full pipeline runtime reduction: \*\*14.76%\*\*

\- Full pipeline speedup: \*\*1.173Ã—\*\*



\## Validation



\- Low-pass filter equivalence: 180/180 cases.

\- Frequency filter equivalence: 216/216 cases.

\- Held-out test image equivalence: 202/202 images.

\- All intermediate processing stages and final segmentation masks remained identical.

\- The frozen configuration remained unchanged.

\- Unit tests: 225 passed, with 14 dependency deprecation warnings.



\## Benchmark Methodology



Both implementations were evaluated on the same device and Python environment. The full pipeline benchmark used 202 held-out images, three repetitions per implementation per image, alternating execution order and warm-up runs.



The reported full pipeline runtime is the mean of the per-image median execution times. Runtime improvements may vary across hardware and software environments.



\## Reproduction



Run from the repository root after installing the project dependencies:



```bash

python -m src.run\_performance\_benchmark

python -m src.plot\_performance\_results

python -m pytest -q

```



\## Generated Evidence



\- experiments/bonus/performance\_summary.csv

\- experiments/bonus/performance\_per\_image.csv

\- results/bonus/performance/runtime\_comparison.png

\- results/bonus/performance/runtime\_distribution.png

\- results/bonus/performance/accuracy\_preservation.png



\## Conclusion



The optimized pipeline achieved a 14.76% reduction in execution time while preserving segmentation accuracy and producing identical outputs across all 202 held-out test images. No model training, parameter retuning, or post-test configuration changes were performed.


