\# Bonus 5 — External Dataset Generalization



\## Objective



Evaluate the generalization capability of the frozen classical nuclei segmentation pipeline on a second histopathology dataset without parameter tuning.



\## External Dataset



\- Dataset: MoNuSeg 2018 Testing Dataset.

\- Source: https://monuseg.grand-challenge.org/Data/

\- Number of images: 14.

\- Image resolution: 1000 × 1000 pixels.

\- Annotation format: XML nuclear boundary polygons.

\- Ground truth preparation: polygon rasterization into binary segmentation masks.

\- Source collection: TCGA.



\## Evaluation Protocol



The original frozen Pipeline C configuration was applied without resizing, retraining, parameter selection, or post-evaluation tuning.



Both original baseline methods were evaluated on the same external images. The frozen configuration hash was checked before and after evaluation.



\## Results



| Method | Mean IoU | Mean Dice | Count MAE |

|---|---:|---:|---:|

| Trivial threshold | 0.408483 | 0.570932 | 632.93 |

| Otsu + Opening | 0.382056 | 0.544154 | 251.14 |

| Frozen Pipeline C | 0.514556 | 0.677000 | 122.14 |



\## Cross-Dataset Comparison



| Metric | NuInsSeg | MoNuSeg |

|---|---:|---:|

| Test images | 202 | 14 |

| Mean IoU | 0.410177 | 0.514556 |

| Mean Dice | 0.561410 | 0.677000 |

| IoU standard deviation | 0.162268 | 0.064471 |



The frozen pipeline achieved a 10.44 percentage-point higher mean IoU and an 11.56 percentage-point higher mean Dice on the external dataset.



\## Validation



\- All 14 external images evaluated.

\- All 14 XML annotations converted successfully.

\- Four additional annotation conversion tests passed.

\- Full test suite: 229 passed.

\- Frozen configuration unchanged.



\## Limitations



The external dataset contains only 14 images. Differences in image resolution, tissue characteristics, staining, annotation conventions, and nuclei density limit direct comparisons between datasets.



The evaluation measures binary semantic segmentation performance rather than the official MoNuSeg instance segmentation challenge metric.



Connected-component counting may merge touching nuclei or split individual nuclei. Therefore, counting errors should be interpreted cautiously.



Different source collections support dataset independence, but sample-level overlap has not been independently verified.



This academic pipeline is not a clinical diagnostic tool.



\## Reproduction



Download and extract the MoNuSeg testing dataset into data/external/MoNuSeg, then run:



```bash

python -m src.run\_external\_evaluation

python -m src.plot\_external\_results

python -m src.visualize\_external\_results

python -m pytest -q

```



\## Conclusion



The frozen classical image processing pipeline demonstrated generalization to an external histopathology dataset and outperformed both baseline methods without parameter retuning.

