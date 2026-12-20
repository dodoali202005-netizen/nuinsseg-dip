# Phase 4 — Held-out test failure analysis

## Method

The frozen Pipeline C was evaluated on the 202 held-out test images. The 20 lowest-IoU cases were selected for post-evaluation inspection. For every case, the exported original RGB image, binary ground truth, final prediction, RGB error overlay and thresholded intermediate mask were visually compared. All 20 exported prediction/ground-truth pairs were also checked against the recorded TP, FP and FN pixel counts; all counts matched. Green denotes true-positive pixels, red false positives, and blue false negatives. The automatic error pattern is the original pixel-level FP/FN dominance rule; the manual category describes the visual appearance of the dominant failure and is not a clinical tissue diagnosis. The full numerical records and individual observations are in `experiments/worst_20_test_images.csv`.

## Overall results

- Worst-20 mean IoU: 0.1063.
- Worst-20 IoU range: 0.0323–0.1458.
- False-positive-dominated cases: 14/20 (70%); false-negative-dominated cases: 6/20 (30%).
- These proportions describe a deliberately selected failure subset and must not be generalized to the entire test set.

| Primary visual failure category | Cases | Ranks |
|---|---:|---|
| Textured background false positives | 5 | 2, 3, 12, 13, 18 |
| Incomplete oesophageal nuclei | 4 | 4, 7, 9, 11 |
| Adipose boundary false positives | 4 | 6, 8, 10, 20 |
| Muscle boundary false positives | 3 | 16, 17, 19 |
| Fibrous tissue false positives | 2 | 1, 5 |
| Low-contrast kidney nuclei | 2 | 14, 15 |

## Per-case analysis

The threshold-only IoU below is recomputed from the exported intermediate binary mask; it is not an additional model-selection experiment. Final IoU and counts are the original evaluation records.

| Rank | Image | Threshold IoU | Final IoU | True count | Pred. count | Visual observation | Proposed improvement (future work) |
|---:|---|---:|---:|---:|---:|---|---|
| 1 | human_umbilical_cord_02.png | 0.0261 | 0.0323 | 2 | 50 | Long dark fiber-like bands and scattered tissue texture are detected, while both annotated nuclei are covered. | Test stain-channel separation and an elongation/solidity filter; retain genuinely elongated nuclei. |
| 2 | human_epiglottis_5.png | 0.0285 | 0.0370 | 2 | 75 | The two small annotated border nuclei are detected, but many dark, irregular background patches are also selected. | Test hematoxylin-channel segmentation and local background suppression; preserve valid border nuclei. |
| 3 | human_brain_2.png | 0.0430 | 0.0510 | 2 | 114 | The two annotated nuclei largely overlap the prediction, but granular surrounding texture produces numerous unrelated components. | Test stain-aware contrast and a blob/shape criterion to reject non-nuclear texture. |
| 4 | human_oesophagus_39.png | 0.1442 | 0.0843 | 46 | 32 | Large weak-contrast oval nuclei are represented by tiny interior patches; many are entirely omitted. | Test a larger adaptive neighborhood and a less restrictive intensity offset; evaluate shape-preserving cleanup. |
| 5 | human_umbilical_cord_06.png | 0.0698 | 0.0888 | 7 | 59 | Most annotated elongated nuclei are detected, but diffuse bands and streak-like background generate many extra regions. | Test stain separation plus conservative shape filtering of long thin regions. |
| 6 | mouse_subscapula_22.png | 0.0861 | 0.0943 | 4 | 15 | Thin stained boundaries around large pale compartments dominate the prediction, although most annotated nuclei are recovered. | Test boundary suppression and compactness/elongation filtering with stain-channel evidence. |
| 7 | human_oesophagus_41.png | 0.1433 | 0.0956 | 44 | 30 | Many oval nuclei show only small interior islands or no detection; the overlay is predominantly false-negative blue. | Test multi-scale local thresholding and less aggressive removal of small true-positive remnants. |
| 8 | mouse_subscapula_38.png | 0.0496 | 0.1010 | 1 | 12 | The single annotated nucleus near the lower-right edge is largely detected, but scattered weak stained boundary fragments are also segmented. | Test a stain-aware foreground gate and rejection of thin or weakly stained boundary fragments. |
| 9 | human_oesophagus_27.png | 0.1704 | 0.1028 | 11 | 14 | The predicted pixels lie inside annotated regions but form tiny disconnected interior fragments; large nuclear interiors remain absent. | Test larger-window thresholding or region growing from nuclear seeds; evaluate fragmentation separately from count. |
| 10 | mouse_subscapula_12.png | 0.1018 | 0.1089 | 4 | 15 | The prediction follows long curving compartment walls and junctions rather than only the four annotated nuclei. | Test thin-boundary suppression and shape constraints that distinguish walls from compact blobs. |
| 11 | human_oesophagus_15.png | 0.1634 | 0.1129 | 73 | 50 | Closely spaced oval nuclei are visible, but most of their area is missed; remaining predictions are small internal fragments. | Test multi-scale thresholding and less destructive morphology; consider seed-based region filling. |
| 12 | human_brain_3.png | 0.1069 | 0.1189 | 15 | 117 | Most annotated nuclei overlap predicted regions, but a dense field of small irregular texture responses produces many extra components. | Test stain-specific contrast and a texture/shape-based rejection stage on development images. |
| 13 | human_cerebellum_12.png | 0.0995 | 0.1294 | 5 | 114 | The five annotated dark nuclei are largely covered, but the granular purple background is also strongly segmented. | Test hematoxylin-focused segmentation and compact blob filtering to suppress granular background. |
| 14 | mouse_kidney_11.png | 0.1946 | 0.1306 | 29 | 23 | Weakly contrasted nuclei at multiple locations are wholly missed or partially retained; some unrelated tissue is also selected. | Test stain-channel contrast and larger adaptive neighborhoods; evaluate less aggressive small-object removal. |
| 15 | mouse_kidney_12.png | 0.1962 | 0.1343 | 27 | 26 | Many faint oval nuclei are blue in the overlay, while small false-positive islands compensate numerically for missed objects. | Test stain-channel enhancement, adaptive region filling and less aggressive cleanup; assess spatial overlap, not count alone. |
| 16 | mouse_muscle_tibia_04.png | 0.1034 | 0.1346 | 4 | 21 | Curved borders along muscle-like fibers and elongated interfaces are detected in addition to the four annotated nuclei. | Test boundary suppression and compactness/elongation constraints, preserving genuine elongated nuclei. |
| 17 | mouse_muscle_tibia_12.png | 0.1069 | 0.1374 | 4 | 22 | Long diagonal fiber interfaces are misclassified as nuclei, along with small fragments; some annotated pixels are also missed. | Test directional line suppression or stain-guided shape selection for elongated artifacts. |
| 18 | human_cerebellum_8.png | 0.1219 | 0.1410 | 12 | 130 | Dark annotated nuclei are mostly recovered, including border objects, but diffuse granular texture adds many false components. | Test hematoxylin-specific contrast and candidate shape/intensity filtering, with border-safe validation. |
| 19 | human_muscle_9.png | 0.1179 | 0.1455 | 4 | 27 | Fiber-related streaks and irregular patches are detected above the bottom-edge annotated cluster, which is only partly covered. | Test boundary suppression and region refinement near crowded or cropped nuclei; retain edge-touching objects. |
| 20 | mouse_subscapula_32.png | 0.1190 | 0.1458 | 3 | 24 | Curving compartment boundaries and junctions are segmented along with the three annotated nuclei. | Test thin-line removal and stain-guided compactness filtering, preserving true nuclear regions near boundaries. |

## Discussion

1. **Background texture and non-nuclear boundaries.** In the 14 false-positive-dominated cases, the thresholded masks already contain many spurious regions. Post-processing increases IoU in all 14, but does not remove enough artifacts. In sparse-annotation images even a modest absolute false-positive area can dominate the union. For rank 1, both annotated nuclei are recovered in pixel terms (recall 1.0), but 19,874 false-positive pixels yield IoU 0.0323. For rank 18, the true count is 12 while 130 components are predicted. This supports testing classical color/stain separation and shape-aware artifact rejection in future work.
2. **Incomplete nuclear interiors.** The four oesophageal cases and two kidney cases have low recall and show faint, partial or missing nuclear regions. Their thresholded masks are already incomplete; in all six, final IoU is below threshold-only IoU, consistent with further loss during post-processing. The exported evidence does not isolate a single cleanup operation as causal. Rank 4 has precision 0.9904 but recall 0.0843, showing that the pipeline is too selective for that image. Future work should assess larger adaptive neighborhoods, less restrictive threshold offsets, or less aggressive cleanup on development data.
3. **Counting is not localization.** Rank 15 predicts 26 components against 27 annotated nuclei (absolute count error 1), but IoU is only 0.1343. Several true nuclei are missed while false components are introduced; a similar total count can hide poor spatial agreement. Rank 9 also shows fragmentation with 14 predicted components versus 11 true nuclei despite false-negative-dominated pixel errors. Counting and segmentation metrics must be reported together.
4. **Scope and test discipline.** The proposals are hypotheses for future development or a new validation set, not tested improvements or changes to the frozen pipeline. No thresholds, filters or morphology settings were tuned using the held-out test cases. These observations are based on image appearance and reference annotations, not histopathological diagnosis. Team members should independently review the visual evidence before submission.

## Conclusion

The frozen pipeline handles many clean nuclear regions but struggles with non-nuclear tissue structures and weak-contrast nuclei of varying sizes. The worst-case inspection gives a transparent explanation for both spatial segmentation errors and count errors. Future work should prioritize stain-aware foreground selection, scale-sensitive thresholding and conservative shape-aware morphology, with all changes evaluated on development data rather than this held-out test set.
