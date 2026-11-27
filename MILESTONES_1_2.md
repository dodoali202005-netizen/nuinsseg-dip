# CSE281 – Milestone 1 (Topic settled) and Milestone 2 (Baselines ready)

## Milestone 1 – Problem, dataset, metric, roles

### 1. Problem statement (one paragraph)
A pathology teaching lab needs the nuclei in H&E-stained tissue images marked
automatically so that nuclei area fraction and count can be measured without
tracing each nucleus by hand. The pipeline takes a 512x512 RGB (8-bit) H&E image
and outputs a binary nuclei mask plus measurements (nuclei count, total area,
bounding boxes). A wrong output costs the user time: missed nuclei under-estimate
cellularity, and false nuclei (stain, folds, cytoplasm) inflate it. This is a
course project, not a diagnostic tool.

### 2. Input / output
- Input: uint8 RGB, 512x512, 0-255, converted once in `data.load_image`.
- Output: boolean mask (True = nucleus) and a table of count / area / bounding boxes.
- Ground truth: the dataset's manual nuclei masks, binarised (label > 0).

### 3. Primary metric: IoU (Jaccard), per image, mean +- std on the test set
Justification: nuclei cover a small fraction of the image, so pixel accuracy would be
about 80-90% for an all-background answer and says nothing. IoU penalises both missed
nuclei (FN) and false nuclei (FP) in one number. Secondary: Dice, and absolute count
error after connected-component labelling (Milestone 3+).

### 4. Dataset check against the spec criteria (NuInsSeg, Zenodo 10518968)
| Criterion | Status |
|---|---|
| Size >= 100 images or >= 20 with masks | 665 patches, all with manual masks (per the Sci. Data paper) |
| Ground truth for every test image | Yes, manual nuclei masks, 30,000+ nuclei |
| Task needs object/background separation | Yes (mask, count, area) |
| >= 2 real-world problems | Stain/intensity variation inside one image, touching nuclei, folded tissue and out-of-focus areas (reported by the authors); verify low contrast / noise yourselves in the analysis notebook |
| Not a toy | Real histology images, one threshold will not solve it |
| Licence permits academic use | NOT VERIFIED by me: open the Zenodo page, read the licence, paste it in `data/README.md` and cite the paper (DOI 10.1038/s41597-024-03117-2) |
| Feasibility < 10 min on Colab CPU | Classical ops on 512x512 images are fast; if the full set is slow, time it in Milestone 2 and use the test split only for the timing claim |
| No ML | Classical pipeline only, do not use any trained model |

Folder names in `src/data.py` (`tissue images`, `mask binary`) are my best guess:
unzip the dataset and fix the two constants if they differ.

### 5. Roles (team of 6; for 5, merge roles 1 and 2)
1 Tech Lead  Data and Baseline | 2 Enhancement  | 3 Restoration and Frequency |
4 Segmentation | 5 Morphology and Evaluation. 


## Milestone 2 – Image analysis, split, metrics, baselines

