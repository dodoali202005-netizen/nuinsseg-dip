# nuinsseg-dip — Nuclei Instance Segmentation & Morphological Analysis

A classical **Digital Image Processing (DIP)** project focused on automated nuclei segmentation and morphological analysis in H&E-stained histopathology images, built on the **NuInsSeg** dataset.

> **Status:** Work in progress (Milestones 1 & 2 completed). Full pipeline benchmarks, ablation results, and usage instructions will be updated upon project completion.

---

## Project Overview

Accurate segmentation of cell nuclei in histopathology slides is a foundational step in digital pathology workflows such as cell counting, nuclear morphometry, and tissue analysis. Rather than relying on black-box deep learning models, this project investigates how well-structured **classical image processing pipelines** perform across diverse tissue types, staining variations, and densely packed cellular regions.

Key objectives:
- Build a reproducible, modular classical DIP pipeline for nuclei segmentation and instance separation.
- Evaluate segmentation quality (pixel-level overlap) and object-level counting/morphological accuracy against manual ground-truth masks.
- Analyze strengths and failure modes across different organs and staining conditions.

---

## Dataset: NuInsSeg

This project uses the **NuInsSeg** dataset (*Nuclei Instance Segmentation*), a publicly available multi-organ histopathology benchmark:

- **Total Images:** 665 H&E-stained tissue patches (`512 × 512` pixels)
- **Annotations:** 30,698 manually segmented nuclei with pixel-level instance and binary masks
- **Tissue Diversity:** 31 human and mouse organ types (e.g., liver, spleen, kidney, lung, brain, colon)
- **Split Setup:** 463 images in the development set (`dev`) and 202 images reserved for final evaluation
- **License:** Creative Commons Attribution 4.0 International (**CC BY 4.0**)
- **Reference:** Mahbod et al., *Scientific Data* (2024) — DOI: `10.1038/s41597-024-03117-2`

---

## Project Milestones

### Milestone 1 — Problem Formulation, Setup & Baselines
- Defined the nuclei segmentation and morphological analysis task, data split protocol, and evaluation metrics (IoU, Dice, and object-level metrics).
- Established a modular repository structure (`src/` for core modules, `notebooks/` for analysis, and `data/` for local dataset organization) with automated unit tests.
- Implemented and benchmarked initial reference baselines (`trivial_t127` and `otsu_open3`) across the 463 development-set images to establish starting performance benchmarks.

### Milestone 2 — Exploratory Image Analysis & Pipeline Design
- Conducted quantitative and visual exploratory analysis across organs (`notebooks/01_image_analysis.ipynb`), examining foreground–background contrast, uneven illumination, H&E stain variability, and spatial/intensity resolution trade-offs.
- Diagnosed baseline limitations in low-contrast and tightly clustered nuclear regions.
- Mapped EDA findings to candidate classical DIP stages—including contrast enhancement (CLAHE), adaptive and global thresholding, morphological filtering, and marker-controlled watershed—in preparation for multi-pipeline implementation in Milestone 3.
