# Mandatory requirements audit (bonus excluded)

Source: CSE281 Course Project Specification, sections 3–8. This audit is based on the supplied tracked-file archive, not a live Git checkout. No raw dataset or Git history was supplied.

| Requirement | Status | Evidence / remaining action |
|---|---|---|
| Data, split, ground truth, license | Saved evidence | configs/split_manifest.csv; docs/dataset_license.md; PHASE_4.md |
| Resolution and gray levels | Saved evidence | experiments/resolution_*; src/run_resolution_comparison.py |
| Enhancement, restoration, frequency, segmentation, morphology | Implemented | src modules and stage experiment CSVs; full per-method visual review still required |
| Three pipelines and development tuning | Saved evidence | configs; experiments/optimized_pipelines_summary.csv; docs/pipeline_design.md |
| Spatial/frequency comparison | Saved evidence | experiments/spatial_frequency_comparison.csv |
| Ablations and robustness | Saved evidence | experiments/ablation_summary.csv; noise_robustness_summary.csv |
| Frozen test evaluation and failure analysis | Saved evidence | experiments/final_test_per_image.csv; docs/failure_analysis.md; results/final_test |
| Held-out baselines and object tables | Implementation added; execution pending | python -m src.complete_test_evidence; requires original data |
| Dataset download | Implementation added; network verification pending | data/download_dataset.py |
| Results notebook | Added | notebooks/02_results.ipynb |
| NumPy/library equivalence, examples, border handling | Partial verification | tests and docs/hand_worked_examples.md; exhaustive per-operation mapping still required |
| Individual authorship and two NumPy operations per member | Unverified | CONTRIBUTIONS.md; actual Git history and member confirmation required; do not alter historical authors |
| Code quality | Partial | Existing functions require further docstring and line-length review |
| Runtime and reproducibility | Saved evidence | PHASE_4.md; docs/reproducibility.md; experiments/colab_cpu_comparison.csv |
| CLI demo | Existing | src/run_pipeline.py; final live demonstration pending |
| Report, slides, final tag, defense | Pending | Final submission deliverables; not part of this patch |

Supplemental results must not be represented as completed until the script succeeds on all 202 images. Existing test metrics and manual failure analysis must remain unchanged. No bonus work was undertaken.
