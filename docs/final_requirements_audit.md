# Mandatory requirements audit (bonus excluded)

Source: CSE281 Course Project Specification, sections 3–8. Updated on branch `phase4-final-evaluation` following verified commit `d57ef1b` and the mandatory `src/` code quality fix.

| Requirement | Status | Evidence / remaining action |
|---|---|---|
| Data, split, ground truth, license | Saved evidence | `configs/split_manifest.csv`; `docs/dataset_license.md`; `PHASE_4.md` |
| Resolution and gray levels | Saved evidence | `experiments/resolution_*`; `src/run_resolution_comparison.py` |
| Enhancement, restoration, frequency, segmentation, morphology | Implemented | `src/` modules and stage experiment CSVs; full per-method visual review still required |
| Three pipelines and development tuning | Saved evidence | `configs/`; `experiments/optimized_pipelines_summary.csv`; `docs/pipeline_design.md` |
| Spatial/frequency comparison | Saved evidence | `experiments/spatial_frequency_comparison.csv` |
| Ablations and robustness | Saved evidence | `experiments/ablation_summary.csv`; `experiments/noise_robustness_summary.csv` |
| Frozen test evaluation and failure analysis | Saved evidence | `experiments/final_test_per_image.csv`; `docs/failure_analysis.md`; `results/final_test/` |
| Held-out baselines and object tables | Completed (commit `d57ef1b`) | `src/complete_test_evidence.py`; `experiments/test_baselines_comparison.csv` (3 methods, 202 images: trivial mean IoU `0.1679`, Otsu+open3 `0.3593`, frozen C `0.4102`), `test_baselines_per_image.csv` (404 rows), `test_image_measurements.csv` (202 images), `test_component_measurements.csv` (10,818 objects) |
| Dataset download | Metadata verified; offline downloader tests passed; full download pending | `data/download_dataset.py` |
| Results notebook | Executed on Windows | `notebooks/02_results.ipynb`; `notebooks/02_results_executed.ipynb` |
| NumPy/library equivalence, examples, border handling | Partial verification | `tests/` (209/209 passed in archive review) and `docs/hand_worked_examples.md`; mapping covers listed reference operations, not every possible method |
| Individual authorship and two NumPy operations per member | Unverified | `CONTRIBUTIONS.md`; Git module-level evidence mapped; individual function and experiment confirmation required; historical authors preserved unchanged |
| Code quality | Verified complete | `docs/code_quality_audit.md`: 163/163 functions documented (0 missing), 40/40 module docstrings, 0 lines > 95 chars, 0 unused top-level imports, 0 hard-coded paths, 0 BGR/RGB errors, 0 warning suppressions, 188/188 tests passed in 44.24s |
| Runtime and reproducibility | Saved evidence | `PHASE_4.md`; `docs/reproducibility.md`; `experiments/colab_cpu_comparison.csv` |
| CLI demo | Existing | `src/run_pipeline.py`; final live demonstration pending |
| Report, slides, final tag, defense | Pending | Final submission deliverables; not part of this commit |

Protected frozen configurations, experiment results, held-out test metrics, manual failure analysis, baseline evaluation results, object measurement tables, and historical experiment authorship remain unchanged. No bonus work was undertaken.
