# Team Contributions

## CSE281 — NuInsSeg-DIP

The following contribution record is based on the integrated project branches and Git commit history.

| Contributor | Work package |
|---|---|
| Donia Ali | Dataset preparation, exploratory analysis, baselines, metrics, pipeline integration, optimization, controlled ablations, noise robustness, final configuration freezing, held-out evaluation, failure analysis, and Colab CPU verification. |
| yosefHelmy | Image enhancement experiments and quantitative comparisons. |
| Yassin Nader | Image restoration and frequency-domain analysis. |
| omar sherif | Segmentation and edge detection analysis. |
| ASherif30 | Morphology and evaluation reference files. |

Git account names are retained where full academic names have not yet been confirmed.

## Individual evidence and confirmation

The following maps work-package commits to candidate NumPy operations and saved experiment families. These are module-level associations, not proof that a named person personally wrote each function. Each member must confirm at least two operations and one experiment they actually implemented or ran.

| Contributor | Git evidence | Candidate NumPy operations | Experiment evidence |
|---|---|---|---|
| Donia Ali | `958ace3`, `3cfac8e`, `d7394fd`, `d4c7f6a` | `metrics.iou`, `metrics.dice`, `data.reduce_gray_levels` | `ablation_summary.csv`, `noise_robustness_summary.csv` |
| yosefHelmy | `87261da`, `153024a` | `enhancement.negative`, `enhancement.gamma`, `enhancement.correlate` | `enhancement_comparison.csv`, `smoothing_comparison.csv` |
| Yassin Nader | `d9968cc` | `frequency.spectrum`, `frequency.lowpass`, `restoration.order_filter` | `frequency_comparison.csv`, `restoration_comparison.csv` |
| omar sherif | `b8aecbe` | `segmentation.otsu`, `segmentation.point_response`, `segmentation.line_response` | `threshold_comparison.csv`, `point_line_comparison.csv` |
| ASherif30 | `137a42b` | `morphology.binary_op` (erosion/dilation), `morphology.binary_closing` | `morphology_comparison.csv`, `count_evaluation_summary.csv` |

The team lead confirmed that `Yassin Nader` and `yassinaader` refer to the same person. All 311 historical experiment-log entries are labeled Donia; this is preserved and does not independently establish individual experiment execution. Member confirmations remain pending. `measure` uses SciPy labeling and is not a pure NumPy implementation.

## Integration

The five Phase 3 work-package branches were verified as merged into the final evaluation branch.

The project preserves historical experiment records and contributor commit history.

## AI Assistance Disclosure

AI tools assisted with code development, experiment design, debugging, numerical validation, documentation, and interpretation of results.

Team members are responsible for understanding, reviewing, and validating their actual contributions.

Reported numerical results are based on executed experiments and saved evaluation artifacts.

Contribution records must reflect work genuinely performed by each team member.