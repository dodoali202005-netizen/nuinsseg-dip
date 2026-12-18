# Reproducibility Guide

## 1. Verified Environment

- Python 3.11.9
- NumPy 1.26.4
- SciPy 1.13.1
- OpenCV 4.10.0
- scikit-image 0.24.0
- CPU execution
- Fixed dataset split seed: 42

Dependencies are pinned in `requirements.txt`.

## 2. Repository Setup

```bash
git clone https://github.com/dodoali202005-netizen/nuinsseg-dip.git
cd nuinsseg-dip
git checkout phase4-final-evaluation
python -m pip install -r requirements.txt
```

## 3. Dataset Preparation

Download NuInsSeg from:

https://zenodo.org/records/10518968

Extract the dataset into:

`data/raw/NuInsSeg/`

Preserve the original organ directories and annotation structure.

Expected dataset split:

- Total: 665 images
- Development: 463 images
- Held-out test: 202 images
- Overlap: 0

## 4. Automated Tests

```bash
python -m pytest -q
```

Final verified local result: 185 passed.

## 5. Single-Image Demonstration

```bash
python -m src.run_pipeline "path/to/image.png" --pipeline C --out results/demo_C
```

The demonstration exports intermediate processing stages, the final segmentation mask, and connected-component measurements.

## 6. Development Experiments

```bash
python -m src.run_experiments --author YOUR_NAME
python -m src.run_ablation_studies
python -m src.run_noise_robustness
```

These experiments use development images for pipeline comparison, controlled ablations, and robustness analysis.

## 7. Final Held-Out Evaluation

The final configuration is stored in:

`configs/pipeline_final.json`

Run:

```bash
python -m src.evaluate
```

Do not modify the frozen configuration using held-out test results.

Preserve existing experiment logs, test outputs, and manual failure annotations before rerunning experiments. Evaluation scripts may regenerate output files.

## 8. Google Colab CPU Setup

Select CPU as the runtime hardware accelerator.

Clone the repository:

```python
!git clone -b phase4-final-evaluation https://github.com/dodoali202005-netizen/nuinsseg-dip.git
%cd /content/nuinsseg-dip
```

Create a compatible Python environment:

```python
!pip install -q uv
!uv python install 3.11.9
!uv venv /content/nuinsseg-env --python 3.11.9
!uv pip install --python /content/nuinsseg-env/bin/python -r requirements.txt
```

Upload and extract the dataset into `data/raw/NuInsSeg/`.

For a lightweight evaluation dataset, retain all 665 tissue images, all 665 corresponding binary masks, and the 202 held-out instance annotations. Preserve their original relative paths.

Run the evaluation:

```python
!MPLBACKEND=Agg /content/nuinsseg-env/bin/python -m src.evaluate
```

The Agg backend avoids incompatibilities with Colab's inline Matplotlib backend.

## 9. Verified Results

- Test images: 202
- Mean IoU: 0.410177
- Mean Dice: 0.561410
- Windows evaluation time: 13.04 seconds
- Colab CPU evaluation time: 16.92 seconds
- Runtime requirement: PASS

Evaluation wall time excludes initial annotation validation and failure visualization export.

## 10. Configuration Integrity

Windows and Linux may use different line endings, resulting in different raw SHA256 hashes.

Canonical JSON SHA256:

`82cceace5ab1fa8055327158ffa187b1b86687754a6af5ec1e726018ac6e0b52`

The canonical configuration hash and reported accuracy metrics matched across both evaluated platforms.

Verification evidence:

- `experiments/colab_cpu_comparison.csv`
- `experiments/colab_cpu_verification.json`

## 11. Limitations

Exact runtime depends on hardware, system load, and environment configuration.

The project uses classical image processing methods and is intended for academic research and education, not clinical diagnosis.