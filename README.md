# NuInsSeg nuclei segmentation (CSE281 DIP project)

Classical image-processing pipeline for nuclei segmentation in H&E images.
See `MILESTONES_1_2.md`, `data/README.md`, `configs/split.yaml`.

    pip install -r requirements.txt
    pytest -q
    python -m src.run_baselines --root data/raw --author your_name
