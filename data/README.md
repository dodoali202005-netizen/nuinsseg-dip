# NuInsSeg Dataset

- **Source:** Zenodo (`NuInsSeg: A fully annotated dataset for nuclei instance segmentation in H&E-stained histological images`)
- **License:** Creative Commons Attribution 4.0 International (CC BY 4.0) — permits academic and research use with attribution.
- **Structure:** Place the 31 organ folders inside `data/raw/` (ignored by git). Each organ folder contains `tissue images/` (512x512 RGB H&E patches) and `mask binary/` (manual pixel-level ground truth masks).

## Citation
Mahbod, A., Polak, C., Feldmann, K., Khan, R., Gelles, K., Dorffner, G., Woitek, R., Hatamikia, S., & Ellinger, I. (2024). NuInsSeg: A fully annotated dataset for nuclei instance segmentation in H&E-stained histological images. *Scientific Data*, 11, 295. https://doi.org/10.1038/s41597-024-03117-2

## Download
From the repository root run `python data/download_dataset.py`. The script downloads official ZIP archives and verifies their Zenodo checksums before extraction. This requires internet access and sufficient disk space.
