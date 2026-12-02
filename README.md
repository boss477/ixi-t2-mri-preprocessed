# IXI T2-Weighted Brain MRI — Preprocessing Pipeline & QC

![IXI T2-Weighted Brain MRI Cover](cover_banner.png)

[![Dataset on Kaggle](https://img.shields.io/badge/Kaggle-Dataset-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/fawazhamed/ixi-t2-brain-mri-preprocessed)
[![License: CC BY-SA 3.0](https://img.shields.io/badge/License-CC%20BY--SA%203.0-lightgrey.svg)](https://creativecommons.org/licenses/by-sa/3.0/)

End-to-end preprocessing pipeline, quality control (QC) reports, demographic/split labels, and a PyTorch starter notebook for **578 T2-weighted brain MRI scans** from the [IXI Dataset](https://brain-development.org/ixi-dataset/).

> **Download the preprocessed 3D NIfTI dataset (~3.85 GB):** [Kaggle — IXI T2 Brain MRI - Preprocessed](https://www.kaggle.com/datasets/fawazhamed/ixi-t2-brain-mri-preprocessed)

---

## Preprocessing Pipeline

Every scan is processed through a deterministic 6-stage neuroimaging pipeline:

| Stage | Operation | Tool / Method |
|---|---|---|
| 1 | Orientation standardization | Reorient raw NIfTI to `RAS` (`nibabel`) |
| 2 | Skull stripping | **HD-BET** (GPU, test-time augmentation enabled) |
| 3 | Denoising | Non-local-means Rician denoising inside brain mask (ANTs `DenoiseImage`) |
| 4 | Bias-field correction | **N4ITK** bias-field correction inside brain mask (ANTs) |
| 5 | Spatial normalization | Rigid → Affine registration (Mattes MI) to skull-stripped **MNI152NLin2009cAsym T2w 1 mm** |
| 6 | Intensity normalization | Clip to 0.5–99.5th percentile within brain mask, rescale to `[0, 1]`, zero background |

Registration is **affine-only** (no non-linear warp) so individual anatomical morphology (e.g., atrophy, ventricle size) is preserved for brain-age and morphology tasks.

---

## Repository Structure

```text
├── code/
│   ├── preprocess.py          # Main 6-stage preprocessing pipeline
│   ├── hdbet_run.py           # HD-BET wrapper
│   ├── build_dataset.py       # Stratified train/val/test split & labels.csv builder
│   ├── qc_montage.py          # Visual QC montage generator
│   └── make_notebook.py       # Starter notebook generator
├── processed/
│   ├── README.md              # Dataset card
│   ├── labels.csv             # Subject metadata, demographics, stratified splits & QC
│   ├── qc.csv                 # Raw per-subject QC metrics (Dice, NCC, native volume)
│   └── starter_notebook.ipynb # PyTorch Dataset + visualization example
├── qc_random8.png             # Random 8-subject QC montage
├── qc_flagged.png             # Visual review montage of NCC outliers
├── qc_test5.png               # Initial 5-subject test montage
├── run_full.log               # Full preprocessing run log
└── run_fix.log                # Final rerun/fix log (578/578 complete)
```

---

## Quality Control (QC)

- All **578** scans achieve **Dice ≥ 0.945** against the MNI152 brain mask.
- NCC outliers (`robust z < -3.5`) were visually reviewed in `qc_flagged.png` and documented in `labels.csv` (`qc_note`).

### Random Sample QC Montage
![Random 8 QC Montage](qc_random8.png)

### Flagged Outlier Review Montage
![Flagged QC Montage](qc_flagged.png)

---

## License & Citation

The IXI dataset and this derivative are released under **CC BY-SA 3.0**. Please credit the [IXI project](https://brain-development.org/ixi-dataset/) and cite:
- **HD-BET:** Isensee et al., *Human Brain Mapping*, 2019
- **ANTs:** Avants et al., *NeuroImage*, 2011
- **N4ITK:** Tustison et al., *IEEE TMI*, 2010
- **MNI152NLin2009cAsym / TemplateFlow:** Fonov et al., 2011; Ciric et al., 2022
