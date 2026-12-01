# IXI T2 Brain MRI — Preprocessed and Ready to Use

Preprocessed T2-weighted brain MRI from the [IXI dataset](https://brain-development.org/ixi-dataset/)
(healthy adults, three London sites). Every scan is skull-stripped, denoised, bias-corrected,
affinely registered to MNI152 space at 1 mm and intensity-scaled to [0, 1].

## Contents

| Path | Description |
|---|---|
| `images/<subject>_T2w_mni.nii.gz` | Preprocessed T2w, 193×229×193, 1 mm isotropic, float32, [0, 1], zero outside brain |
| `masks/<subject>_brainmask_mni.nii.gz` | Binary brain mask in MNI space |
| `transforms/<subject>_to_mni_affine.mat` | ANTs affine (native RAS → MNI), for mapping results back to native space |
| `labels.csv` | One row per subject: demographics, split, QC and acquisition metadata |
| `qc.csv` | Raw per-subject QC metrics |
| `starter_notebook.ipynb` | Loading, visualisation and a PyTorch `Dataset` example |
| `code/` | The exact scripts used to produce this dataset |

## Sites

| Site | Scanner |
|---|---|
| Guys | Guy's Hospital, Philips 1.5 T |
| HH | Hammersmith Hospital, Philips 3 T |
| IOP | Institute of Psychiatry, GE 1.5 T |

Three sites and two field strengths make the data useful for harmonisation and domain-shift work.

## Pipeline

1. Reorient raw NIfTI to RAS (nibabel).
2. Brain extraction with **HD-BET** (GPU, test-time augmentation on).
3. Non-local-means **Rician denoising** inside the brain mask (ANTs `DenoiseImage`).
4. **N4 bias-field correction** inside the brain mask (ANTs).
5. **Affine registration** (rigid → affine, Mattes MI) of the skull-stripped brain to the
   skull-stripped **MNI152NLin2009cAsym T2w 1 mm** template (TemplateFlow); linear interpolation
   for images, label interpolation for masks.
6. **Intensity scaling**: clip to the 0.5–99.5th percentile within the brain, rescale to [0, 1],
   set background to 0.

Registration is affine only (no non-linear warp), so individual anatomy such as atrophy and
ventricle size is kept. That matters for brain-age and other morphology tasks.

## `labels.csv` columns

| Column | Meaning |
|---|---|
| `subject` | e.g. `IXI002-Guys-0828` |
| `ixi_id` | Numeric IXI ID (join key to `IXI.xls`) |
| `site`, `scanner` | Acquisition site and scanner |
| `age`, `sex` | From the official IXI demographics (`IXI.xls`); empty if not recorded |
| `split` | `train` / `val` / `test` (80/10/10 by subject, stratified by age quintile × site), or `excluded` |
| `qc_pass` | Passed automated QC (see below) |
| `dice` | Dice of the registered brain mask against the MNI brain mask |
| `ncc`, `ncc_robust_z` | Correlation with the template and its robust z-score across subjects |
| `native_brain_ml` | Brain volume in native space (mL) |
| `native_shape`, `native_voxel_mm`, `native_max_voxel_mm` | Original acquisition grid. Some scans have thick slices; filter on `native_max_voxel_mm` if needed |

**QC**: every scan has Dice ≥ 0.945 against the MNI brain mask. All NCC outliers (robust z < −3.5)
were reviewed visually. Most turned out to be older brains with real atrophy, so they were **kept**,
because excluding them would bias the age distribution; `qc_note` records the review. Only scans
with confirmed artefacts (e.g. IXI175, severe motion) get `qc_pass = False`.
**`split = excluded`** covers QC failures and subjects with no recorded age or sex. Their images
are still included and are fine for self-supervised work.

## Suggested uses

Brain-age regression · sex classification · tissue segmentation · multi-site harmonisation ·
self-supervised / foundation-model pretraining · anomaly detection with healthy brains as the
normal reference · fine-tuning pretrained 3D models · teaching medical-imaging basics.

## License and citation

The IXI data is released under **CC BY-SA 3.0**, and so is this derivative.
Please credit the IXI project (brain-development.org) and cite the tools:
HD-BET (Isensee et al., 2019), ANTs (Avants et al., 2011), N4 (Tustison et al., 2010),
MNI152NLin2009cAsym (Fonov et al., 2011) via TemplateFlow (Ciric et al., 2022).
