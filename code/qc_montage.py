"""Mid-slice montage (axial/coronal/sagittal) of processed images, template brain outline in red.
Usage: python qc_montage.py <processed dir> <out.png> [subject ...]   (default: first 8 subjects)"""
import sys
from pathlib import Path
import numpy as np, nibabel as nib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

proc, out_png = Path(sys.argv[1]), sys.argv[2]
files = sorted((proc / "images").glob("*_T2w_mni.nii.gz"))
if len(sys.argv) > 3:
    files = [f for f in files if any(f.name.startswith(s) for s in sys.argv[3:])]
files = files[:8]
tm = nib.load(r"D:\IXI\ref\MNI152NLin2009cAsym_res-01_desc-brain_mask.nii.gz").get_fdata() > 0
c = [s // 2 for s in tm.shape]
views = [lambda a: a[:, :, c[2]].T, lambda a: a[:, c[1], :].T, lambda a: a[c[0], :, :].T]
fig, ax = plt.subplots(len(files), 3, figsize=(7.5, 2.6 * len(files)), squeeze=False)
for r, f in enumerate(files):
    a = nib.load(str(f)).get_fdata()
    for k, v in enumerate(views):
        ax[r, k].imshow(v(a), cmap="gray", origin="lower", vmin=0, vmax=1)
        ax[r, k].contour(v(tm.astype(float)), levels=[0.5], colors="r", linewidths=0.5)
        ax[r, k].axis("off")
    ax[r, 0].set_title(f.name.split("_")[0], fontsize=8, loc="left")
plt.tight_layout(); plt.savefig(out_png, dpi=90)
print("saved", out_png)
