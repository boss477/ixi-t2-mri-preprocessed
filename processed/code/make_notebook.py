"""Write starter_notebook.ipynb into the processed dataset dir. Usage: python make_notebook.py <processed dir>"""
import json, sys
from pathlib import Path

cells = [
    ("markdown", "# IXI T2 (preprocessed): starter notebook\nLoad the labels, look at a scan, and build a PyTorch dataset for brain-age regression."),
    ("code", "import pandas as pd, numpy as np, nibabel as nib, matplotlib.pyplot as plt\nfrom pathlib import Path\nROOT = Path('.')  # change to the dataset folder\ndf = pd.read_csv(ROOT / 'labels.csv')\ndf.head()"),
    ("code", "print(df.split.value_counts())\nprint(df.groupby('site').age.describe().round(1))\ndf[df.split != 'excluded'].hist(column='age', by='split', bins=20, figsize=(10, 3), layout=(1, 3));"),
    ("code", "row = df[df.qc_pass].iloc[0]\nimg = nib.load(ROOT / row.image).get_fdata()\nprint(row.subject, img.shape, img.min(), img.max())\nx, y, z = (s // 2 for s in img.shape)\nfig, ax = plt.subplots(1, 3, figsize=(12, 4))\nfor a, sl in zip(ax, [img[:, :, z].T, img[:, y, :].T, img[x, :, :].T]):\n    a.imshow(sl, cmap='gray', origin='lower'); a.axis('off')\nplt.suptitle(f\"{row.subject}  age={row.age}  sex={row.sex}  site={row.site}\");"),
    ("markdown", "## PyTorch dataset (brain-age)\nImages are already in [0, 1], so no extra normalisation is needed. Center-crop to 160×192×160 to drop the empty border."),
    ("code", "import torch\nfrom torch.utils.data import Dataset, DataLoader\n\nclass IXIT2(Dataset):\n    def __init__(self, df, root, crop=(160, 192, 160)):\n        self.df, self.root, self.crop = df.reset_index(drop=True), Path(root), crop\n    def __len__(self):\n        return len(self.df)\n    def __getitem__(self, i):\n        r = self.df.iloc[i]\n        a = nib.load(self.root / r.image).get_fdata(dtype=np.float32)\n        s = [(d - c) // 2 for d, c in zip(a.shape, self.crop)]\n        a = a[s[0]:s[0]+self.crop[0], s[1]:s[1]+self.crop[1], s[2]:s[2]+self.crop[2]]\n        return torch.from_numpy(a)[None], torch.tensor(r.age, dtype=torch.float32)\n\ntrain = IXIT2(df[df.split == 'train'], ROOT)\nloader = DataLoader(train, batch_size=4, shuffle=True, num_workers=0)\nx, y = next(iter(loader)); print(x.shape, y)"),
    ("markdown", "## Tips\n- Use `site` as a covariate or as a harmonisation target; HH is 3 T, the other two sites are 1.5 T.\n- `native_max_voxel_mm` > 2 marks thick-slice acquisitions. Exclude these or use them for robustness tests.\n- Rows with `split == 'excluded'` still have valid images and work for self-supervised pretraining."),
]
nb = {"nbformat": 4, "nbformat_minor": 5, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
      "cells": [{"cell_type": t, "metadata": {}, "source": s.splitlines(True),
                 **({"outputs": [], "execution_count": None} if t == "code" else {})} for t, s in cells]}
Path(sys.argv[1], "starter_notebook.ipynb").write_text(json.dumps(nb, indent=1))
print("wrote notebook")
