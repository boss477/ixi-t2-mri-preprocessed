"""Build labels.csv (+ native acquisition metadata, QC flags, age-stratified subject split).
Usage: python build_dataset.py <raw dir> <processed dir> [IXI.xls]"""
import re, sys
from pathlib import Path
import numpy as np, pandas as pd, nibabel as nib
from sklearn.model_selection import train_test_split

raw, proc = Path(sys.argv[1]), Path(sys.argv[2])
xls = Path(sys.argv[3]) if len(sys.argv) > 3 else None
ID_RE = re.compile(r"^(IXI(\d{3}))-(Guys|HH|IOP)-(\d{4})")
FIELD = {"Guys": "1.5T Philips", "HH": "3T Philips", "IOP": "1.5T GE"}

qc = pd.read_csv(proc / "qc.csv").drop_duplicates("subject", keep="last")
rows = []
for d in sorted(raw.iterdir()):
    m = ID_RE.match(d.name)
    if not m:
        continue
    sid = f"{m.group(1)}-{m.group(3)}-{m.group(4)}"
    f = next(iter(sorted(d.glob("*.nii*")))) if d.is_dir() else d
    h = nib.load(str(f)).header
    z = [round(float(v), 4) for v in h.get_zooms()[:3]]
    rows.append(dict(subject=sid, ixi_id=int(m.group(2)), site=m.group(3), scanner=FIELD[m.group(3)],
                     native_shape="x".join(map(str, h.get_data_shape()[:3])),
                     native_voxel_mm="x".join(map(str, z)), native_max_voxel_mm=max(z),
                     image=f"images/{sid}_T2w_mni.nii.gz", mask=f"masks/{sid}_brainmask_mni.nii.gz"))
df = pd.DataFrame(rows).merge(qc.drop(columns=["site", "seconds"]), on="subject", how="left")
df = df[[ (proc / p).exists() for p in df.image ]].copy()

# QC: registration overlap with template mask, and NCC outliers (robust z)
med = df.ncc.median(); mad = (df.ncc - med).abs().median() * 1.4826
df["ncc_robust_z"] = ((df.ncc - med) / mad).round(2)
# NCC is reported but NOT used for exclusion: low-NCC subjects are mostly elderly brains with
# real atrophy (large ventricles), and dropping them would bias age. Exclusions = failed
# registration or artefacts confirmed by visual review of all NCC outliers.
VISUAL_FAIL = {"IXI175-HH-1570": "severe motion artefact"}
df["qc_note"] = df.subject.map(VISUAL_FAIL).fillna("")
df.loc[df.ncc_robust_z < -3.5, "qc_note"] = df.qc_note.where(df.qc_note != "", "low template NCC (visually OK)")
df["qc_pass"] = (df.dice >= 0.93) & ~df.subject.isin(VISUAL_FAIL)

if xls and xls.exists():
    demo = pd.read_excel(xls)
    demo.columns = [c.strip().upper() for c in demo.columns]
    demo = demo[["IXI_ID", "SEX_ID (1=M, 2=F)" if "SEX_ID (1=M, 2=F)" in demo else "SEX_ID", "AGE"]]
    demo.columns = ["ixi_id", "sex_id", "age"]
    demo = demo.dropna(subset=["age"]).groupby("ixi_id", as_index=False).first()  # dup IDs -> first valid
    demo["sex"] = demo.sex_id.map({1: "M", 2: "F"})
    df = df.merge(demo[["ixi_id", "age", "sex"]], on="ixi_id", how="left")
    df["age"] = df.age.round(2)
else:
    df["age"], df["sex"] = np.nan, None

# Split 80/10/10 by subject, stratified by age decile x site when ages exist (else by site)
ok = df.qc_pass & (df.age.notna() if df.age.notna().any() else True)
pool = df[ok]
strat = (pd.qcut(pool.age, 5, labels=False).astype(str) + "_" + pool.site) if pool.age.notna().any() else pool.site
tr, rest = train_test_split(pool.index, test_size=0.2, stratify=strat, random_state=42)
va, te = train_test_split(rest, test_size=0.5, stratify=strat.loc[rest], random_state=42)
df["split"] = "excluded"
df.loc[tr, "split"], df.loc[va, "split"], df.loc[te, "split"] = "train", "val", "test"

cols = ["subject", "ixi_id", "site", "scanner", "age", "sex", "split", "qc_pass", "qc_note", "dice", "ncc",
        "ncc_robust_z", "native_brain_ml", "native_shape", "native_voxel_mm", "native_max_voxel_mm",
        "image", "mask"]
df[cols].sort_values("ixi_id").to_csv(proc / "labels.csv", index=False)
print(df.split.value_counts().to_string())
print(df.groupby("site").size().to_string())
print("qc fails:", df.loc[~df.qc_pass, ["subject", "dice", "ncc_robust_z"]].to_string(index=False))
if df.age.notna().any():
    print(df.groupby("split").age.describe().round(1).to_string())
    print(df.groupby(["split", "sex"]).size().unstack().to_string())
