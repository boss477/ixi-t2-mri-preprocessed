"""IXI T2 preprocessing: reorient -> HD-BET skull strip (GPU) -> Rician denoise -> N4
-> affine registration to MNI152NLin2009cAsym 1 mm -> robust [0,1] intensity scaling.

Resumable: every stage skips subjects whose output already exists.
Usage:
  python preprocess.py --raw <kaggle versions/1 dir> --out D:\\IXI\\processed [--limit 5] [--workers 4]
"""
import argparse, os, re, subprocess, sys, time, traceback
from pathlib import Path
from multiprocessing import Pool

import numpy as np
import nibabel as nib

REF = Path(r"D:\IXI\ref")
TPL = REF / "MNI152NLin2009cAsym_res-01_T2w.nii.gz"
TPL_MASK = REF / "MNI152NLin2009cAsym_res-01_desc-brain_mask.nii.gz"
ID_RE = re.compile(r"^(IXI\d{3})-(Guys|HH|IOP)-(\d{4})")


def find_subjects(raw_dir):
    subs = []
    for d in sorted(Path(raw_dir).iterdir()):
        m = ID_RE.match(d.name)
        if not m:
            continue
        files = [d] if d.is_file() else sorted(d.glob("*.nii*"))
        if files:
            subs.append((f"{m.group(1)}-{m.group(2)}-{m.group(3)}", m.group(2), files[0]))
    return subs


def stage_reorient(subs, work):
    """Copy raw to RAS-oriented .nii.gz (HD-BET input)."""
    d = work / "ras"; d.mkdir(parents=True, exist_ok=True)
    for sid, _, f in subs:
        out = d / f"{sid}_0000.nii.gz"
        if out.exists():
            continue
        img = nib.as_closest_canonical(nib.load(str(f)))
        img = nib.Nifti1Image(np.asanyarray(img.dataobj).astype(np.float32), img.affine, img.header)
        img.set_data_dtype(np.float32)
        nib.save(img, str(out))
    return d


def stage_hdbet(subs, work):
    """Skull strip with HD-BET on GPU, batched over a folder of pending inputs."""
    ras, bet = work / "ras", work / "bet"; bet.mkdir(exist_ok=True)
    pending = [s for s, _, _ in subs if not (bet / f"{s}_bet_mask.nii.gz").exists()]
    if not pending:
        return
    tmp_in, tmp_out = work / "hdbet_in", work / "hdbet_out"
    # small chunks: nnU-Net prefetching over hundreds of cases exhausts RAM on Windows
    for c in range(0, len(pending), 20):
        chunk = pending[c:c + 20]
        for d in (tmp_in, tmp_out):
            d.mkdir(exist_ok=True)
            for f in d.glob("*"):
                f.unlink()
        for s in chunk:
            os.link(ras / f"{s}_0000.nii.gz", tmp_in / f"{s}.nii.gz")
        cmd = [sys.executable, "-I", str(Path(__file__).with_name("hdbet_run.py")), str(tmp_in), str(tmp_out)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode:
            print(r.stderr[-3000:], flush=True)
            raise RuntimeError(f"hd-bet chunk {c} failed")
        # HD-BET writes the mask as <name>_bet.nii.gz
        for s in chunk:
            (tmp_out / f"{s}_bet.nii.gz").replace(bet / f"{s}_bet_mask.nii.gz")
        print(f"hd-bet {c + len(chunk)}/{len(pending)}", flush=True)


def process_one(args):
    sid, work, out = args
    import ants
    final = out / "images" / f"{sid}_T2w_mni.nii.gz"
    if final.exists():
        return sid, "skip", None
    t0 = time.time()
    try:
        raw = ants.image_read(str(work / "ras" / f"{sid}_0000.nii.gz"))
        mask = ants.image_read(str(work / "bet" / f"{sid}_bet_mask.nii.gz"))
        mask = ants.threshold_image(mask, 0.5, 1e9, 1, 0)
        # HD-BET re-writes oblique headers with ~1e-5 float drift; snap mask onto the image grid
        mask = ants.copy_image_info(raw, mask)
        # 1) Rician denoise (non-local means), 2) N4 within brain mask
        den = ants.denoise_image(raw, mask, noise_model="Rician")
        n4 = ants.n4_bias_field_correction(den, mask=mask, shrink_factor=4,
                                           convergence={"iters": [50, 50, 50, 50], "tol": 1e-7})
        brain = n4 * mask
        # 3) affine (rigid -> affine) to skull-stripped MNI T2 template
        tpl = ants.image_read(str(TPL)); tmask = ants.image_read(str(TPL_MASK))
        tpl_brain = tpl * tmask
        reg = ants.registration(fixed=tpl_brain, moving=brain, type_of_transform="Affine",
                                aff_metric="mattes", aff_sampling=32, random_seed=42)
        warped = ants.apply_transforms(tpl, brain, reg["fwdtransforms"], interpolator="linear")
        wmask = ants.apply_transforms(tpl, mask, reg["fwdtransforms"], interpolator="genericLabel")
        # 4) robust intensity scaling inside the brain: clip [0.5, 99.5] pct -> [0, 1]
        a, m = warped.numpy(), wmask.numpy() > 0
        lo, hi = np.percentile(a[m], [0.5, 99.5])
        a = np.clip((a - lo) / (hi - lo), 0, 1) * m
        img = ants.from_numpy(a.astype(np.float32), origin=tpl.origin, spacing=tpl.spacing,
                              direction=tpl.direction)
        for sub in ("images", "masks", "transforms"):
            (out / sub).mkdir(parents=True, exist_ok=True)
        ants.image_write(wmask, str(out / "masks" / f"{sid}_brainmask_mni.nii.gz"))
        ants.write_transform(ants.read_transform(reg["fwdtransforms"][0]),
                             str(out / "transforms" / f"{sid}_to_mni_affine.mat"))
        ants.image_write(img, str(final))  # written last => marks subject done
        # QC metrics
        tm = tmask.numpy() > 0
        dice = 2 * (m & tm).sum() / (m.sum() + tm.sum())
        t, x = tpl_brain.numpy()[tm], a[tm]
        ncc = float(np.corrcoef(t, x)[0, 1])
        native_ml = float(mask.numpy().sum() * np.prod(mask.spacing) / 1000)
        return sid, "ok", dict(dice=round(float(dice), 4), ncc=round(ncc, 4),
                               native_brain_ml=round(native_ml, 1),
                               seconds=round(time.time() - t0, 1))
    except Exception:
        return sid, "error", traceback.format_exc()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    out = Path(a.out); work = out / "_work"; work.mkdir(parents=True, exist_ok=True)
    subs = find_subjects(a.raw)
    if a.limit:
        subs = subs[: a.limit]
    print(f"{len(subs)} subjects", flush=True)
    stage_reorient(subs, work); print("reorient done", flush=True)
    stage_hdbet(subs, work); print("hd-bet done", flush=True)

    os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = str(max(1, 20 // a.workers))
    import csv
    qc_path = out / "qc.csv"
    new = not qc_path.exists()
    site = {s: st for s, st, _ in subs}
    with Pool(a.workers) as pool, open(qc_path, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["subject", "site", "dice", "ncc", "native_brain_ml", "seconds"])
        for i, (sid, status, info) in enumerate(
                pool.imap_unordered(process_one, [(s, work, out) for s, _, _ in subs]), 1):
            if status == "ok":
                w.writerow([sid, site[sid], info["dice"], info["ncc"], info["native_brain_ml"], info["seconds"]])
                fh.flush()
                print(f"[{i}/{len(subs)}] {sid} ok {info}", flush=True)
            elif status == "error":
                print(f"[{i}/{len(subs)}] {sid} ERROR\n{info}", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
