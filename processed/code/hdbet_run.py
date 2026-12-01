"""HD-BET brain masks with minimal worker processes (the stock CLI spawns 12, exhausting
Windows commit memory). Same model and settings as `hd-bet -device cuda` (TTA on).
Usage: python hdbet_run.py <in_dir> <out_dir>   -> <out_dir>/<name>_bet.nii.gz"""
import os, sys
import torch
from batchgenerators.utilities.file_and_folder_operations import nifti_files, join, maybe_mkdir_p
from HD_BET.hd_bet_prediction import get_hdbet_predictor

if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]
    maybe_mkdir_p(dst)
    inputs = nifti_files(src)
    outs = [join(dst, os.path.basename(i)[:-7] + "_bet.nii.gz") for i in inputs]
    pred = get_hdbet_predictor(use_tta=True, device=torch.device("cuda"))
    pred.predict_from_files([[i] for i in inputs], outs, save_probabilities=False, overwrite=True,
                            num_processes_preprocessing=1, num_processes_segmentation_export=1,
                            folder_with_segs_from_prev_stage=None, num_parts=1, part_id=0)
