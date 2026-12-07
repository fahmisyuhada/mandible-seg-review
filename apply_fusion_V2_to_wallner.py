"""
apply_fusion_V2_to_wallner.py
================================
Evaluasi checkpoint modul fusi V2 (fusion_module_V2_seed{N}.pt, yang
sudah LOLOS validasi internal 4-kasus) ke Wallner-Egger.

Cara pakai:
    python apply_fusion_V2_to_wallner.py --seed 0
"""

import os
import argparse
import numpy as np
import torch
import SimpleITK as sitk
from medpy.metric.binary import dc, jc, hd95, assd
import pandas as pd

from train_fusion_module_BERSIH_v2 import SpatialFusionModule

PROB_DIR_A = "output_prob_pddca_we"
PROB_DIR_B = "output_prob_domainrand_we"
WALLNER_DIR = "wallner_egger_processed"
PAT_IDS = ["1", "2", "3", "4", "5", "6", "7", "8", "9n", "10n"]

DEVICE = torch.device("cpu")  # full-volume, hindari OOM seperti pengalaman sebelumnya


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    seed = args.seed

    checkpoint = f"fusion_module_V2_seed{seed}.pt"
    out_csv = f"eval_wallner_fusion_V2_seed{seed}.csv"
    out_pred_dir = f"output_wallner_fusion_V2_seed{seed}"
    os.makedirs(out_pred_dir, exist_ok=True)

    model = SpatialFusionModule(in_channels=2, hidden=16).to(DEVICE)
    model.load_state_dict(torch.load(checkpoint, map_location=DEVICE))
    model.eval()
    print(f"Model V2 dimuat dari {checkpoint}")

    results = []
    for pid in PAT_IDS:
        case_id = f"pat{pid}"
        prob_a = np.load(os.path.join(PROB_DIR_A, f"{case_id}.npz"))["probabilities"][1].astype(np.float32)
        prob_b = np.load(os.path.join(PROB_DIR_B, f"{case_id}.npz"))["probabilities"][1].astype(np.float32)

        x_a = torch.from_numpy(prob_a)[None, None].to(DEVICE)
        x_b = torch.from_numpy(prob_b)[None, None].to(DEVICE)
        x = torch.cat([x_a, x_b], dim=1)

        with torch.no_grad():
            pred_prob = model(x)[0, 0].numpy()
        pred_mask = (pred_prob > 0.5).astype(np.uint8)

        ref_img = sitk.ReadImage(os.path.join(WALLNER_DIR, f"{case_id}_0000.nii.gz"))
        pred_img = sitk.GetImageFromArray(pred_mask)
        pred_img.CopyInformation(ref_img)
        sitk.WriteImage(pred_img, os.path.join(out_pred_dir, f"{case_id}.nii.gz"))

        for rater in ["a", "b"]:
            gt_img = sitk.ReadImage(os.path.join(WALLNER_DIR, f"{case_id}_{rater}.nii.gz"))
            gt = sitk.GetArrayFromImage(gt_img).astype(bool)
            spacing = gt_img.GetSpacing()[::-1]

            pred_bool = pred_mask.astype(bool)
            if pred_bool.sum() == 0 or gt.sum() == 0:
                print(f"  SKIP {case_id} rater {rater}: kosong")
                continue

            results.append({
                "seed": seed, "pat_id": pid, "rater": rater,
                "Dice": dc(pred_bool, gt), "IoU": jc(pred_bool, gt),
                "HD95": hd95(pred_bool, gt, voxelspacing=spacing),
                "ASD": assd(pred_bool, gt, voxelspacing=spacing),
            })
            print(f"  {case_id} rater {rater}: Dice={results[-1]['Dice']*100:.2f}%")

    df = pd.DataFrame(results)
    df.to_csv(out_csv, index=False)

    print(f"\n{'='*60}")
    print(f"HASIL MODUL FUSI V2 (seed={seed}, validasi internal proper)")
    print(f"{'='*60}")
    print(f"DSC:  {df['Dice'].mean()*100:.2f} \u00b1 {df['Dice'].std()*100:.2f}%")
    print(f"IoU:  {df['IoU'].mean()*100:.2f} \u00b1 {df['IoU'].std()*100:.2f}%")
    print(f"HD95: {df['HD95'].mean():.2f} \u00b1 {df['HD95'].std():.2f}mm")
    print(f"ASD:  {df['ASD'].mean():.2f} \u00b1 {df['ASD'].std():.2f}mm")
    print(f"\nTersimpan di: {out_csv}")


if __name__ == "__main__":
    main()