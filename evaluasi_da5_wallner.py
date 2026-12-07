"""
evaluasi_da5_wallner.py
==========================
Evaluasi baseline nnUNetTrainerDA5 (augmentasi berat bawaan nnU-Net v2,
dilatih pada Dataset003 Combined) ke Wallner-Egger -- pembanding
langsung untuk klaim domain randomization custom (permintaan review
promotor C.3).

Cara pakai:
    python evaluasi_da5_wallner.py
"""

import os
import numpy as np
import SimpleITK as sitk
from medpy.metric.binary import dc, jc, hd95, assd
import pandas as pd

PRED_DIR = "output_wallner_by_da5"
WALLNER_DIR = "wallner_egger_processed"
PAT_IDS = ["1", "2", "3", "4", "5", "6", "7", "8", "9n", "10n"]


def main():
    results = []

    for pid in PAT_IDS:
        case_id = f"pat{pid}"
        pred_img = sitk.ReadImage(os.path.join(PRED_DIR, f"{case_id}.nii.gz"))
        pred = sitk.GetArrayFromImage(pred_img).astype(bool)

        for rater in ["a", "b"]:
            gt_img = sitk.ReadImage(os.path.join(WALLNER_DIR, f"{case_id}_{rater}.nii.gz"))
            gt = sitk.GetArrayFromImage(gt_img).astype(bool)
            spacing = gt_img.GetSpacing()[::-1]

            if pred.sum() == 0 or gt.sum() == 0:
                print(f"  SKIP {case_id} rater {rater}: kosong")
                continue

            results.append({
                "pat_id": pid, "rater": rater,
                "Dice": dc(pred, gt), "IoU": jc(pred, gt),
                "HD95": hd95(pred, gt, voxelspacing=spacing),
                "ASD": assd(pred, gt, voxelspacing=spacing),
            })
            print(f"  {case_id} rater {rater}: Dice={results[-1]['Dice']*100:.2f}%")

    df = pd.DataFrame(results)
    df.to_csv("eval_wallner_da5.csv", index=False)

    print(f"\n{'='*60}")
    print("BASELINE: nnUNetTrainerDA5 (augmentasi berat bawaan)")
    print(f"{'='*60}")
    print(f"DSC:  {df['Dice'].mean()*100:.2f} \u00b1 {df['Dice'].std()*100:.2f}%")
    print(f"IoU:  {df['IoU'].mean()*100:.2f} \u00b1 {df['IoU'].std()*100:.2f}%")
    print(f"HD95: {df['HD95'].mean():.2f} \u00b1 {df['HD95'].std():.2f}mm")
    print(f"ASD:  {df['ASD'].mean():.2f} \u00b1 {df['ASD'].std():.2f}mm")

    print(f"\n{'='*60}")
    print("PEMBANDING:")
    print(f"  Domain randomization (custom, milik Anda): 84.45 \u00b1 6.30% DSC, HD95 4.85\u00b19.11mm")
    print(f"  Single-source PDDCA: 85.88 \u00b1 4.85% DSC, HD95 2.20\u00b11.09mm")
    print(f"  Learnable Spatial Fusion (utama): 85.56 \u00b1 3.61% DSC, HD95 2.47\u00b10.31mm")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()