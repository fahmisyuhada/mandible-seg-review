"""
baseline_staple_majorityvote.py
====================================
Baseline non-parametrik untuk fusi: STAPLE dan majority-vote (union/
intersection) atas prediksi binary KEDUA model dasar (single-source
PDDCA dan domain-randomized), dievaluasi ke Wallner-Egger.

Ini pembanding yang diminta review promotor (C.3): "Anda perlu
menunjukkan modul fusi yang dipelajari benar-benar lebih baik dari
kombinasi non-parametrik standar seperti STAPLE."

Membutuhkan prediksi binary yang SUDAH ADA:
  - output_wallner_by_pddca/pat{id}.nii.gz
  - output_wallner_by_domain_randomization/pat{id}.nii.gz

Cara pakai:
    pip install SimpleITK --break-system-packages  # kalau belum ada
    python baseline_staple_majorityvote.py
"""

import os
import numpy as np
import SimpleITK as sitk
from medpy.metric.binary import dc, jc, hd95, assd
import pandas as pd

PRED_DIR_A = "output_wallner_by_pddca"
PRED_DIR_B = "output_wallner_by_domain_randomization"
WALLNER_DIR = "wallner_egger_processed"
OUT_DIR_STAPLE = "output_wallner_staple"
OUT_DIR_MAJORITY = "output_wallner_majorityvote"

PAT_IDS = ["1", "2", "3", "4", "5", "6", "7", "8", "9n", "10n"]


def main():
    os.makedirs(OUT_DIR_STAPLE, exist_ok=True)
    os.makedirs(OUT_DIR_MAJORITY, exist_ok=True)

    results_staple = []
    results_majority_union = []
    results_majority_intersect = []

    for pid in PAT_IDS:
        case_id = f"pat{pid}"

        img_a = sitk.ReadImage(os.path.join(PRED_DIR_A, f"{case_id}.nii.gz"))
        img_b = sitk.ReadImage(os.path.join(PRED_DIR_B, f"{case_id}.nii.gz"))

        img_a_uint8 = sitk.Cast(img_a, sitk.sitkUInt8)
        img_b_uint8 = sitk.Cast(img_b, sitk.sitkUInt8)

        staple_filter = sitk.STAPLEImageFilter()
        staple_result = staple_filter.Execute([img_a_uint8, img_b_uint8])
        staple_mask = sitk.GetArrayFromImage(staple_result) > 0.5

        staple_img = sitk.GetImageFromArray(staple_mask.astype(np.uint8))
        staple_img.CopyInformation(img_a)
        sitk.WriteImage(staple_img, os.path.join(OUT_DIR_STAPLE, f"{case_id}.nii.gz"))

        arr_a = sitk.GetArrayFromImage(img_a).astype(bool)
        arr_b = sitk.GetArrayFromImage(img_b).astype(bool)
        union_mask = arr_a | arr_b
        intersect_mask = arr_a & arr_b

        union_img = sitk.GetImageFromArray(union_mask.astype(np.uint8))
        union_img.CopyInformation(img_a)
        sitk.WriteImage(union_img, os.path.join(OUT_DIR_MAJORITY, f"{case_id}_union.nii.gz"))

        for rater in ["a", "b"]:
            gt_img = sitk.ReadImage(os.path.join(WALLNER_DIR, f"{case_id}_{rater}.nii.gz"))
            gt = sitk.GetArrayFromImage(gt_img).astype(bool)
            spacing = gt_img.GetSpacing()[::-1]

            for nama, mask, results_list in [
                ("STAPLE", staple_mask, results_staple),
                ("Union", union_mask, results_majority_union),
                ("Intersection", intersect_mask, results_majority_intersect),
            ]:
                if mask.sum() == 0 or gt.sum() == 0:
                    print(f"  SKIP {case_id} rater {rater} ({nama}): mask/GT kosong")
                    continue
                results_list.append({
                    "pat_id": pid, "rater": rater,
                    "Dice": dc(mask, gt), "IoU": jc(mask, gt),
                    "HD95": hd95(mask, gt, voxelspacing=spacing),
                    "ASD": assd(mask, gt, voxelspacing=spacing),
                })

    for nama, results_list, fname in [
        ("STAPLE", results_staple, "eval_wallner_staple.csv"),
        ("Union (OR)", results_majority_union, "eval_wallner_union.csv"),
        ("Intersection (AND)", results_majority_intersect, "eval_wallner_intersection.csv"),
    ]:
        df = pd.DataFrame(results_list)
        df.to_csv(fname, index=False)
        print(f"\n{'='*60}")
        print(f"BASELINE: {nama}")
        print(f"{'='*60}")
        print(f"DSC:  {df['Dice'].mean()*100:.2f} \u00b1 {df['Dice'].std()*100:.2f}%")
        print(f"IoU:  {df['IoU'].mean()*100:.2f} \u00b1 {df['IoU'].std()*100:.2f}%")
        print(f"HD95: {df['HD95'].mean():.2f} \u00b1 {df['HD95'].std():.2f}mm")
        print(f"ASD:  {df['ASD'].mean():.2f} \u00b1 {df['ASD'].std():.2f}mm")
        print(f"Tersimpan di: {fname}")

    print(f"\n{'='*60}")
    print("PEMBANDING -- Learnable Spatial Fusion (hasil utama, referensi):")
    print(f"  DSC ~86.5%, HD95 ~2.5-3.2mm, ASD ~0.68-0.81mm (tergantung agregasi final)")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()