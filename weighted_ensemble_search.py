"""
weighted_ensemble_search.py
==============================
Mencari rasio bobot optimal untuk ensemble PDDCA + Domain-Randomized
model, alih-alih rata-rata 50/50 default nnUNetv2_ensemble.

PENTING: script ini hanya OLAH ULANG probabilitas yang sudah tersimpan
(output_prob_pddca_we, output_prob_domainrand_we) -- TIDAK perlu
training atau inference ulang, jadi sangat murah dijalankan berkali-kali
untuk berbagai rasio bobot.

Cara pakai:
    python weighted_ensemble_search.py
"""

import os
import numpy as np
import SimpleITK as sitk
from medpy.metric.binary import dc, jc, hd95, assd
import pandas as pd
import pickle

PROB_DIR_A = "output_prob_pddca_we"          # PDDCA-only
PROB_DIR_B = "output_prob_domainrand_we"      # Combined + Domain Randomization
WALLNER_DIR = "wallner_egger_processed"
PAT_IDS = ["1", "2", "3", "4", "5", "6", "7", "8", "9n", "10n"]

# Rasio bobot untuk A (PDDCA) yang mau dicoba -- bobot B = 1 - w_A
# Diperluas ke rentang 0.75-1.0 dengan langkah lebih halus, karena
# hasil awal (0.5-0.75) menunjukkan tren naik terus mendekati PDDCA
# solo -- perlu dicek apakah ada titik optimum SEBELUM w=1.0 (karena
# DSC bukan fungsi linear terhadap bobot probabilitas, ensemble bisa
# saja sedikit MELAMPAUI kedua model tunggal di titik tertentu).
# w=1.0 disertakan sebagai SANITY CHECK -- harus identik dengan hasil
# PDDCA solo (85.88%); kalau beda, ada bug di skrip ini.
WEIGHTS_TO_TRY = [0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0]

OUT_SUMMARY_CSV = "weighted_ensemble_search_results.csv"


def load_probability(prob_dir, case_id):
    """
    nnU-Net --save_probabilities menyimpan probabilitas sebagai .npz
    (key 'probabilities') + .pkl (properti/metadata untuk restore ke
    grid asli). Fungsi ini load keduanya.
    """
    npz_path = os.path.join(prob_dir, f"{case_id}.npz")
    pkl_path = os.path.join(prob_dir, f"{case_id}.pkl")

    data = np.load(npz_path)
    probs = data["probabilities"]  # shape (num_classes, Z, Y, X), class 1 = foreground

    with open(pkl_path, "rb") as f:
        properties = pickle.load(f)

    return probs, properties


def weighted_binary_mask(probs_a, probs_b, weight_a):
    """Rata-rata tertimbang probabilitas kelas foreground (index 1),
    lalu threshold 0.5 untuk dapat mask biner."""
    fg_a = probs_a[1]
    fg_b = probs_b[1]
    fg_combined = weight_a * fg_a + (1 - weight_a) * fg_b
    return (fg_combined > 0.5).astype(np.uint8)


def evaluate_weight(weight_a):
    results = []
    for pid in PAT_IDS:
        case_id = f"pat{pid}"  # nama file sesuai output nnU-Net: pat1.npz, pat1.pkl (tanpa suffix _0000)

        try:
            probs_a, properties = load_probability(PROB_DIR_A, case_id)
            probs_b, _ = load_probability(PROB_DIR_B, case_id)
        except FileNotFoundError as e:
            print(f"  SKIP {case_id}: {e}")
            continue

        pred_mask = weighted_binary_mask(probs_a, probs_b, weight_a)

        for rater in ["a", "b"]:
            gt_path = os.path.join(WALLNER_DIR, f"pat{pid}_{rater}.nii.gz")
            gt_img = sitk.ReadImage(gt_path)
            gt = sitk.GetArrayFromImage(gt_img).astype(bool)
            spacing = gt_img.GetSpacing()[::-1]

            pred_bool = pred_mask.astype(bool)
            if pred_bool.sum() == 0 or gt.sum() == 0:
                continue

            results.append({
                "pat_id": pid, "rater": rater, "weight_a": weight_a,
                "Dice": dc(pred_bool, gt), "IoU": jc(pred_bool, gt),
                "HD95": hd95(pred_bool, gt, voxelspacing=spacing),
                "ASD": assd(pred_bool, gt, voxelspacing=spacing),
            })

    return pd.DataFrame(results)


def main():
    all_summaries = []

    for w in WEIGHTS_TO_TRY:
        print(f"\nMengevaluasi bobot PDDCA = {w:.2f} (Domain-Rand = {1-w:.2f})...")
        df = evaluate_weight(w)
        if len(df) == 0:
            print("  Tidak ada hasil -- cek path/nama file case.")
            continue

        summary = {
            "weight_pddca": w,
            "weight_domainrand": 1 - w,
            "Dice_mean": df["Dice"].mean(),
            "Dice_std": df["Dice"].std(),
            "HD95_mean": df["HD95"].mean(),
            "HD95_std": df["HD95"].std(),
            "ASD_mean": df["ASD"].mean(),
            "ASD_std": df["ASD"].std(),
        }
        all_summaries.append(summary)
        print(f"  Dice: {summary['Dice_mean']*100:.2f} +/- {summary['Dice_std']*100:.2f}%  "
              f"HD95: {summary['HD95_mean']:.2f} +/- {summary['HD95_std']:.2f}mm")

    summary_df = pd.DataFrame(all_summaries)
    summary_df.to_csv(OUT_SUMMARY_CSV, index=False)
    print(f"\nSELESAI. Ringkasan tersimpan di: {OUT_SUMMARY_CSV}")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()