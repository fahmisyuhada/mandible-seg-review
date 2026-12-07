"""
statistical_test_lsf_vs_pddca.py
====================================
Uji signifikansi statistik (Mann-Whitney U -- konsisten dengan metode
statistik yang sudah dipakai di seluruh riset ini, mis. analisis erosi
fisik) antara performa Learnable Spatial Fusion (LSF, Tahap 1
black-box) vs PDDCA-only, dievaluasi di Wallner-Egger (n=20, gabungan
2 rater x 10 pasien).

Memanfaatkan file yang SUDAH ADA (tidak ada inference ulang):
    - output_prob_pddca_we/     -> probabilitas PDDCA-only tersimpan
    - output_wallner_fusion_stage1/  -> prediksi LSF (mask biner) tersimpan

Cara pakai:
    python statistical_test_lsf_vs_pddca.py
"""

import os
import numpy as np
import SimpleITK as sitk
from medpy.metric.binary import dc
from scipy import stats
import pandas as pd

PROB_DIR_PDDCA = "output_prob_pddca_we"
PRED_DIR_LSF = "output_wallner_fusion_stage1"
WALLNER_DIR = "wallner_egger_processed"
PAT_IDS = ["1", "2", "3", "4", "5", "6", "7", "8", "9n", "10n"]

OUT_CSV = "statistical_test_lsf_vs_pddca.csv"


def load_pddca_mask(case_id):
    """PDDCA-only: threshold probabilitas tersimpan di 0.5 (belum ada
    mask biner tersimpan eksplisit dari eksperimen awal, jadi diturunkan
    dari probabilitas -- ini SAMA PERSIS dengan cara nnU-Net sendiri
    menentukan mask biner dari output softmax/sigmoid)."""
    probs = np.load(os.path.join(PROB_DIR_PDDCA, f"{case_id}.npz"))["probabilities"]
    fg_prob = probs[1]
    return (fg_prob > 0.5).astype(bool)


def load_lsf_mask(case_id):
    img = sitk.ReadImage(os.path.join(PRED_DIR_LSF, f"{case_id}.nii.gz"))
    return sitk.GetArrayFromImage(img).astype(bool)


def main():
    rows = []

    for pid in PAT_IDS:
        case_id = f"pat{pid}"

        pddca_mask = load_pddca_mask(case_id)
        lsf_mask = load_lsf_mask(case_id)

        if pddca_mask.shape != lsf_mask.shape:
            raise ValueError(
                f"MISMATCH SHAPE untuk {case_id}: PDDCA={pddca_mask.shape}, "
                f"LSF={lsf_mask.shape} -- cek apakah keduanya di grid yang sama."
            )

        for rater in ["a", "b"]:
            gt_path = os.path.join(WALLNER_DIR, f"{case_id}_{rater}.nii.gz")
            gt = sitk.GetArrayFromImage(sitk.ReadImage(gt_path)).astype(bool)

            if pddca_mask.sum() == 0 or gt.sum() == 0 or lsf_mask.sum() == 0:
                print(f"  SKIP {case_id} rater {rater}: mask kosong")
                continue

            dice_pddca = dc(pddca_mask, gt)
            dice_lsf = dc(lsf_mask, gt)

            rows.append({
                "pat_id": pid, "rater": rater,
                "Dice_PDDCA": dice_pddca, "Dice_LSF": dice_lsf,
                "Diff_LSF_minus_PDDCA": dice_lsf - dice_pddca,
            })

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)

    print("Per-kasus (n=20, gabungan 2 rater x 10 pasien):")
    print(df.to_string(index=False))

    print(f"\nRata-rata Dice PDDCA-only : {df['Dice_PDDCA'].mean()*100:.2f} +/- {df['Dice_PDDCA'].std()*100:.2f}%")
    print(f"Rata-rata Dice LSF        : {df['Dice_LSF'].mean()*100:.2f} +/- {df['Dice_LSF'].std()*100:.2f}%")
    print(f"Rata-rata selisih (LSF - PDDCA): {df['Diff_LSF_minus_PDDCA'].mean()*100:+.2f} poin")

    n_lsf_better = (df["Diff_LSF_minus_PDDCA"] > 0).sum()
    n_pddca_better = (df["Diff_LSF_minus_PDDCA"] < 0).sum()
    n_tie = (df["Diff_LSF_minus_PDDCA"] == 0).sum()
    print(f"\nLSF lebih baik di {n_lsf_better}/20 kasus, PDDCA lebih baik di {n_pddca_better}/20 kasus, seri di {n_tie}/20 kasus")

    # --- Mann-Whitney U (unpaired, konsisten dengan metode statistik yang
    #     sudah dipakai di seluruh paper Anda) ---
    stat_mwu, p_mwu = stats.mannwhitneyu(
        df["Dice_LSF"], df["Dice_PDDCA"], alternative="two-sided"
    )
    print(f"\nMann-Whitney U test (unpaired, two-sided):")
    print(f"  U = {stat_mwu:.2f}, p = {p_mwu:.4f}")

    # --- Wilcoxon signed-rank (paired -- lebih tepat secara statistik
    #     karena kedua model dievaluasi pada KASUS YANG SAMA PERSIS,
    #     disertakan sebagai pelengkap/sensitivity check) ---
    stat_wsr, p_wsr = stats.wilcoxon(df["Dice_LSF"], df["Dice_PDDCA"])
    print(f"\nWilcoxon signed-rank test (paired, pelengkap):")
    print(f"  W = {stat_wsr:.2f}, p = {p_wsr:.4f}")

    print(f"\n{'='*60}")
    if p_mwu < 0.05:
        print(f"KESIMPULAN: Perbedaan SIGNIFIKAN secara statistik (p={p_mwu:.4f} < 0.05).")
        print("-> Aman menulis 'LSF significantly outperforms PDDCA-only' di paper.")
    else:
        print(f"KESIMPULAN: Perbedaan TIDAK signifikan secara statistik (p={p_mwu:.4f} >= 0.05).")
        print("-> JANGAN menulis 'outperforms' -- gunakan framing seperti:")
        print("   'achieves comparable DSC to the best single-source model")
        print("    while substantially improving robustness (lower HD95/ASD")
        print("    variance)' -- klaim keunggulan fokus ke STABILITAS, bukan DSC rata-rata.")
    print(f"{'='*60}")

    print(f"\nHasil lengkap tersimpan di: {OUT_CSV}")


if __name__ == "__main__":
    main()