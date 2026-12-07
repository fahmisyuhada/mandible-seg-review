"""
diagnosa_outlier_fusi_bersih.py
==================================
Menelusuri kasus per-kasus pada hasil modul fusi BERSIH untuk
menemukan kasus mana yang menyebabkan lonjakan variansi HD95/ASD
dibandingkan hasil modul fusi LAMA (dengan leakage).

Cara pakai:
    python diagnosa_outlier_fusi_bersih.py
"""

import pandas as pd

df_baru = pd.read_csv("eval_wallner_fusion_BERSIH.csv")

print("=" * 80)
print("BREAKDOWN PER-KASUS -- MODUL FUSI BERSIH")
print("=" * 80)
df_sorted = df_baru.sort_values("HD95", ascending=False)
print(df_sorted[["pat_id", "rater", "Dice", "HD95", "ASD"]].to_string(index=False))

print("\n" + "=" * 80)
print("5 KASUS DENGAN HD95 TERBURUK (kandidat outlier)")
print("=" * 80)
print(df_sorted.head(5)[["pat_id", "rater", "Dice", "HD95", "ASD"]].to_string(index=False))

# Coba baca hasil LAMA untuk perbandingan langsung per-kasus, kalau filenya ada
try:
    df_lama = pd.read_csv("eval_wallner_fusion_stage1.csv")
    print("\n" + "=" * 80)
    print("PERBANDINGAN PER-KASUS: LAMA (bocor) vs BARU (bersih)")
    print("=" * 80)
    merged = df_lama.merge(df_baru, on=["pat_id", "rater"], suffixes=("_lama", "_baru"))
    merged["selisih_HD95"] = merged["HD95_baru"] - merged["HD95_lama"]
    merged_sorted = merged.sort_values("selisih_HD95", ascending=False)
    print(merged_sorted[["pat_id", "rater", "HD95_lama", "HD95_baru", "selisih_HD95",
                          "Dice_lama", "Dice_baru"]].to_string(index=False))
except FileNotFoundError:
    print("\n(File eval_wallner_fusion_stage1.csv tidak ditemukan -- lewati perbandingan langsung)")

print("\n" + "=" * 80)
print("STATISTIK HD95 TANPA outlier tertinggi (uji sensitivitas)")
print("=" * 80)
for n_buang in [1, 2, 3]:
    df_tanpa_outlier = df_sorted.iloc[n_buang:]
    print(f"Buang {n_buang} outlier tertinggi -> "
          f"HD95: {df_tanpa_outlier['HD95'].mean():.2f} \u00b1 {df_tanpa_outlier['HD95'].std():.2f} mm  "
          f"(n={len(df_tanpa_outlier)})")