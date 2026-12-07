"""
verifikasi_winloss_percase.py
================================
Verifikasi ulang klaim "menang di X dari 20 pasangan rater-kasus"
dengan data modul fusi BERSIH (bukan data lama yang sudah tidak valid).

Cara pakai:
    python verifikasi_winloss_percase.py
"""

import pandas as pd

df_fusi = pd.read_csv("eval_wallner_fusion_BERSIH.csv")
df_pddca = pd.read_csv("eval_wallner_by_pddca.csv")

merged = df_fusi.merge(df_pddca, on=["pat_id", "rater"], suffixes=("_fusi", "_pddca"))

menang = (merged["Dice_fusi"] > merged["Dice_pddca"]).sum()
kalah = (merged["Dice_fusi"] < merged["Dice_pddca"]).sum()
seri = (merged["Dice_fusi"] == merged["Dice_pddca"]).sum()

print(f"Total pasangan: {len(merged)}")
print(f"Fusi menang (DSC lebih tinggi): {menang}")
print(f"Fusi kalah (DSC lebih rendah): {kalah}")
print(f"Seri: {seri}")
print(f"\nRingkasan untuk teks: 'the fusion module outperforms in {menang} of {len(merged)} "
      f"rater-case pairs and is outperformed in {kalah}'")