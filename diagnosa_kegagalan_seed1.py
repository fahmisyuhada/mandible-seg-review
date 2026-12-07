"""
diagnosa_kegagalan_seed1.py
==============================
Menyelidiki apakah seed=1 gagal total di SEMUA kasus (model collapse
menyeluruh) atau cuma sebagian, dan mengecek apakah prediksi model
seed=1 memang mendekati kosong (indikasi collapse).

Cara pakai:
    python diagnosa_kegagalan_seed1.py
"""

import pandas as pd

df1 = pd.read_csv("eval_wallner_fusion_BERSIH_seed1.csv")

print("Breakdown per-kasus, seed=1 (diurutkan dari DSC terendah):")
print(df1.sort_values("Dice")[["pat_id", "rater", "Dice", "HD95", "ASD"]].to_string(index=False))

print(f"\nDSC minimum: {df1['Dice'].min()*100:.2f}%")
print(f"DSC maksimum: {df1['Dice'].max()*100:.2f}%")
print(f"Berapa kasus dengan DSC < 30%: {(df1['Dice'] < 0.3).sum()} dari {len(df1)}")
print(f"Berapa kasus dengan DSC < 5% (collapse total): {(df1['Dice'] < 0.05).sum()} dari {len(df1)}")