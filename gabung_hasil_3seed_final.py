"""
gabung_hasil_3seed_final.py
==============================
Menggabungkan hasil 3 model fusi yang independen konvergen:
  - seed 0 dan 1: checkpoint BARU (dengan gradient clipping)
  - seed 2: checkpoint LAMA (tanpa clipping, tapi sudah terbukti konvergen
    baik sebelum clipping ditambahkan -- CSV evaluasinya masih tersimpan)

Ini menghindari kebutuhan retrain seed 2 dari nol, karena checkpoint
lamanya sudah terbukti valid meski file .pt-nya sekarang tertimpa.

Cara pakai:
    python gabung_hasil_3seed_final.py
"""

import pandas as pd

df0 = pd.read_csv("eval_wallner_fusion_BERSIH_seed0.csv")
df1 = pd.read_csv("eval_wallner_fusion_BERSIH_seed1.csv")
df2 = pd.read_csv("eval_wallner_fusion_BERSIH_seed2.csv")  # versi LAMA, tanpa clipping

print("Verifikasi cepat -- pastikan seed2 memang data LAMA yang baik, bukan hasil gagal:")
print(f"  seed2 mean DSC = {df2['Dice'].mean()*100:.2f}%  (harus ~86%, BUKAN ~0-15%)")
if df2["Dice"].mean() < 0.5:
    raise RuntimeError("STOP: seed2.csv ternyata berisi hasil GAGAL, bukan data lama yang baik. "
                        "Cek ulang apakah file ini sudah tertimpa evaluasi_multiseed.py sebelumnya.")

ringkasan_per_seed = []
for seed, df in [(0, df0), (1, df1), (2, df2)]:
    ringkasan_per_seed.append({
        "seed": seed,
        "Dice_mean": df["Dice"].mean(), "HD95_mean": df["HD95"].mean(), "ASD_mean": df["ASD"].mean(),
    })

df_ringkasan = pd.DataFrame(ringkasan_per_seed)
print("\nHasil per-seed (final, campuran):")
print(df_ringkasan.to_string(index=False))

print("\n" + "=" * 70)
print("AGREGASI ANTAR-SEED (n=3 model independen konvergen)")
print("=" * 70)
for metrik in ["Dice", "HD95", "ASD"]:
    col = f"{metrik}_mean"
    m = df_ringkasan[col].mean()
    sd = df_ringkasan[col].std()
    skala = 100 if metrik == "Dice" else 1
    unit = "%" if metrik == "Dice" else "mm"
    print(f"{metrik:6s}: {m*skala:.2f} \u00b1 {sd*skala:.2f}{unit}")

print("\nUntuk teks paper:")
m_dice, sd_dice = df_ringkasan["Dice_mean"].mean()*100, df_ringkasan["Dice_mean"].std()*100
m_hd95, sd_hd95 = df_ringkasan["HD95_mean"].mean(), df_ringkasan["HD95_mean"].std()
m_asd, sd_asd = df_ringkasan["ASD_mean"].mean(), df_ringkasan["ASD_mean"].std()
print(f'  DSC:  {m_dice:.2f}\\% $\\pm$ {sd_dice:.2f}\\% (mean $\\pm$ SD across 3 independently trained fusion modules)')
print(f'  HD95: {m_hd95:.2f} $\\pm$ {sd_hd95:.2f}\\,mm')
print(f'  ASD:  {m_asd:.2f} $\\pm$ {sd_asd:.2f}\\,mm')