"""
fix_combined_table_leakage.py
================================
Memperbaiki baris "Combined -> PDDCA" dan "Combined -> SegRap" di Tabel 1
(domain gap matrix) yang sebelumnya BOCOR -- dievaluasi pada SEMUA kasus
(n=40 PDDCA, n=120 SegRap) padahal mayoritas kasus itu ada di training
set model Combined (Dataset003 fold-0).

Perbaikan: filter ulang CSV yang SUDAH ADA, ambil HANYA kasus yang
benar-benar berada di validation-fold Dataset003 fold-0 (8 kasus PDDCA,
24 kasus SegRap) -- TIDAK PERLU inference/training ulang, cuma
menghitung ulang mean/std dari subset yang benar.

Cara pakai:
    python fix_combined_table_leakage.py
"""

import json
import pandas as pd

with open("nnUNet_preprocessed/Dataset003_MandibleCombined/splits_final.json") as f:
    splits003 = json.load(f)
val_003 = set(splits003[0]["val"])

pddca_val_ids = sorted([c.replace("pddca_", "") for c in val_003 if c.startswith("pddca")])
# PENTING: berbeda dari file evaluasi PDDCA (case_id TANPA prefix, mis. "0522c0003"),
# file evaluasi SegRap TERNYATA menyimpan case_id DENGAN prefix penuh (mis. "segrap_0000") --
# jadi untuk SegRap, JANGAN buang prefix-nya, biarkan tetap seperti aslinya di splits_final.json.
segrap_val_ids = sorted([c for c in val_003 if c.startswith("segrap")])

print(f"Kasus PDDCA yang BENAR-BENAR held-out (n={len(pddca_val_ids)}): {pddca_val_ids}")
print(f"Kasus SegRap yang BENAR-BENAR held-out (n={len(segrap_val_ids)}): {segrap_val_ids}")


def hitung_ulang(csv_path, valid_ids, nama_kolom_id="case_id"):
    df = pd.read_csv(csv_path)
    df_bersih = df[df[nama_kolom_id].isin(valid_ids)]

    print(f"\n{csv_path}")
    print(f"  n asli (BOCOR)   : {len(df)}")
    print(f"  n setelah filter (BERSIH) : {len(df_bersih)}")

    if len(df_bersih) != len(valid_ids):
        hilang = set(valid_ids) - set(df_bersih[nama_kolom_id])
        print(f"  PERINGATAN: {len(hilang)} case_id tidak ditemukan di CSV -- cek format nama: {hilang}")

    for metrik in ["Dice", "IoU", "HD95", "ASD", "Precision", "Recall"]:
        if metrik in df_bersih.columns:
            m_lama = df[metrik].mean()
            sd_lama = df[metrik].std()
            m_baru = df_bersih[metrik].mean()
            sd_baru = df_bersih[metrik].std()
            unit = "%" if metrik in ("Dice", "IoU", "Precision", "Recall") else ""
            skala = 100 if metrik in ("Dice", "IoU", "Precision", "Recall") else 1
            print(f"  {metrik:10s}: BOCOR = {m_lama*skala:.2f}\u00b1{sd_lama*skala:.2f}{unit}   "
                  f"BERSIH = {m_baru*skala:.2f}\u00b1{sd_baru*skala:.2f}{unit}")

    return df_bersih


print("\n" + "=" * 70)
print("COMBINED -> SEGRAP  (bagian PDDCA sudah selesai sebelumnya, tidak diulang)")
print("=" * 70)
df_segrap_bersih = hitung_ulang("evaluasi_segrap_by_combined_model.csv", segrap_val_ids)

df_segrap_bersih.to_csv("evaluasi_segrap_by_combined_model_BERSIH.csv", index=False)
print("\nSELESAI. Hasil tersimpan di evaluasi_segrap_by_combined_model_BERSIH.csv")