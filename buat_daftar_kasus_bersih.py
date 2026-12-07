"""
buat_daftar_kasus_bersih.py
==============================
Membuat daftar 27 kasus (BUKAN 32) yang benar-benar tidak pernah
dilihat oleh KEDUA model dasar (single-source DAN domain-randomized)
selama training masing-masing -- untuk retrain modul fusi tanpa
leakage, sesuai temuan B.2 review promotor.

Kriteria "bersih":
  - Kasus SegRap: otomatis bersih untuk domain-randomized model
    (karena berasal dari validation-fold Dataset003 sendiri) DAN
    tidak relevan untuk single-source model (yang hanya dilatih PDDCA,
    tidak pernah menyentuh SegRap sama sekali).
  - Kasus PDDCA: HARUS di validation-fold Dataset003 (bersih untuk
    domain-randomized model) DAN TIDAK di training-fold Dataset001
    (bersih untuk single-source model) -- irisan kedua syarat ini
    cuma menyisakan 3 dari 8 kasus PDDCA semula.

Cara pakai:
    python buat_daftar_kasus_bersih.py
"""

import json

with open("nnUNet_preprocessed/Dataset003_MandibleCombined/splits_final.json") as f:
    splits003 = json.load(f)
val_003 = set(splits003[0]["val"])

with open("nnUNet_preprocessed/Dataset001_MandibleHealthy/splits_final.json") as f:
    splits001 = json.load(f)
train_001_fold0 = set(splits001[0]["train"])

pddca_val_003 = [c for c in val_003 if c.startswith("pddca")]
segrap_val_003 = [c for c in val_003 if c.startswith("segrap")]

pddca_bersih = []
pddca_bocor = []
for c in pddca_val_003:
    case_id_001 = c.replace("pddca_", "")
    if case_id_001 in train_001_fold0:
        pddca_bocor.append(c)
    else:
        pddca_bersih.append(c)

print(f"Kasus PDDCA BOCOR (dibuang, {len(pddca_bocor)}): {pddca_bocor}")
print(f"Kasus PDDCA BERSIH (dipakai, {len(pddca_bersih)}): {pddca_bersih}")
print(f"Kasus SegRap (semua dipakai, {len(segrap_val_003)}): {len(segrap_val_003)} kasus")

daftar_bersih = sorted(pddca_bersih) + sorted(segrap_val_003)
print(f"\nTOTAL kasus bersih untuk retrain modul fusi: {len(daftar_bersih)}")
print(f"(sebelumnya 32 kasus, {len(pddca_bocor)} dibuang karena leakage)")

with open("val_fold0_cases_BERSIH.txt", "w") as f:
    f.write("\n".join(daftar_bersih))
    f.write("\n")  # WAJIB ada newline akhir -- pernah jadi masalah sebelumnya

print("\nDaftar tersimpan di: val_fold0_cases_BERSIH.txt")
print("Probabilitas untuk 27 kasus ini SUDAH ADA (subset dari 32 kasus")
print("yang sudah pernah diprediksi sebelumnya di output_prob_pddca_valfold0/")
print("dan output_prob_domainrand_valfold0/) -- TIDAK PERLU inference ulang,")
print("cukup retrain modul fusi dengan daftar kasus yang sudah difilter ini.")