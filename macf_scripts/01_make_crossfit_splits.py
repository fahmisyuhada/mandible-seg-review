"""
01_make_crossfit_splits.py - fold 5-way yang IDENTIK untuk Dataset001/002/003 (anti-kebocoran stacking).

Masalah lama: splits_final.json Dataset001 dan Dataset003 berbeda (irisan val fold-0 hanya 3 dari 8 kasus),
sehingga prediksi 'OOF' satu anggota bisa berasal dari model yang pernah melihat kasus itu.
Di sini: satu penetapan fold global per kasus (stratifikasi PDDCA / SegRap), ditulis ke
    <WORK>/splits/<NamaDataset>.json   (BUKAN menimpa splits_final.json Anda)
dan dibaca oleh trainer MACF (lihat 02_install_trainers.py).

    python 01_make_crossfit_splits.py            # buat
    python 01_make_crossfit_splits.py --force    # buat ulang (hapus hasil latih lama dulu!)
"""
import argparse
import csv
import json
from collections import Counter

import macf_config as C
import macf_lib as L

ap = argparse.ArgumentParser()
ap.add_argument("--force", action="store_true")
args = ap.parse_args()

sd = L.splits_dir()
sd.mkdir(parents=True, exist_ok=True)
af = sd / "assignment.json"
if af.exists() and not args.force:
    old = json.loads(af.read_text())
    print(f"assignment.json sudah ada ({len(old)} kasus) - dipakai ulang. Pakai --force untuk membuat ulang.")
    assign = old
else:
    pddca = [L.canon_from_ds("001", k) for k in L.list_cases("001")]
    segrap = L.list_cases("002")
    assign = L.make_assignment(pddca, segrap)
    af.write_text(json.dumps(assign, indent=1, sort_keys=True))

uni = L.universe_cases()
missing = [c for c in uni if c not in assign]
assert not missing, f"kasus semesta tanpa fold: {missing[:5]}"

for m in C.MEMBERS:
    ds = C.MEMBER_DEFS[m]["dataset_id"]
    name = L.dataset_dir(C.RAW, ds).name
    keys = L.list_cases(ds)
    folds = []
    for f in range(C.N_FOLDS):
        va = [k for k in keys if assign[L.canon_from_ds(ds, k)] == f]
        tr = [k for k in keys if assign[L.canon_from_ds(ds, k)] != f]
        folds.append({"train": sorted(tr), "val": sorted(va)})
    (sd / f"{name}.json").write_text(json.dumps(folds, indent=1))
    print(f"{name}: " + " | ".join(f"f{i}: tr={len(s['train'])} va={len(s['val'])}" for i, s in enumerate(folds)))

# verifikasi: keanggotaan fold identik di semua dataset
bad = 0
for m in C.MEMBERS:
    ds = C.MEMBER_DEFS[m]["dataset_id"]
    name = L.dataset_dir(C.RAW, ds).name
    S = json.loads((sd / f"{name}.json").read_text())
    for f, s in enumerate(S):
        for k in s["val"]:
            bad += assign[L.canon_from_ds(ds, k)] != f
print("verifikasi identitas fold lintas dataset: pelanggaran =", bad)
assert bad == 0

with open(sd / "fold_table.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["case", "domain", "fold", "in_universe"])
    for c, f in sorted(assign.items()):
        w.writerow([c, L.domain_of(c), f, c in set(uni)])
cnt = Counter((L.domain_of(c), assign[c]) for c in uni)
print("semesta per (domain, fold):", dict(sorted(cnt.items())))
print(f"\nTulis -> {sd}")
