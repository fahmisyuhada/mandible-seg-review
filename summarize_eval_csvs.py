"""
summarize_eval_csvs.py
======================
Ringkas beberapa CSV evaluasi per kasus (kolom Dice, Precision, Recall, HD95, ASD)
dan, jika diberi --ref, bandingkan tiap CSV dengan CSV acuan secara berpasangan.

Mode kasus (default): satu baris per kasus, id di kolom case_id / pat_id / case.
Mode pasien (--patient_level): baris (pat_id, rater) dirata-rata per pat_id (n = pasien).

Contoh 1 -- tabel koreksi SegRap->PDDCA (n kasus ikut tercetak):
  python summarize_eval_csvs.py \
     --csv none=evaluasi_pddca_by_segrap_model.csv \
           c025=evaluasi_pddca_by_segrap_corrected025.csv \
           c050=evaluasi_pddca_by_segrap_corrected.csv \
           c075=evaluasi_pddca_by_segrap_corrected075.csv \
     --ref none

Contoh 2 -- Wallner-Egger tingkat pasien:
  python summarize_eval_csvs.py --patient_level \
     --csv pddca=eval_wallner_by_pddca.csv <nama>=<csv> ... --ref pddca

Opsi --ids berkas.txt membatasi ke id tertentu (mis. 40 kasus PDDCA studi).
"""

import re
import argparse
import numpy as np
import pandas as pd
from scipy import stats

METRICS = ["Dice", "Precision", "Recall", "HD95", "ASD"]


def norm_id(s):
    s = re.sub(r"\.nii(\.gz)?$", "", str(s).strip())
    return re.sub(r"^(pddca|segrap)_", "", s, flags=re.I)


def load(path, patient_level):
    df = pd.read_csv(path)
    if patient_level:
        if not {"pat_id", "rater"} <= set(df.columns):
            raise SystemExit(f"{path}: mode pasien butuh kolom pat_id dan rater")
        cols = [m for m in METRICS if m in df.columns]
        out = df.groupby("pat_id")[cols].mean().reset_index().rename(columns={"pat_id": "_id"})
        out["_id"] = out["_id"].map(norm_id)
        return out
    idcol = next((c for c in ("case_id", "pat_id", "case") if c in df.columns), None)
    if idcol is None:
        raise SystemExit(f"{path}: tidak ada kolom case_id/pat_id/case")
    df["_id"] = df[idcol].map(norm_id)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", nargs="+", required=True, help="nama=path")
    ap.add_argument("--ref", default=None)
    ap.add_argument("--patient_level", action="store_true")
    ap.add_argument("--ids", default=None)
    args = ap.parse_args()

    pairs = dict(a.split("=", 1) for a in args.csv)
    want = None
    if args.ids:
        want = {norm_id(x) for x in open(args.ids).read().split() if x.strip()}
    data = {}
    for name, path in pairs.items():
        df = load(path, args.patient_level)
        if want is not None:
            df = df[df["_id"].isin(want)]
        data[name] = df.reset_index(drop=True)

    print("\nRINGKASAN (mean ± SD; HD95 juga median dan maks)")
    for name, df in data.items():
        parts = [f"{name:<8s} n={len(df):3d}"]
        for m in METRICS:
            if m not in df.columns:
                continue
            v = df[m].values
            sc = 100 if m in ("Dice", "Precision", "Recall") else 1
            parts.append(f"{m} {v.mean() * sc:.2f}±{v.std(ddof=1) * sc:.2f}")
        if "HD95" in df.columns:
            parts.append(f"[HD95 median {df.HD95.median():.2f}, maks {df.HD95.max():.2f}]")
        print("  " + "  ".join(parts))

    if args.ref:
        ref = data[args.ref]
        print(f"\nPERBANDINGAN BERPASANGAN vs {args.ref} (selisih = model - {args.ref})")
        for name, df in data.items():
            if name == args.ref:
                continue
            mg = ref.merge(df, on="_id", suffixes=("_r", "_m"))
            for m in ("Dice", "HD95", "ASD"):
                if f"{m}_r" not in mg.columns:
                    continue
                x, y = mg[f"{m}_m"].values, mg[f"{m}_r"].values
                d = x - y
                sc = 100 if m == "Dice" else 1
                try:
                    p = stats.wilcoxon(x, y).pvalue
                except ValueError:
                    p = float("nan")
                print(f"  {name:<8s} {m:<5s} n={len(mg):3d}  selisih {d.mean() * sc:+.2f}  "
                      f"lebih besar pada {int((d > 0).sum())}/{len(d)}  Wilcoxon p={p:.4f}")


if __name__ == "__main__":
    main()