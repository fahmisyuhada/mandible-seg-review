"""
asd_definition_check.py
=======================
Mencari definisi ASD yang menghasilkan nilai Tabel 5.

Latar belakang: pada set eksternal, HD95 dari surface_analysis.py sama dengan
Tabel 5 sampai dua desimal, tetapi ASD berbeda 0.01-0.07 mm. Karena permukaan
yang diekstrak identik (HD95 sama), selisihnya hampir pasti ada pada cara
mengagregasi jarak. Skrip ini menghitung empat kandidat dari mask yang sama:

  mean_of_means : 0.5 * (rerata jarak prediksi->referensi + rerata referensi->prediksi)
                  (definisi pada Methods dan pada surface_analysis.py)
  pooled        : rerata semua jarak dari kedua arah digabung
  pred_to_ref   : rerata jarak prediksi->referensi saja
  ref_to_pred   : rerata jarak referensi->prediksi saja

Nilai pasien = rerata dua rater; ringkasan = mean antar pasien (n = jumlah pasien).
Nilai Tabel 5 diberikan lewat --table5 sebagai pembanding; skrip menunjukkan
kandidat mana yang paling dekat.

Membutuhkan surface_analysis.py di folder yang sama.

Contoh:
  python asd_definition_check.py \
     --ref_dir wallner_egger_processed \
     --pred "PDDCA-only=output_wallner_by_pddca" "SegRap-only=output_wallner_by_segrap" \
            "DA5=output_wallner_by_da5" \
            "Domain-randomized=output_wallner_by_domain_randomization" \
     --union_of "PDDCA-only" "Domain-randomized" \
     --cases_from_csv surface_analysis_out_v2/surface_metrics_per_case.csv \
     --table5 "PDDCA-only=0.67" "SegRap-only=1.86" "DA5=0.82" \
              "Domain-randomized=1.02" "Binary union=0.56"
"""

import os
import argparse
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from surface_analysis import read_mask, surface, crop_slices

CAND = ["mean_of_means", "pooled", "pred_to_ref", "ref_to_pred"]


def directed(pred, ref, spacing):
    sl = crop_slices(pred, ref)
    ps, rs = surface(pred[sl]), surface(ref[sl])
    d_pr = ndi.distance_transform_edt(~rs, sampling=spacing)[ps]
    d_rp = ndi.distance_transform_edt(~ps, sampling=spacing)[rs]
    return d_pr, d_rp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref_dir", required=True)
    ap.add_argument("--pred", nargs="+", required=True, help='"Nama=folder"')
    ap.add_argument("--union_of", nargs=2, default=None,
                    help="dua nama model; ditambahkan sebagai 'Binary union'")
    ap.add_argument("--cases_from_csv", required=True, help="CSV dengan kolom pat_id")
    ap.add_argument("--table5", nargs="*", default=[], help='"Nama=nilai ASD pada Tabel 5"')
    ap.add_argument("--raters", nargs="+", default=["a", "b"])
    ap.add_argument("--case_prefix", default="pat")
    ap.add_argument("--ref_pattern", default="{cid}_{rater}.nii.gz")
    ap.add_argument("--pred_pattern", default="{cid}.nii.gz")
    ap.add_argument("--out_csv", default="asd_definition_check.csv")
    args = ap.parse_args()

    cases = [str(x) for x in pd.read_csv(args.cases_from_csv, dtype=str)["pat_id"].unique()]
    pred_dirs = dict(p.split("=", 1) for p in args.pred)
    ref5 = dict((k, float(v)) for k, v in (t.split("=", 1) for t in args.table5))
    rows = []

    for pid in cases:
        cid = f"{args.case_prefix}{pid}"
        refs, ref_img = {}, None
        for r in args.raters:
            img, m = read_mask(os.path.join(args.ref_dir, args.ref_pattern.format(cid=cid, rater=r)))
            refs[r] = m
            ref_img = ref_img or img
        spacing = ref_img.GetSpacing()[::-1]
        preds = {}
        for name, d in pred_dirs.items():
            _, preds[name] = read_mask(os.path.join(d, args.pred_pattern.format(cid=cid)), like=ref_img)
        if args.union_of:
            preds["Binary union"] = preds[args.union_of[0]] | preds[args.union_of[1]]
        for name, m in preds.items():
            for r in args.raters:
                d_pr, d_rp = directed(m, refs[r], spacing)
                rows.append({"pat_id": pid, "rater": r, "model": name,
                             "mean_of_means": 0.5 * (d_pr.mean() + d_rp.mean()),
                             "pooled": np.concatenate([d_pr, d_rp]).mean(),
                             "pred_to_ref": d_pr.mean(), "ref_to_pred": d_rp.mean(),
                             "n_pred_surf": len(d_pr), "n_ref_surf": len(d_rp)})
        print(f"ok {cid}")

    df = pd.DataFrame(rows)
    df.to_csv(args.out_csv, index=False)
    pat = df.groupby(["model", "pat_id"])[CAND + ["n_pred_surf", "n_ref_surf"]].mean().reset_index()
    order = list(dict.fromkeys(df.model))

    print(f"\nASD tingkat pasien (mean antar {pat.pat_id.nunique()} pasien), mm")
    print(f"{'model':<24s}" + "".join(f"{c:>15s}" for c in CAND) + f"{'Tabel 5':>10s}")
    gaps = {c: [] for c in CAND}
    for name in order:
        s = pat[pat.model == name]
        vals = {c: s[c].mean() for c in CAND}
        t5 = ref5.get(name)
        print(f"{name:<24s}" + "".join(f"{vals[c]:>15.3f}" for c in CAND)
              + (f"{t5:>10.2f}" if t5 is not None else f"{'-':>10s}"))
        if t5 is not None:
            for c in CAND:
                gaps[c].append(abs(round(vals[c], 2) - t5))

    if ref5:
        print("\nSelisih mutlak maksimum terhadap Tabel 5 (dibulatkan 2 desimal):")
        for c in CAND:
            print(f"  {c:<15s} {max(gaps[c]):.3f}")
        best = min(CAND, key=lambda c: max(gaps[c]))
        print(f"\nKandidat paling dekat dengan Tabel 5: {best}")
        if max(gaps[best]) > 0.011:
            print("PERINGATAN: tidak ada kandidat yang cocok sampai 0.01 mm; "
                  "definisi pada skrip evaluasi perlu dibaca langsung.")
    print(f"\ntersimpan: {args.out_csv}")


if __name__ == "__main__":
    main()