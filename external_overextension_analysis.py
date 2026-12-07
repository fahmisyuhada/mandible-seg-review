"""
external_overextension_analysis.py
==================================
Analisis volume prediksi pada set eksternal Wallner-Egger (tingkat pasien):
apakah union memperbesar (oversegmentation) prediksi dibanding komponennya?

Per (pasien, rater, model) dihitung, dalam mL:
  ref_ml    volume referensi
  pred_ml   volume prediksi
  ratio     pred_ml / ref_ml
  fp_ml     volume false positive (prediksi di luar referensi)
  fn_ml     volume false negative (referensi di luar prediksi)
  dsc       Dice
Untuk model 'union' ditambah:
  added_ml           volume yang ditambahkan union di atas model pertama --union_of
  added_correct_pct  persen volume tambahan itu yang berada di dalam referensi

Nilai pasien = rerata dua rater; ringkasan = mean +/- SD antar pasien.
Grup (mis. tiga run fusi) dirata-rata dulu per (pasien, rater).
Juga menulis metadata citra eksternal (ukuran grid, spacing) per pasien.

Membutuhkan surface_analysis.py (read_mask) di folder yang sama.

Contoh:
  python external_overextension_analysis.py \
     --ref_dir wallner_egger_processed \
     --pred "PDDCA-only=output_wallner_by_pddca" \
            "Domain-randomized=output_wallner_by_domain_randomization" \
            "DA5=output_wallner_by_da5" "SegRap-only=output_wallner_by_segrap" \
            "fus0=output_wallner_fusion_V2_seed0" "fus1=output_wallner_fusion_V2_seed1" \
            "fus2=output_wallner_fusion_V2_seed2" \
     --union_of "PDDCA-only" "Domain-randomized" \
     --group "Learned fusion (3-run mean)=fus0,fus1,fus2" \
     --cases_from_csv surface_analysis_out_v2/surface_metrics_per_case.csv \
     --out_prefix overextension
"""

import os
import argparse
import numpy as np
import pandas as pd

from surface_analysis import read_mask

NUM = ["ref_ml", "pred_ml", "ratio", "fp_ml", "fn_ml", "dsc", "added_ml", "added_correct_pct"]


def dsc(a, b):
    s = a.sum() + b.sum()
    return 2.0 * (a & b).sum() / s if s else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref_dir", required=True)
    ap.add_argument("--pred", nargs="+", required=True, help='"Nama=folder"')
    ap.add_argument("--union_of", nargs=2, default=None, help="dua nama model; yang pertama = dasar")
    ap.add_argument("--group", nargs="*", default=[], help='"Label=nama1,nama2,..."')
    ap.add_argument("--cases_from_csv", required=True, help="CSV dengan kolom pat_id")
    ap.add_argument("--raters", nargs="+", default=["a", "b"])
    ap.add_argument("--case_prefix", default="pat")
    ap.add_argument("--ref_pattern", default="{cid}_{rater}.nii.gz")
    ap.add_argument("--pred_pattern", default="{cid}.nii.gz")
    ap.add_argument("--out_prefix", default="overextension")
    args = ap.parse_args()

    cases = [str(x) for x in pd.read_csv(args.cases_from_csv, dtype=str)["pat_id"].unique()]
    pred_dirs = dict(p.split("=", 1) for p in args.pred)
    rows, meta = [], []

    for pid in cases:
        cid = f"{args.case_prefix}{pid}"
        refs, ref_img = {}, None
        for r in args.raters:
            img, m = read_mask(os.path.join(args.ref_dir, args.ref_pattern.format(cid=cid, rater=r)))
            refs[r] = m
            ref_img = ref_img or img
        sp = ref_img.GetSpacing()                      # (x, y, z)
        vox_ml = float(np.prod(sp)) / 1000.0
        meta.append({"pat_id": pid, "size_x": ref_img.GetSize()[0], "size_y": ref_img.GetSize()[1],
                     "size_z": ref_img.GetSize()[2], "sp_x": sp[0], "sp_y": sp[1], "sp_z": sp[2]})
        preds = {}
        for name, d in pred_dirs.items():
            _, preds[name] = read_mask(os.path.join(d, args.pred_pattern.format(cid=cid)), like=ref_img)
        if args.union_of:
            base, other = args.union_of
            preds["union"] = preds[base] | preds[other]
        for name, m in preds.items():
            for r in args.raters:
                ref = refs[r]
                row = {"pat_id": pid, "rater": r, "model": name,
                       "ref_ml": ref.sum() * vox_ml, "pred_ml": m.sum() * vox_ml,
                       "ratio": m.sum() / ref.sum() if ref.sum() else np.nan,
                       "fp_ml": (m & ~ref).sum() * vox_ml, "fn_ml": (ref & ~m).sum() * vox_ml,
                       "dsc": dsc(m, ref), "added_ml": np.nan, "added_correct_pct": np.nan}
                if name == "union" and args.union_of:
                    added = m & ~preds[args.union_of[0]]
                    row["added_ml"] = added.sum() * vox_ml
                    if added.sum():
                        row["added_correct_pct"] = 100.0 * (added & ref).sum() / added.sum()
                rows.append(row)
        print(f"ok {cid}")

    df = pd.DataFrame(rows)
    for item in args.group:
        label, members = item.split("=", 1)
        g = (df[df.model.isin(members.split(","))]
             .groupby(["pat_id", "rater"])[NUM].mean().reset_index())
        g["model"] = label
        df = pd.concat([df, g], ignore_index=True)
    df.to_csv(f"{args.out_prefix}_per_case.csv", index=False)
    pd.DataFrame(meta).to_csv(f"{args.out_prefix}_image_metadata.csv", index=False)

    pat = df.groupby(["model", "pat_id"])[NUM].mean().reset_index()
    pat.to_csv(f"{args.out_prefix}_patient_level.csv", index=False)
    order = list(dict.fromkeys(df.model))
    n_pat = pat.pat_id.nunique()

    print(f"\nRINGKASAN TINGKAT PASIEN (mean ± SD antar pasien; n = {n_pat})")
    print(f"{'model':<34s} ref_mL        pred_mL       ratio        FP_mL        FN_mL        DSC%        ratio>1")
    for name in order:
        s = pat[pat.model == name]
        f = lambda c, k=1: f"{s[c].mean():.{k}f}±{s[c].std(ddof=1):.{k}f}"
        print(f"{name:<34s} {f('ref_ml'):<13s} {f('pred_ml'):<13s} {f('ratio', 3):<12s} "
              f"{f('fp_ml'):<12s} {f('fn_ml'):<12s} "
              f"{s['dsc'].mean() * 100:.2f}±{s['dsc'].std(ddof=1) * 100:.2f}   "
              f"{int((s['ratio'] > 1).sum())}/{len(s)}")

    if args.union_of:
        base = args.union_of[0]
        u = pat[pat.model == "union"].set_index("pat_id")
        b = pat[pat.model == base].set_index("pat_id").reindex(u.index)
        print(f"\nUNION terhadap model dasar '{base}' (selisih per pasien, union - dasar):")
        for c, lab in (("pred_ml", "volume prediksi (mL)"), ("fp_ml", "FP (mL)"), ("fn_ml", "FN (mL)")):
            d = u[c] - b[c]
            print(f"  {lab:<22s} mean {d.mean():+.2f}  rentang [{d.min():+.2f}, {d.max():+.2f}]  "
                  f"> 0 pada {int((d > 0).sum())}/{len(d)} pasien")
        print(f"  volume tambahan union : {u['added_ml'].mean():.2f}±{u['added_ml'].std(ddof=1):.2f} mL")
        print(f"  bagian tambahan yang berada di dalam referensi : "
              f"{u['added_correct_pct'].mean():.1f}±{u['added_correct_pct'].std(ddof=1):.1f} %")

    print("\nDSC PER PASIEN (%, rerata dua rater):")
    tab = pat.pivot(index="pat_id", columns="model", values="dsc")[order] * 100
    print(tab.to_string(float_format=lambda v: f"{v:.1f}"))
    print("\nrentang DSC antar pasien per model (min - maks):")
    for name in order:
        print(f"  {name:<34s} {tab[name].min():.1f} - {tab[name].max():.1f}")

    print(f"\ntersimpan: {args.out_prefix}_per_case.csv, _patient_level.csv, _image_metadata.csv")


if __name__ == "__main__":
    main()