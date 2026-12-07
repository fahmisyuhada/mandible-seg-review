"""
boundary_offset_analysis.py
===========================
Analisis offset batas seragam (post hoc, deskriptif): prediksi didilatasi (+) atau
dierosi (-) sejauh d mm (jarak Euclidean fisik dari spacing voxel), lalu DSC
terhadap referensi dihitung ulang.

  d > 0 : mask | (jarak ke foreground <= d)
  d < 0 : mask & (jarak ke latar > |d|)
  d = 0 : prediksi asli

DSC dihitung per pasangan (pasien, rater), lalu dirata-rata dua rater per pasien;
ringkasan = mean +/- SD antar pasien (n = jumlah pasien).
Catatan: pada grid anisotropik (z 1.0 mm), offset < 1 mm tidak menggeser batas
pada sumbu z; efeknya hanya in-plane.
Offset dipilih pada referensi eksternal sendiri -> BUKAN estimasi zero-shot.

Membutuhkan surface_analysis.py di folder yang sama.

Contoh:
  python boundary_offset_analysis.py \
     --ref_dir wallner_egger_processed \
     --pred "PDDCA-only=output_wallner_by_pddca" "SegRap-only=output_wallner_by_segrap" \
     --cases_from_csv eval_wallner_by_pddca.csv \
     --out_prefix offset_analysis
Tambahkan union dua model: --union_of "PDDCA-only" "<nama model lain>"
"""

import os
import argparse
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from surface_analysis import read_mask


def dsc(a, b):
    s = a.sum() + b.sum()
    return 2.0 * (a & b).sum() / s if s else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref_dir", required=True)
    ap.add_argument("--pred", nargs="+", required=True, help='"Nama=folder"')
    ap.add_argument("--union_of", nargs=2, default=None)
    ap.add_argument("--cases", nargs="*", default=None)
    ap.add_argument("--cases_from_csv", default=None, help="CSV dengan kolom pat_id")
    ap.add_argument("--raters", nargs="+", default=["a", "b"])
    ap.add_argument("--case_prefix", default="pat")
    ap.add_argument("--ref_pattern", default="{cid}_{rater}.nii.gz")
    ap.add_argument("--pred_pattern", default="{cid}.nii.gz")
    ap.add_argument("--min_off", type=float, default=-1.5)
    ap.add_argument("--max_off", type=float, default=2.0)
    ap.add_argument("--step", type=float, default=0.25)
    ap.add_argument("--out_prefix", default="offset_analysis")
    args = ap.parse_args()

    if args.cases_from_csv:
        cases = [str(x) for x in pd.read_csv(args.cases_from_csv)["pat_id"].unique()]
    elif args.cases:
        cases = args.cases
    else:
        raise SystemExit("beri --cases atau --cases_from_csv")
    offsets = np.round(np.arange(args.min_off, args.max_off + 1e-9, args.step), 4)
    pred_dirs = dict(p.split("=", 1) for p in args.pred)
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
            preds["Union"] = preds[args.union_of[0]] | preds[args.union_of[1]]
        for name, m in preds.items():
            d_out = ndi.distance_transform_edt(~m, sampling=spacing)
            d_in = ndi.distance_transform_edt(m, sampling=spacing)
            for off in offsets:
                if off > 0:
                    mo = m | (d_out <= off)
                elif off < 0:
                    mo = m & (d_in > -off)
                else:
                    mo = m
                for r in args.raters:
                    rows.append({"pat_id": pid, "rater": r, "model": name, "offset_mm": off,
                                 "Dice": dsc(mo, refs[r])})
        print(f"ok {cid}")

    df = pd.DataFrame(rows)
    df.to_csv(f"{args.out_prefix}_per_case.csv", index=False)
    pat = df.groupby(["model", "offset_mm", "pat_id"]).Dice.mean().reset_index()
    summ = pat.groupby(["model", "offset_mm"]).Dice.agg(["mean", "std"]).reset_index()
    summ["mean"] *= 100
    summ["std"] *= 100
    summ.to_csv(f"{args.out_prefix}_summary.csv", index=False)

    print("\nRINGKASAN (DSC %, mean ± SD antar pasien; n =", pat.pat_id.nunique(), ")")
    for name in summ.model.unique():
        s = summ[summ.model == name].set_index("offset_mm")
        best = s["mean"].idxmax()
        print(f"  {name:<16s} offset 0: {s.loc[0.0, 'mean']:.2f}±{s.loc[0.0, 'std']:.2f} | "
              f"terbaik pada {best:+.2f} mm: {s.loc[best, 'mean']:.2f}±{s.loc[best, 'std']:.2f}")
        for probe in (0.75, -1.0):
            if probe in s.index:
                print(f"      offset {probe:+.2f} mm: {s.loc[probe, 'mean']:.2f}±{s.loc[probe, 'std']:.2f}")

    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    for name in summ.model.unique():
        s = summ[summ.model == name]
        ax.plot(s.offset_mm, s["mean"], marker="o", ms=3, lw=1.2, label=name)
        b = s.loc[s["mean"].idxmax()]
        ax.scatter([b.offset_mm], [b["mean"]], s=40, facecolor="none", edgecolor="black", zorder=4)
    ax.axvline(0, color="gray", lw=0.8, ls=":")
    ax.set_xlabel("Uniform boundary offset (mm; + dilation, − erosion)")
    ax.set_ylabel("Patient-level DSC (%)")
    ax.legend(frameon=False, fontsize=7)
    for ext in ("png", "pdf"):
        fig.savefig(f"{args.out_prefix}.{ext}", dpi=300, bbox_inches="tight")
    print(f"tersimpan: {args.out_prefix}.png/.pdf, _summary.csv, _per_case.csv")


if __name__ == "__main__":
    main()