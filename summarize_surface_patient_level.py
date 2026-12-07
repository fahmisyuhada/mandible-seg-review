"""
summarize_surface_patient_level.py
==================================
Mengagregasi surface_metrics_per_case.csv (keluaran surface_analysis.py) ke
TINGKAT PASIEN: rerata dua rater per pasien, lalu mean +/- SD antar pasien.
Untuk 'group' (mis. tiga run fusi) metrik dirata-rata dulu antar anggota
per (pasien, rater), baru antar rater.

Kolom tabel: ASD (mm), jarak bertanda (mm; + di luar reference, - di dalam),
dan persentase permukaan PREDIKSI dalam 0.5 / 1 / 2 mm dari permukaan reference
(arah prediksi -> reference).

Contoh:
  python summarize_surface_patient_level.py \
     --csv surface_analysis_out_v2/surface_metrics_per_case.csv \
     --models "pddca=PDDCA-only" "segrap=SegRap-only" \
              "da5=Generic augmentation (DA5)" "dr=Targeted domain randomization" \
              "union=Binary union" \
     --group "Learned fusion (3-run mean)=fus0,fus1,fus2" \
     --out_tex surface_table_rows.tex
"""

import argparse
import pandas as pd

COLS = ["ASSD_mm", "signed_mean_mm", "pred_surf_within_0.5mm_pct",
        "pred_surf_within_1.0mm_pct", "pred_surf_within_2.0mm_pct"]
FMT = ["{:.2f}", "{:+.2f}", "{:.1f}", "{:.1f}", "{:.1f}"]


def patient_level(sub):
    per_pair = sub.groupby(["pat_id", "rater"])[COLS].mean()
    return per_pair.groupby("pat_id").mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--models", nargs="+", required=True, help='"kunci=Label"')
    ap.add_argument("--group", nargs="*", default=[], help='"Label=kunci1,kunci2,..."')
    ap.add_argument("--out_tex", default="surface_table_rows.tex")
    args = ap.parse_args()

    df = pd.read_csv(args.csv, dtype={"pat_id": str})
    entries = []
    for item in args.models:
        key, label = item.split("=", 1)
        entries.append((label, df[df.model == key]))
    for item in args.group:
        label, members = item.split("=", 1)
        entries.append((label, df[df.model.isin(members.split(","))]))

    lines = []
    print("RINGKASAN TINGKAT PASIEN (mean ± SD antar pasien)")
    print(f"{'model':<34s}{'n':>3s}  ASD  | signed | <=0.5 | <=1 | <=2")
    for label, sub in entries:
        if sub.empty:
            print(f"  PERINGATAN: tidak ada data untuk '{label}' (cek nama model)")
            continue
        pl = patient_level(sub)
        m, s = pl.mean(), pl.std(ddof=1)
        cells = [("$" + f.format(m[c]) + r"\pm" + f.format(s[c]).lstrip("+") + "$")
                 for c, f in zip(COLS, FMT)]
        print(f"{label:<34s}{len(pl):>3d}  " + " | ".join(
            f"{f.format(m[c])}±{f.format(s[c]).lstrip('+')}" for c, f in zip(COLS, FMT)))
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    open(args.out_tex, "w").write("\n".join(lines) + "\n")
    print(f"\nbaris tabel LaTeX tersimpan: {args.out_tex}")


if __name__ == "__main__":
    main()
    