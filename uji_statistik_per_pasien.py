"""
uji_statistik_per_pasien.py
===========================
Uji berpasangan pada tingkat PASIEN (rerata lintas rater), bukan pada 20
pasangan rater-kasus. Menggantikan uji_signifikansi_lengkap_BERSIH.py untuk
nilai yang dilaporkan di naskah.

Per metrik (Dice, HD95, ASD):
  - selisih rerata (fusi - pembanding), median selisih
  - Wilcoxon signed-rank berpasangan dua sisi (n = jumlah pasien)
  - TOST berpasangan (uji-t) untuk beberapa margin DSC
  - CI 90% selisih (uji-t) dan CI 95% bootstrap tingkat pasien (resampling pasien)

Kolom CSV yang dibutuhkan (sama seperti skrip lama): pat_id, rater, Dice, HD95, ASD.
Dice dalam skala 0-1.

Contoh:
  python uji_statistik_per_pasien.py \
      --fusion_csv fusion_seed0.csv fusion_seed1.csv fusion_seed2.csv \
      --ref_csv pddca_wallner.csv --ref_name "PDDCA-only" \
      --margins 2 3 5 --out hasil_statistik_per_pasien.csv

Jika --fusion_csv diberi beberapa file (satu per seed), skrip menghitung
(a) hasil per seed dan (b) hasil memakai rerata tiga seed per pasien.
"""

import argparse
import numpy as np
import pandas as pd
from scipy import stats

METRICS = ["Dice", "HD95", "ASD"]


def per_patient(df_a, df_b, metric):
    m = df_a.merge(df_b, on=["pat_id", "rater"], suffixes=("_a", "_b"))
    g = m.groupby("pat_id")[[f"{metric}_a", f"{metric}_b"]].mean()
    return g[f"{metric}_a"].values, g[f"{metric}_b"].values, len(m), len(g)


def tost_paired(d, margin):
    """TOST untuk selisih berpasangan d; H0: |mean(d)| >= margin."""
    n = len(d)
    md, se = d.mean(), d.std(ddof=1) / np.sqrt(n)
    df = n - 1
    p1 = 1 - stats.t.cdf((md + margin) / se, df)   # H1: mean > -margin
    p2 = stats.t.cdf((md - margin) / se, df)       # H1: mean < +margin
    return max(p1, p2)


def boot_ci(d, n_boot=10000, seed=2024):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def analyse(x, y, metric, margins_pts, label):
    d = x - y
    n = len(d)
    scale = 100 if metric == "Dice" else 1
    unit = "poin DSC" if metric == "Dice" else "mm"
    row = {"perbandingan": label, "metrik": metric, "n_pasien": n,
           "rerata_A": x.mean() * scale, "SD_A": x.std(ddof=1) * scale,
           "rerata_B": y.mean() * scale, "SD_B": y.std(ddof=1) * scale,
           "selisih_rerata": d.mean() * scale, "selisih_median": np.median(d) * scale,
           "satuan_selisih": unit}
    try:
        row["p_wilcoxon"] = stats.wilcoxon(x, y).pvalue
    except ValueError:                      # semua selisih nol
        row["p_wilcoxon"] = np.nan
    se = d.std(ddof=1) / np.sqrt(n)
    tcrit = stats.t.ppf(0.95, n - 1)
    row["CI90_t_low"] = (d.mean() - tcrit * se) * scale
    row["CI90_t_high"] = (d.mean() + tcrit * se) * scale
    lo, hi = boot_ci(d)
    row["CI95_boot_low"], row["CI95_boot_high"] = lo * scale, hi * scale
    if metric == "Dice":
        for m in margins_pts:
            row[f"p_TOST_pm{m}"] = tost_paired(d, m / 100.0)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fusion_csv", nargs="+", required=True)
    ap.add_argument("--ref_csv", required=True)
    ap.add_argument("--ref_name", default="reference")
    ap.add_argument("--margins", nargs="+", type=float, default=[2, 3, 5])
    ap.add_argument("--out", default="hasil_statistik_per_pasien.csv")
    args = ap.parse_args()

    ref = pd.read_csv(args.ref_csv)
    rows = []

    # (a) per seed
    for path in args.fusion_csv:
        f = pd.read_csv(path)
        for metric in METRICS:
            x, y, n_pairs, n_pat = per_patient(f, ref, metric)
            if metric == "Dice":
                print(f"{path}: {n_pairs} pasangan rater-kasus -> {n_pat} pasien")
            rows.append(analyse(x, y, metric, args.margins,
                                f"fusion[{path}] vs {args.ref_name}"))

    # (b) rerata seed per pasien (hanya jika > 1 file)
    if len(args.fusion_csv) > 1:
        frames = [pd.read_csv(p) for p in args.fusion_csv]
        base = frames[0][["pat_id", "rater"]].copy()
        for metric in METRICS:
            stack = np.vstack([fr.set_index(["pat_id", "rater"]).loc[
                pd.MultiIndex.from_frame(base), metric].values for fr in frames])
            base[metric] = stack.mean(axis=0)
        for metric in METRICS:
            x, y, _, n_pat = per_patient(base, ref, metric)
            rows.append(analyse(x, y, metric, args.margins,
                                f"fusion[mean {len(frames)} seeds] vs {args.ref_name}"))

    out = pd.DataFrame(rows)
    out.to_csv(args.out, index=False)
    pd.set_option("display.width", 220, "display.max_columns", 40)
    print(out.round(4).to_string(index=False))
    print(f"\ntersimpan: {args.out}")
    print("Keterangan: TOST ekuivalen pada margin m bila p_TOST_pm{m} < 0.05 "
          "(setara CI90 selisih berada di dalam +/-m poin DSC).")


if __name__ == "__main__":
    main()