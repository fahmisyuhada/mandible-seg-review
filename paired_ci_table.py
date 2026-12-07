"""
paired_ci_table.py
==================
Selisih DSC berpasangan antar model pada set eksternal, tingkat PASIEN.

Membaca <prefix>_patient_level.csv (keluaran external_overextension_analysis.py;
kolom: model, pat_id, dsc, ...). Untuk tiap pasangan "A|B" dihitung selisih A - B
per pasien (poin DSC), lalu:
  - rerata selisih,
  - interval kepercayaan 95% bootstrap persentil atas pasien (resampling pasien
    dengan pengembalian, --n_boot kali, seed tetap),
  - uji Wilcoxon signed-rank dua sisi,
  - jumlah pasien dengan selisih > 0 dan rentang selisih.
Semua perbandingan eksploratif dan tidak dikoreksi untuk multiplisitas.

Contoh:
  python paired_ci_table.py \
     --csv overextension_patient_level.csv \
     --pairs "union|PDDCA-only" "Generic augmentation (DA5)|Domain-randomized" ...
"""

import argparse
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--pairs", nargs="+", required=True, help='"ModelA|ModelB" (selisih A - B)')
    ap.add_argument("--n_boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    df = pd.read_csv(args.csv, dtype={"pat_id": str})
    wide = df.pivot(index="pat_id", columns="model", values="dsc") * 100.0
    rng = np.random.default_rng(args.seed)

    print(f"n pasien = {len(wide)}; bootstrap {args.n_boot}x, seed {args.seed}\n")
    print(f"{'A - B':<62s} {'rerata':>7s} {'CI 95%':>17s} {'p':>7s}  {'A>B':>5s}  rentang")
    for item in args.pairs:
        a, b = item.split("|", 1)
        for m in (a, b):
            if m not in wide.columns:
                raise SystemExit(f"model '{m}' tidak ada. Tersedia: {list(wide.columns)}")
        d = (wide[a] - wide[b]).dropna().values
        idx = rng.integers(0, len(d), size=(args.n_boot, len(d)))
        boot = d[idx].mean(axis=1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        p = wilcoxon(d).pvalue if np.any(d != 0) else float("nan")
        print(f"{(a + ' - ' + b):<62s} {d.mean():+7.2f} [{lo:+6.2f}, {hi:+6.2f}] {p:7.3f}  "
              f"{int((d > 0).sum()):>2d}/{len(d):<2d}  [{d.min():+.2f}, {d.max():+.2f}]")


if __name__ == "__main__":
    main()