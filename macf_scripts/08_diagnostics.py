"""
08_diagnostics.py - APA yang menyebabkan keuntungan MACF di set eksternal? (diagnostik, bukan klaim)
  1. Dekomposisi: fusi (w,tau) pada delta=0  vs  efek margin (delta)
  2. Tren DSC / precision / recall terhadap delta untuk da5 tunggal dan untuk konfigurasi M1
  3. Per rater (a, b) dan per pasien: konsistensi arah
  4. Interval kepercayaan bootstrap berpasangan (pasien diambil ulang) untuk selisih DSC
  5. Wilcoxon + bootstrap untuk HD95 dan ASSD (butuh ext_per_patient_all_metrics.csv dari 07)
    python 08_diagnostics.py [--ext-set ext_ens]
"""
import argparse
import json
import math

import numpy as np
import pandas as pd

import macf_config as C
import macf_lib as L

ap = argparse.ArgumentParser()
ap.add_argument("--ext-set", default="ext_ens")
ap.add_argument("--boot", type=int, default=10000)
args = ap.parse_args()

meta, grid = L.load_meta()
members = meta["members"]
ext = L.load_set(args.ext_set)
D4, D = L.dsc_table(ext)                   # [n,R,C,nd], [n,C,nd]
prec, rec = L.prf_table(ext)               # [n,R,C,nd]
out = C.WORK / "results" / args.ext_set
sel = json.loads((out / "selected_configs.json").read_text())
deltas = grid.deltas
j0 = int(np.argmin(np.abs(deltas)))


def cell_of(name):
    s = sel[name]
    w = [s["weights"][m] for m in members]
    tau = float("inf") if s["tau_mm"] == "inf" else float(s["tau_mm"])
    return grid.find_cell(w, tau), int(np.argmin(np.abs(deltas - s["delta_mm"])))


c_da5, _ = cell_of("single:da5")
c_m1, j_m1 = cell_of("M1_mean")
c_m1min, j_m1min = cell_of("M1_min")
rng = np.random.RandomState(0)


def boot_ci(diff, B=args.boot):
    n = len(diff)
    idx = rng.randint(0, n, (B, n))
    m = diff[idx].mean(1)
    return float(diff.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


print(f"== 1. Dekomposisi selisih DSC M1_mean - da5 ({len(ext['cases'])} pasien, rata-rata 2 rater)")
a = D[:, c_da5, j0].mean()
b = D[:, c_m1, j0].mean()
c = D[:, c_m1, j_m1].mean()
print(f"   da5 tunggal, delta=0                      : {a:.4f}")
print(f"   (w,tau) M1, delta=0   [efek fusi]         : {b:.4f}   ({b - a:+.4f})")
print(f"   (w,tau) M1, delta={deltas[j_m1]:+.2f} [+efek margin]   : {c:.4f}   ({c - b:+.4f})")
d1 = D[:, c_da5, :].mean(0)
print(f"   da5 tunggal + delta terbaik (DIAGNOSTIK)  : {d1.max():.4f} @ delta={deltas[int(d1.argmax())]:+.2f}")

print("\n== 2. Tren terhadap delta (rata-rata pasien & rater)")
rows = []
for lab, cc in [("da5 tunggal", c_da5), ("M1 (w,tau)", c_m1), ("M1_min (w,tau)", c_m1min)]:
    for j, d in enumerate(deltas):
        rows.append(dict(config=lab, delta=d, dsc=D[:, cc, j].mean(),
                         precision=np.nanmean(prec[:, :, cc, j]), recall=np.nanmean(rec[:, :, cc, j])))
tr = pd.DataFrame(rows)
tr.to_csv(out / "diag_delta_trend.csv", index=False)
print(tr[tr.delta.isin([-1.0, -0.5, 0.0, 0.25, 0.5, 1.0, 2.0])].round(4).to_string(index=False))

print("\n== 3. Per rater dan per pasien (M1_mean - da5, DSC)")
for r, rn in enumerate(ext["raters"]):
    dd = D4[:, r, c_m1, j_m1] - D4[:, r, c_da5, j0]
    print(f"   rater {rn}: rata-rata selisih {dd.mean():+.4f};  pasien membaik {int((dd > 0).sum())}/{len(dd)}")
dp = D[:, c_m1, j_m1] - D[:, c_da5, j0]
for cs, v in zip(ext["cases"], dp):
    print(f"   {cs:8s} {v:+.4f}")

print(f"\n== 4. Bootstrap berpasangan 95% CI (pasien diambil ulang, B={args.boot})")
cmp = {
    "M1_mean - da5": D[:, c_m1, j_m1] - D[:, c_da5, j0],
    "M1_min - da5": D[:, c_m1min, j_m1min] - D[:, c_da5, j0],
    "M1_mean - M1_min": D[:, c_m1, j_m1] - D[:, c_m1min, j_m1min],
}
Bd = L.baseline_dsc(ext)
cmp["M1_mean - probavg"] = D[:, c_m1, j_m1] - Bd[:, L.BASELINES.index("probavg")]
ci_rows = []
for k, v in cmp.items():
    m, lo, hi = boot_ci(v)
    ci_rows.append(dict(comparison=k, metric="DSC", mean_diff=m, ci_lo=lo, ci_hi=hi))
    print(f"   {k:20s} DSC {m:+.4f}  [{lo:+.4f}, {hi:+.4f}]")

f = out / "ext_per_patient_all_metrics.csv"
if f.exists():
    print("\n== 5. HD95 / ASSD (mm, lebih kecil lebih baik)")
    L_ = pd.read_csv(f)
    for metric in ["hd95", "assd"]:
        P = L_.pivot(index="case", columns="config", values=metric)
        for a_, b_ in [("M1_mean", "single:da5"), ("M1_min", "single:da5"), ("M1_min", "M1_mean")]:
            d = (P[a_] - P[b_]).values
            m, lo, hi = boot_ci(d)
            w = L.paired_wilcoxon(P[a_].values, P[b_].values)
            ci_rows.append(dict(comparison=f"{a_} - {b_}", metric=metric, mean_diff=m, ci_lo=lo, ci_hi=hi, p_wilcoxon=w["p"]))
            print(f"   {metric:5s} {a_} - {b_:11s}: {m:+.3f} [{lo:+.3f}, {hi:+.3f}]  Wilcoxon p={w['p']:.4f}  "
                  f"(pasien lebih baik: {int((d < 0).sum())}/{len(d)})")
else:
    print("\n(lewati bagian 5: jalankan 07 tanpa --no-surface)")
pd.DataFrame(ci_rows).to_csv(out / "diag_bootstrap_ci.csv", index=False)
print(f"\nTulis -> {out}")