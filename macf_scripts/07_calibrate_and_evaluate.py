"""
07_calibrate_and_evaluate.py - kalibrasi (w, tau, delta) dan evaluasi MACF.

Mode kalibrasi
  M0      union tanpa kalibrasi (bobot seragam, tau=0, delta=0)
  M1      TANPA label target: pilih (w,tau,delta) dari tabel OOF sumber (PDDCA + SegRap):
            M1_mean = maksimum rata-rata DSC antar-domain;  M1_min = maksimum DSC domain terburuk
          ablasi: M1_mean_delta0 (hanya w,tau; tanpa margin), M1_mean_single (satu anggota + delta)
  M2      few-shot LOPO pada Wallner-Egger: pilih dari k pasien LAIN berlabel, nilai pada pasien ke-p
          ('full' = cari (w,tau,delta); 'delta_only' = (w,tau) dari M1, cari delta)
  ORACLE  pilih pada data target itu sendiri (batas atas; JANGAN dilaporkan sebagai metode)

    python 07_calibrate_and_evaluate.py                  # eksternal = ext_ens, metrik permukaan ikut dihitung
    python 07_calibrate_and_evaluate.py --no-surface     # hanya DSC (cepat)
    python 07_calibrate_and_evaluate.py --ext-set ext_f0 # sensitivitas: fold tunggal
Keluaran: <WORK>/results/<ext-set>/  (*.csv, selected_configs.json, REPORT.md, *.png)
"""
import argparse
import json
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import macf_config as C
import macf_lib as L

ap = argparse.ArgumentParser()
ap.add_argument("--ext-set", default="ext_ens")
ap.add_argument("--no-surface", action="store_true")
ap.add_argument("--surface-oof", action="store_true", help="juga hitung HD95/ASSD untuk OOF (lambat)")
ap.add_argument("--reps", type=int, default=20)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

meta, grid = L.load_meta()
members = meta["members"]
K = len(members)
deltas = grid.deltas
Cn, nd = grid.n_cells, len(deltas)
j0 = int(np.argmin(np.abs(deltas)))
assert abs(deltas[j0]) < 1e-9, "grid delta harus memuat 0"
absd_flat = np.tile(np.abs(deltas), Cn)
OUT = C.WORK / "results" / args.ext_set
OUT.mkdir(parents=True, exist_ok=True)

oof = L.load_set("oof")
ext = L.load_set(args.ext_set)
_, Do = L.dsc_table(oof)        # [n, C, nd]
_, De = L.dsc_table(ext)
Bo, Be = L.baseline_dsc(oof), L.baseline_dsc(ext)     # [n, nb]
dom = np.array([L.domain_of(c) for c in oof["cases"]])
assign = L.load_assignment()
fold = np.array([assign[c] for c in oof["cases"]])
n_o, n_e = len(oof["cases"]), len(ext["cases"])
print(f"OOF: {n_o} kasus (pddca={int((dom=='pddca').sum())}, segrap={int((dom=='segrap').sum())});  "
      f"{args.ext_set}: {n_e} pasien, rater={ext['raters']}")

onehot = np.array([(grid.cell_wt(c)[0] > 0).sum() == 1 for c in range(Cn)])
ALL = np.ones((Cn, nd), bool)
D0 = np.zeros((Cn, nd), bool); D0[:, j0] = True
SINGLE = np.zeros((Cn, nd), bool); SINGLE[onehot, :] = True
uniform = np.full(K, 1.0 / K)
c_union = grid.find_cell(uniform, 0.0)


def src_score(idx, how):
    per = [np.nanmean(Do[idx[dom[idx] == d]], axis=0) for d in ("pddca", "segrap") if (dom[idx] == d).any()]
    per = np.stack(per)
    return per.mean(0) if how == "mean" else per.min(0)


def select(score, allowed):
    flat = np.where(allowed, score, -np.inf).ravel()
    i = L.argmax_pref(flat, absd_flat)
    return divmod(i, nd)


FAMILIES = {"M1_mean": ("mean", ALL), "M1_min": ("min", ALL),
            "M1_mean_delta0": ("mean", D0), "M1_mean_single": ("mean", SINGLE)}
all_idx = np.arange(n_o)
cfg = {}      # nama -> dict(kind, c, j)
for name, (how, allowed) in FAMILIES.items():
    c, j = select(src_score(all_idx, how), allowed)
    cfg[name] = dict(kind="cell", c=int(c), j=int(j))
cfg["M0_union"] = dict(kind="cell", c=int(c_union), j=j0)
for k, m in enumerate(members):
    e = np.zeros(K); e[k] = 1
    cfg[f"single:{m}"] = dict(kind="cell", c=int(grid.find_cell(e, 0.0)), j=j0)
for i, b in enumerate(L.BASELINES):
    cfg[f"base:{b}"] = dict(kind="base", i=i)
# ORACLE (eksternal, in-sample) - hanya sebagai batas atas
c, j = select(np.nanmean(De, axis=0), ALL)
cfg["ORACLE_ext(in-sample)"] = dict(kind="cell", c=int(c), j=int(j))

sel_json = {}
for n, v in cfg.items():
    if v["kind"] == "cell":
        w, tau = grid.cell_wt(v["c"])
        sel_json[n] = dict(weights={m: float(x) for m, x in zip(members, w)},
                           tau_mm="inf" if math.isinf(tau) else tau, delta_mm=float(deltas[v["j"]]))
    else:
        sel_json[n] = dict(baseline=L.BASELINES[v["i"]])
(OUT / "selected_configs.json").write_text(json.dumps(sel_json, indent=2))
print("\nKonfigurasi terpilih:")
for n, v in sel_json.items():
    print(f"  {n:24s} {v}")


def case_dsc(D, B, v):
    if v["kind"] == "cell":
        return D[:, v["c"], v["j"]]
    return B[:, v["i"]]


# ------------------------------------------------------------------ OOF
rows = []
for n, v in cfg.items():
    if n.startswith("ORACLE"):
        continue
    d = case_dsc(Do, Bo, v)
    rows.append(dict(config=n, protocol="seleksi pada data ini" if n.startswith("M1") else "tanpa kalibrasi",
                     pddca=np.nanmean(d[dom == "pddca"]), segrap=np.nanmean(d[dom == "segrap"]),
                     domain_mean=np.mean([np.nanmean(d[dom == "pddca"]), np.nanmean(d[dom == "segrap"])]),
                     pooled=np.nanmean(d)))
# nested (seleksi pada 4 fold, evaluasi pada fold ke-5) -> estimasi jujur untuk M1 di domain sumber
for name, (how, allowed) in FAMILIES.items():
    d = np.full(n_o, np.nan)
    for f in range(C.N_FOLDS):
        tr, te = np.where(fold != f)[0], np.where(fold == f)[0]
        c, j = select(src_score(tr, how), allowed)
        d[te] = Do[te, c, j]
    rows.append(dict(config=name, protocol="nested 5-fold (jujur)", pddca=np.nanmean(d[dom == "pddca"]),
                     segrap=np.nanmean(d[dom == "segrap"]),
                     domain_mean=np.mean([np.nanmean(d[dom == "pddca"]), np.nanmean(d[dom == "segrap"])]),
                     pooled=np.nanmean(d)))
oof_df = pd.DataFrame(rows)
oof_df.to_csv(OUT / "oof_summary.csv", index=False)

# per fold (distribusi sumber): DSC per fold untuk config utama
pf = []
for n in ["M0_union", "M1_mean", "M1_min"] + [f"single:{m}" for m in members]:
    d = case_dsc(Do, Bo, cfg[n])
    for f in range(C.N_FOLDS):
        pf.append(dict(config=n, fold=f, dsc=np.nanmean(d[fold == f])))
pd.DataFrame(pf).pivot(index="config", columns="fold", values="dsc").to_csv(OUT / "oof_per_fold.csv")

# ------------------------------------------------------------------ eksternal (DSC dari tabel)
per_pat = pd.DataFrame({"patient": ext["cases"]})
for n, v in cfg.items():
    per_pat[n] = case_dsc(De, Be, v)
per_pat.to_csv(OUT / "ext_per_patient_dsc.csv", index=False)

# ------------------------------------------------------------------ statistik berpasangan (n kecil, tanpa koreksi)
best_single = max([f"single:{m}" for m in members],
                  key=lambda s: float(oof_df[(oof_df.config == s)].domain_mean.iloc[0]))
stat_rows = []
for a in ["M1_mean", "M1_min", "M0_union"]:
    for b in ["M0_union", best_single, "base:probavg", "base:vote", "M1_mean_delta0", "M1_mean_single"]:
        if a == b:
            continue
        r = L.paired_wilcoxon(per_pat[a], per_pat[b])
        stat_rows.append(dict(a=a, b=b, mean_a=per_pat[a].mean(), mean_b=per_pat[b].mean(), **r))
stats_df = pd.DataFrame(stat_rows)
stats_df.to_csv(OUT / "ext_stats_wilcoxon.csv", index=False)

# ------------------------------------------------------------------ few-shot (M2)
De_m = De
fs_rows = []
for k in [k for k in C.FEWSHOT_K if k <= n_e - 1]:
    for mode in ("full", "delta_only"):
        v = L.fewshot_lopo(De_m, deltas, k, mode, fixed_cell=cfg["M1_mean"]["c"], reps=args.reps, seed=args.seed)
        fs_rows.append(dict(k=k, mode=mode, mean=np.mean(v), sd=np.std(v, ddof=1) if len(v) > 1 else np.nan))
fs_df = pd.DataFrame(fs_rows)
fs_df.to_csv(OUT / "ext_fewshot.csv", index=False)

# ------------------------------------------------------------------ metrik permukaan (HD95/ASSD) dari masker nyata
def case_inputs(setname, cid):
    if setname == "oof":
        return [C.WORK / "oof" / m / f"{cid}.npz" for m in members], [L.universe_label(cid)]
    pid = cid[3:]
    return ([C.WORK / setname / m / f"{cid}.npz" for m in members],
            [L.ext_label(pid, r) for r in ext["raters"]])


def surface_eval(setname, cases):
    out = {n: [] for n in cfg}
    for cid in cases:
        pp, gp = case_inputs(setname, cid)
        probs = [L.read_prob_fg(p) for p in pp]
        gts, sp = [], None
        for g in gp:
            a, s = L.read_mask(g); gts.append(a); sp = sp or s
        masks = [p > C.THRESH for p in probs]
        cf = L.CaseFusion(masks, sp, extra=gts)
        bm = L.baseline_masks(masks, probs)
        gtc = [cf.crop(g) for g in gts]
        for n, v in cfg.items():
            if v["kind"] == "cell":
                w, tau = grid.cell_wt(v["c"])
                m = cf.mask(w, tau, deltas[v["j"]])
            else:
                m = cf.crop(bm[L.BASELINES[v["i"]]])
            ms = [L.seg_metrics(m, g, sp) for g in gtc]
            out[n].append({k: np.nanmean([x[k] for x in ms]) for k in ms[0]} | {"case": cid})
        print(f"   {cid} selesai", flush=True)
    return out


def summarize(res):
    rows = []
    for n, lst in res.items():
        df = pd.DataFrame(lst)
        rows.append(dict(config=n, **{f"{k}_mean": df[k].mean() for k in ["dsc", "jc", "precision", "recall", "hd95", "assd"]},
                         dsc_sd=df.dsc.std(ddof=1), hd95_sd=df.hd95.std(ddof=1)))
    return pd.DataFrame(rows)


if not args.no_surface:
    print(f"\nMetrik permukaan ({args.ext_set}) ...")
    res_e = surface_eval(args.ext_set, ext["cases"])
    ext_df = summarize(res_e)
    long = pd.concat([pd.DataFrame(v).assign(config=n) for n, v in res_e.items()])
    long.to_csv(OUT / "ext_per_patient_all_metrics.csv", index=False)
else:
    ext_df = pd.DataFrame([dict(config=n, dsc_mean=per_pat[n].mean(), dsc_sd=per_pat[n].std(ddof=1)) for n in cfg])
ext_df.to_csv(OUT / "ext_summary.csv", index=False)
if args.surface_oof:
    print("\nMetrik permukaan OOF ...")
    res_o = surface_eval("oof", oof["cases"])
    pd.concat([pd.DataFrame(v).assign(config=n) for n, v in res_o.items()]).to_csv(OUT / "oof_all_metrics.csv", index=False)

# ------------------------------------------------------------------ gambar
fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharey=False)
cm = grid.cell_wt(cfg["M1_mean"]["c"])
curves = [("M1_mean (w,tau)", cfg["M1_mean"]["c"]), ("union", c_union)] + \
         [(f"single:{m}", cfg[f"single:{m}"]["c"]) for m in members]
for lab, c in curves:
    ax[0].plot(deltas, np.mean([np.nanmean(Do[dom == d][:, c, :], axis=0) for d in ("pddca", "segrap")], axis=0), label=lab)
    ax[1].plot(deltas, np.nanmean(De[:, c, :], axis=0), label=lab)
for a, t in zip(ax, ["sumber (OOF, rata-rata PDDCA & SegRap)", f"eksternal {args.ext_set}"]):
    a.axvline(0, color="gray", lw=.5); a.set_xlabel("delta (mm)"); a.set_ylabel("DSC"); a.set_title(t, fontsize=10)
ax[1].legend(fontsize=7)
fig.tight_layout(); fig.savefig(OUT / "dsc_vs_delta.png", dpi=150); plt.close(fig)

fig, a = plt.subplots(figsize=(5, 3.6))
for mode, g in fs_df.groupby("mode"):
    a.errorbar(g.k, g["mean"], yerr=g.sd, marker="o", capsize=3, label=f"M2 {mode}")
a.axhline(per_pat["M1_mean"].mean(), ls="--", c="C2", label="M1_mean (tanpa label)")
a.axhline(per_pat["M0_union"].mean(), ls=":", c="k", label="union")
a.set_xlabel("k pasien berlabel"); a.set_ylabel("DSC eksternal (LOPO)"); a.legend(fontsize=7)
fig.tight_layout(); fig.savefig(OUT / "fewshot_curve.png", dpi=150); plt.close(fig)


# ------------------------------------------------------------------ laporan
def md(df, fmt="{:.4f}"):
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(fmt.format(x) if isinstance(x, (float, np.floating)) else str(x) for x in r) + " |")
    return "\n".join(out)


rep = [f"# Laporan MACF ({args.ext_set})\n",
       f"Anggota: {members}; grid: {len(grid.W)} bobot x {len(grid.taus)} tau x {nd} delta; threshold prob = {C.THRESH}.\n",
       "## Konfigurasi terpilih\n```json\n" + json.dumps(sel_json, indent=1) + "\n```\n",
       "## OOF (domain sumber)\n" + md(oof_df) + "\n",
       "## Eksternal - ringkasan\n" + md(ext_df) + "\n",
       "## Eksternal - uji Wilcoxon berpasangan (n kecil, TANPA koreksi multipel)\n" + md(stats_df) + "\n",
       "## Few-shot LOPO (M2)\n" + md(fs_df) + "\n",
       "## Catatan keterbatasan (wajib dibawa ke naskah)\n"
       "- ORACLE memilih konfigurasi pada data target: batas atas, bukan metode.\n"
       "- Wallner-Egger sudah pernah dilihat saat desain; M2 jujur hanya sebagai few-shot dengan label target eksplisit.\n"
       "- n=10 pasien: p-value tanpa koreksi; laporkan juga ukuran efek & CI.\n"
       "- OOF memakai 1 model fold per kasus, eksternal memakai ensemble 5 fold (jalankan --ext-set ext_f0.. untuk sensitivitas).\n"
       "- Baris M1 'seleksi pada data ini' optimistik; pakai baris 'nested' untuk klaim domain sumber.\n"]
(OUT / "REPORT.md").write_text("\n".join(rep))
print(f"\n=== OOF ===\n{oof_df.round(4).to_string(index=False)}")
print(f"\n=== Eksternal ({args.ext_set}) ===\n{ext_df.round(4).to_string(index=False)}")
print(f"\n=== Wilcoxon ===\n{stats_df.round(4).to_string(index=False)}")
print(f"\n=== Few-shot ===\n{fs_df.round(4).to_string(index=False)}")
print(f"\nSemua keluaran di {OUT}")
