"""
figure_external_comparison.py
=============================
Figure 5: evaluasi eksternal (Wallner-Egger) pada tingkat pasien.
  (A) DSC per pasien, berpasangan antar model (garis menghubungkan pasien yang sama)
  (B) HD95 dan ASD per pasien (titik individual, median; outlier terlihat)
  (C) selisih DSC (model - acuan) per pasien untuk tiap seed fusi, rerata 3 seed,
      dan model tambahan; pita abu-abu = margin ekuivalensi

Semua nilai berasal dari CSV; tidak ada tanda signifikansi. Nilai pasien =
rerata dua rater (CSV harus punya kolom pat_id, rater, Dice, HD95, ASD).

Contoh (hanya CSV yang sudah pasti ada; tambah model lain bila ada):
  python figure_external_comparison.py \
     --csv "PDDCA-only=eval_wallner_by_pddca.csv" \
           "Seed 0=eval_wallner_fusion_V2_seed0.csv" \
           "Seed 1=eval_wallner_fusion_V2_seed1.csv" \
           "Seed 2=eval_wallner_fusion_V2_seed2.csv" \
     --seeds "Seed 0" "Seed 1" "Seed 2" \
     --panelA "PDDCA-only" "Fusion (3-seed mean)" \
     --ref "PDDCA-only" --margin 2 --out_prefix fig5_external
"""

import re
import argparse
import textwrap
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEEDMEAN = "Fusion (3-seed mean)"
PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#7F7F7F"]


def norm_id(s):
    return re.sub(r"\.nii(\.gz)?$", "", str(s).strip())


def load_patient(path):
    df = pd.read_csv(path)
    need = {"pat_id", "rater", "Dice", "HD95", "ASD"}
    if not need <= set(df.columns):
        raise SystemExit(f"{path}: kolom kurang: {sorted(need - set(df.columns))}")
    df["pat_id"] = df["pat_id"].map(norm_id)
    return df.groupby("pat_id")[["Dice", "HD95", "ASD"]].mean()


def wrap(s, w=11):
    return "\n".join(textwrap.wrap(s, w)) if len(s) > w else s


def strip(ax, x, v, col, rng, jitter=0.0, s=16):
    ax.scatter(x + rng.uniform(-jitter, jitter, len(v)) if jitter else np.full(len(v), x), v,
               s=s, color=col, alpha=0.85, edgecolor="white", linewidth=0.4, zorder=3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", nargs="+", required=True, help='"Nama=path"')
    ap.add_argument("--seeds", nargs="*", default=[], help="nama seed fusi (kunci --csv)")
    ap.add_argument("--panelA", nargs="+", required=True)
    ap.add_argument("--panelB", nargs="*", default=None, help="default = --panelA")
    ap.add_argument("--ref", required=True, help="acuan panel C")
    ap.add_argument("--c_extra", nargs="*", default=[], help="model tambahan di panel C")
    ap.add_argument("--margin", type=float, default=2.0, help="margin ekuivalensi (poin DSC)")
    ap.add_argument("--hd95_log", action="store_true")
    ap.add_argument("--out_prefix", default="fig5_external")
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args()

    D = {}
    for item in args.csv:
        name, path = item.split("=", 1)
        D[name.strip()] = load_patient(path.strip())
    if args.seeds:
        idx = D[args.seeds[0]].index
        D[SEEDMEAN] = sum(D[s].reindex(idx) for s in args.seeds) / len(args.seeds)

    names_all = set(args.panelA) | set(args.panelB or []) | {args.ref} | set(args.c_extra)
    for n in names_all:
        if n not in D:
            raise SystemExit(f"nama '{n}' tidak ada di --csv (tersedia: {list(D)})")
    common = sorted(set.intersection(*[set(D[n].index) for n in names_all]))
    print(f"pasien bersama untuk semua model: {len(common)}")
    if len(common) != 10:
        print("PERINGATAN: jumlah pasien bukan 10 -- cek kecocokan pat_id antar CSV.")
    for n in D:
        D[n] = D[n].loc[common]

    panelB = args.panelB or args.panelA
    colors = {n: PALETTE[i % len(PALETTE)] for i, n in enumerate(dict.fromkeys(args.panelA + panelB))}
    rng = np.random.default_rng(0)

    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(8.8, 4.1))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.15, 1.0, 1.25], wspace=0.42, hspace=0.38,
                          left=0.06, right=0.99, top=0.88, bottom=0.17)
    axA = fig.add_subplot(gs[:, 0])
    axB1 = fig.add_subplot(gs[0, 1])
    axB2 = fig.add_subplot(gs[1, 1], sharex=axB1)
    axC = fig.add_subplot(gs[:, 2])

    # ------------------------------ Panel A: DSC berpasangan
    M = np.column_stack([D[n]["Dice"].values * 100 for n in args.panelA])
    for row in M:
        axA.plot(range(len(args.panelA)), row, color="gray", alpha=0.45, lw=0.8, zorder=1)
    for i, n in enumerate(args.panelA):
        strip(axA, i, M[:, i], colors[n], rng)
        axA.scatter([i], [M[:, i].mean()], marker="D", s=34, color="white", edgecolor="black",
                    linewidth=0.9, zorder=4)
    axA.set_xticks(range(len(args.panelA)))
    axA.set_xticklabels([wrap(n) for n in args.panelA], fontsize=7)
    axA.set_xlim(-0.4, len(args.panelA) - 0.6)
    axA.set_ylabel("DSC per patient (%)")
    axA.scatter([], [], marker="D", s=34, color="white", edgecolor="black", label=f"mean ($n$={len(common)})")
    axA.legend(frameon=False, fontsize=7, loc="lower left")

    # ------------------------------ Panel B: HD95 dan ASD
    for ax, met, lab in ((axB1, "HD95", "HD95 (mm)"), (axB2, "ASD", "ASD (mm)")):
        for i, n in enumerate(panelB):
            v = D[n][met].values
            strip(ax, i, v, colors[n], rng, jitter=0.12, s=14)
            ax.hlines(np.median(v), i - 0.28, i + 0.28, color="black", lw=1.4, zorder=4)
        ax.set_ylabel(lab)
        if met == "HD95" and args.hd95_log:
            ax.set_yscale("log")
    axB1.tick_params(labelbottom=False)
    axB2.set_xticks(range(len(panelB)))
    axB2.set_xticklabels([wrap(n, 10) for n in panelB], fontsize=7)
    axB2.set_xlim(-0.5, len(panelB) - 0.5)
    axB1.scatter([], [], marker="_", s=60, color="black", label="median")
    axB1.legend(frameon=False, fontsize=7, loc="upper right")

    # ------------------------------ Panel C: selisih DSC vs acuan
    items = list(args.seeds) + ([SEEDMEAN] if args.seeds else []) + list(args.c_extra)
    ref = D[args.ref]["Dice"].values * 100
    axC.axhspan(-args.margin, args.margin, color="gray", alpha=0.18, lw=0,
                label=f"$\\pm${args.margin:g} points")
    axC.axhline(0, color="black", lw=0.8)
    print(f"\nPANEL C: selisih DSC terhadap {args.ref} (poin)")
    for i, n in enumerate(items):
        diff = D[n]["Dice"].values * 100 - ref
        col = ("#D55E00" if n in args.seeds else "#009E73" if n == SEEDMEAN else "#0072B2")
        strip(axC, i, diff, col, rng, jitter=0.12)
        axC.scatter([i], [diff.mean()], marker="D", s=34, color="white", edgecolor="black",
                    linewidth=0.9, zorder=4)
        print(f"  {n:<24s} rerata {diff.mean():+.2f}  rentang [{diff.min():+.2f}, {diff.max():+.2f}]  "
              f"> 0 pada {int((diff > 0).sum())}/{len(diff)} pasien")
    axC.set_xticks(range(len(items)))
    axC.set_xticklabels([wrap(n, 9) for n in items], fontsize=7)
    axC.set_xlim(-0.5, len(items) - 0.5)
    axC.set_ylabel(f"DSC difference vs.\\ {args.ref} (points)".replace("\\ ", " "))
    axC.legend(frameon=False, fontsize=7, loc="upper left")

    print("\nPANEL A/B (nilai pasien = rerata dua rater):")
    for n in dict.fromkeys(args.panelA + panelB):
        d = D[n]
        print(f"  {n:<24s} DSC {d.Dice.mean() * 100:.2f}±{d.Dice.std(ddof=1) * 100:.2f}  "
              f"HD95 median {d.HD95.median():.2f} (maks {d.HD95.max():.2f})  "
              f"ASD median {d.ASD.median():.2f} (maks {d.ASD.max():.2f})")

    # label panel pada satu garis horizontal
    for letter, ax in zip("ABC", (axA, axB1, axC)):
        fig.text(ax.get_position().x0, 0.975, letter, fontsize=11, fontweight="bold",
                 ha="left", va="top")

    for ext in ("png", "pdf"):
        out = f"{args.out_prefix}.{ext}"
        fig.savefig(out, dpi=args.dpi, bbox_inches="tight")
        print("tersimpan:", out)


if __name__ == "__main__":
    main()