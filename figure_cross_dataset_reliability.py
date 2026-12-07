"""
figure_cross_dataset_reliability.py
===================================
Figure 3: (A) DSC per kasus untuk tiap skenario evaluasi, (B) precision vs recall
per kasus untuk dua arah transfer. Semua titik adalah nilai per kasus dari CSV
Anda (tidak ada data sintetis, tidak ada tanda signifikansi).

CSV yang dibaca: keluaran evaluate_predictions di APP.ipynb, kolom
    case_id, Dice, IoU, HD95, ASD, Precision, Recall
(Dice dalam skala 0-1; kolom id boleh juga bernama pat_id atau case).

Satu skenario = satu argumen --scen, pasangan kunci=nilai dipisah titik koma:
    label   nama yang tampil di sumbu x (wajib)
    csv     file hasil evaluasi per kasus (wajib)
    ids     (opsional) file teks berisi id kasus yang dipakai, satu per baris;
            tanpa ini semua baris CSV dipakai. Dipakai untuk membatasi ke
            kasus validasi fold 0 pada skenario within-source/pooled.
    group   within | transfer | pooled   (menentukan warna)
    panelb  1 jika skenario ikut Panel B (default 0)

Contoh:
  python figure_cross_dataset_reliability.py \
    --scen "label=PDDCA→PDDCA;csv=A.csv;ids=val_pddca.txt;group=within" \
    --scen "label=PDDCA→SegRap;csv=B.csv;group=transfer;panelb=1" \
    --out_prefix fig3_cross_dataset
"""

import argparse
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = {"within": "#0072B2", "transfer": "#D55E00", "pooled": "#009E73"}
B_COLORS = ["#D55E00", "#CC79A7", "#E69F00", "#56B4E9"]
B_MARKERS = ["o", "s", "^", "D"]


def norm_id(s):
    s = str(s).strip()
    s = re.sub(r"\.nii(\.gz)?$", "", s)
    s = re.sub(r"^(pddca|segrap)_", "", s, flags=re.I)
    return s


def parse_scen(text):
    d = {}
    for part in text.split(";"):
        if "=" in part:
            k, v = part.split("=", 1)
            d[k.strip()] = v.strip()
    for req in ("label", "csv"):
        if req not in d:
            raise SystemExit(f"--scen tanpa '{req}': {text}")
    d.setdefault("group", "transfer")
    d["panelb"] = d.get("panelb", "0") in ("1", "true", "yes")
    return d


def load(sc):
    df = pd.read_csv(sc["csv"])
    idcol = next((c for c in ("case_id", "pat_id", "case") if c in df.columns), None)
    if idcol is None:
        raise SystemExit(f"{sc['csv']}: tidak ada kolom case_id/pat_id/case")
    df["_id"] = df[idcol].map(norm_id)
    if sc.get("ids"):
        want = [norm_id(x) for x in open(sc["ids"]).read().split() if x.strip()]
        df = df[df["_id"].isin(set(want))]
        missing = sorted(set(want) - set(df["_id"]))
        if missing:
            print(f"  PERINGATAN [{sc['label']}]: {len(missing)} id di daftar tidak ada di CSV: {missing[:5]}")
    return df.reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scen", action="append", required=True)
    ap.add_argument("--out_prefix", default="fig3_cross_dataset")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--width", type=float, default=7.4, help="lebar figur (inci)")
    ap.add_argument("--ylim", nargs=2, type=float, default=None,
                    help="batas sumbu y panel A (persen), mis. 0 100")
    args = ap.parse_args()

    scens = [parse_scen(s) for s in args.scen]
    data = []
    print("RINGKASAN (nilai per kasus dari CSV):")
    for sc in scens:
        df = load(sc)
        dsc = df["Dice"].values * 100
        data.append((sc, df, dsc))
        print(f"  {sc['label']:<22s} n={len(df):3d}  DSC mean={dsc.mean():.2f}  "
              f"median={np.median(dsc):.2f}  SD={dsc.std(ddof=1) if len(dsc) > 1 else float('nan'):.2f}")

    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(args.width, 3.5))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.9, 1.0], wspace=0.28)
    axA = fig.add_subplot(gs[0])
    axB = fig.add_subplot(gs[1])

    # ------------------------------ Panel A
    rng = np.random.default_rng(0)
    for i, (sc, df, dsc) in enumerate(data):
        col = COLORS.get(sc["group"], "#555555")
        axA.boxplot([dsc], positions=[i], widths=0.5, showfliers=False, patch_artist=True,
                    boxprops=dict(facecolor=col, alpha=0.18, edgecolor=col),
                    medianprops=dict(color=col, lw=1.6),
                    whiskerprops=dict(color=col), capprops=dict(color=col))
        axA.scatter(i + rng.uniform(-0.17, 0.17, len(dsc)), dsc, s=11, color=col,
                    alpha=0.75, edgecolor="white", linewidth=0.3, zorder=3)
        axA.scatter([i], [dsc.mean()], marker="D", s=22, color="white", edgecolor="black",
                    linewidth=0.8, zorder=4)
    axA.set_xticks(range(len(data)))
    axA.set_xticklabels([f"{sc['label'].replace('→', '→' + chr(10))}\n($n$={len(dsc)})"
                         for sc, _, dsc in data], fontsize=7)
    axA.set_ylabel("DSC per case (%)")
    if args.ylim:
        axA.set_ylim(*args.ylim)
    axA.set_title("A", loc="left", fontweight="bold")
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=g)
               for g, c in COLORS.items() if any(sc["group"] == g for sc, _, _ in data)]
    handles.append(plt.Line2D([], [], marker="D", ls="", mfc="white", mec="black", label="mean"))
    axA.legend(handles=handles, frameon=False, fontsize=7, loc="lower left")

    # ------------------------------ Panel B
    bsc = [(sc, df) for sc, df, _ in data if sc["panelb"]]
    vals = []
    for k, (sc, df) in enumerate(bsc):
        p, r = df["Precision"].values, df["Recall"].values
        vals += list(p) + list(r)
        axB.scatter(r, p, s=18, color=B_COLORS[k % 4], marker=B_MARKERS[k % 4], alpha=0.8,
                    edgecolor="white", linewidth=0.3, label=f"{sc['label']} ($n$={len(df)})")
        print(f"  Panel B {sc['label']}: median precision={np.median(p):.3f}, "
              f"median recall={np.median(r):.3f}; recall>precision pada "
              f"{int((r > p).sum())}/{len(p)} kasus")
    if vals:
        lo = max(0.0, min(vals) - 0.05)
        hi = min(1.0, max(vals) + 0.03)
        axB.plot([lo, hi], [lo, hi], ls=":", color="gray", lw=0.9)
        axB.set_xlim(lo, hi)
        axB.set_ylim(lo, hi)
        axB.set_aspect("equal", adjustable="box")
        axB.text(hi - 0.01, lo + 0.01, "recall > precision", ha="right", va="bottom",
                 fontsize=6.5, color="gray")
        axB.text(lo + 0.01, lo + 0.55 * (hi - lo), "precision > recall", ha="left", va="center",
                 fontsize=6.5, color="gray")
    axB.set_xlabel("Recall")
    axB.set_ylabel("Precision")
    axB.set_title("B", loc="left", fontweight="bold")
    if bsc:
        axB.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2))

    for ext in ("png", "pdf"):
        out = f"{args.out_prefix}.{ext}"
        fig.savefig(out, dpi=args.dpi, bbox_inches="tight")
        print("tersimpan:", out)


if __name__ == "__main__":
    main()