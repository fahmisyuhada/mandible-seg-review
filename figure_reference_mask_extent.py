"""
figure_reference_mask_extent.py
===============================
Figure 4: karakterisasi extent masker referensi.
  (A) irisan axial CT PDDCA representatif + kontur referensi + kontur hasil erosi
  (B) irisan axial CT SegRap representatif, skala fisik identik
  (C) kehilangan volume foreground (%) per kasus pada 1.3 / 1.6 / 1.9 mm

Semua angka dihitung langsung dari label (labelsTr) dengan prosedur di Methods:
  - label di-resample ke 0.75 mm in-plane, jarak antar irisan asli dipertahankan
    (nearest neighbour)
  - transformasi jarak Euclidean fisik; voxel foreground dengan jarak ke latar
    <= tau dihapus (dipertahankan bila jarak > tau)
  - kehilangan volume = 100 * (1 - volume_setelah / volume_awal)

Kasus representatif (A, B) = kasus dengan kehilangan volume pada tau pertama
paling dekat dengan median dataset itu; irisan = irisan axial dengan luas
masker terbesar. Kedua gambar dari pasien berbeda.

Skrip mencetak mean +/- SD per dataset dan tau, p Mann-Whitney, dan apakah
kedua distribusi tumpang tindih, lalu membandingkan dengan angka Tabel naskah
(EXPECTED di bawah). Ubah EXPECTED bila tabel Anda berbeda.

Contoh:
  python figure_reference_mask_extent.py \
      --pddca_dir nnUNet_raw/Dataset001_MandibleHealthy \
      --segrap_dir nnUNet_raw/Dataset002_MandibleSegRap \
      --out_prefix fig4_reference_extent
"""

import os
import glob
import argparse
import numpy as np
import pandas as pd
import SimpleITK as sitk
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from scipy.stats import mannwhitneyu

# nilai Tabel naskah (mean %) : tau -> (PDDCA, SegRap)
EXPECTED = {1.3: (27.9, 18.8), 1.6: (40.0, 26.2), 1.9: (46.9, 31.5)}
COL = {"PDDCA": "#0072B2", "SegRap": "#E69F00"}


def to_lps(img):
    return sitk.DICOMOrient(img, "LPS")


def resample(img, inplane, label):
    sp = img.GetSpacing()
    new_sp = (inplane, inplane, sp[2])
    size = [int(round(s * o / n)) for s, o, n in zip(img.GetSize(), sp, new_sp)]
    rs = sitk.ResampleImageFilter()
    rs.SetOutputSpacing(new_sp)
    rs.SetSize(size)
    rs.SetOutputDirection(img.GetDirection())
    rs.SetOutputOrigin(img.GetOrigin())
    rs.SetInterpolator(sitk.sitkNearestNeighbor if label else sitk.sitkLinear)
    rs.SetDefaultPixelValue(0 if label else -1000)
    return rs.Execute(img)


def load_mask(path, inplane):
    img = resample(to_lps(sitk.ReadImage(path)), inplane, label=True)
    sp = img.GetSpacing()[::-1]                         # (z, y, x)
    return sitk.GetArrayFromImage(img) > 0, sp, img


def erode(mask, spacing_zyx, tau):
    """Kembalikan mask setelah menghapus voxel dengan jarak ke latar <= tau (3D)."""
    idx = np.where(mask)
    lo = [max(0, i.min() - 2) for i in idx]
    hi = [min(s, i.max() + 3) for i, s in zip(idx, mask.shape)]
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    sub = np.pad(mask[sl], 1)                           # latar di tepi crop
    d = ndi.distance_transform_edt(sub, sampling=spacing_zyx)[1:-1, 1:-1, 1:-1]
    out = np.zeros_like(mask)
    out[sl] = d > tau
    return out


def collect(label_dir, name, taus, inplane):
    rows = []
    paths = sorted(glob.glob(os.path.join(label_dir, "labelsTr", "*.nii.gz")))
    print(f"{name}: {len(paths)} label")
    for k, p in enumerate(paths, 1):
        m, sp, _ = load_mask(p, inplane)
        vol = m.sum()
        if vol == 0:
            continue
        cid = os.path.basename(p).replace(".nii.gz", "")
        for t in taus:
            rows.append({"dataset": name, "case": cid, "tau_mm": t,
                         "pct_loss": 100 * (1 - erode(m, sp, t).sum() / vol)})
        if k % 20 == 0:
            print(f"  {k}/{len(paths)}")
    return rows


def crop2d(a, cy, cx, hy, hx, pad):
    out = np.full((2 * hy, 2 * hx), pad, dtype=a.dtype)
    y0, x0 = cy - hy, cx - hx
    ys, xs = max(0, y0), max(0, x0)
    ye, xe = min(a.shape[0], y0 + 2 * hy), min(a.shape[1], x0 + 2 * hx)
    out[ys - y0:ye - y0, xs - x0:xe - x0] = a[ys:ye, xs:xe]
    return out


def make_view(label_dir, cid, tau, inplane, fov):
    lab_path = os.path.join(label_dir, "labelsTr", f"{cid}.nii.gz")
    ct_path = os.path.join(label_dir, "imagesTr", f"{cid}_0000.nii.gz")
    m, sp, _ = load_mask(lab_path, inplane)
    ct = sitk.GetArrayFromImage(resample(to_lps(sitk.ReadImage(ct_path)), inplane, label=False))
    if ct.shape != m.shape:
        raise RuntimeError(f"{cid}: bentuk CT {ct.shape} != label {m.shape}")
    er = erode(m, sp, tau)
    z = int(np.argmax(m.sum(axis=(1, 2))))
    cy, cx = [int(round(v)) for v in ndi.center_of_mass(m[z])]
    hy, hx = int(fov[1] / 2 / inplane), int(fov[0] / 2 / inplane)
    return (crop2d(ct[z].astype(np.float32), cy, cx, hy, hx, -1000.0),
            crop2d(m[z].astype(np.uint8), cy, cx, hy, hx, 0),
            crop2d(er[z].astype(np.uint8), cy, cx, hy, hx, 0))


def draw_view(ax, ct, ref, ero, inplane, title, wl, ww, scale_mm=20):
    h, w = ct.shape
    ax.imshow(ct, cmap="gray", vmin=wl - ww / 2, vmax=wl + ww / 2, origin="upper",
              extent=[0, w * inplane, h * inplane, 0])
    X, Y = np.meshgrid((np.arange(w) + 0.5) * inplane, (np.arange(h) + 0.5) * inplane)
    ax.contour(X, Y, ref, levels=[0.5], colors="#00E5FF", linewidths=1.0)
    ax.contour(X, Y, ero, levels=[0.5], colors="#FFEB3B", linewidths=1.0, linestyles="--")
    x0, y0 = 0.06 * w * inplane, 0.94 * h * inplane
    ax.plot([x0, x0 + scale_mm], [y0, y0], color="white", lw=2)
    ax.text(x0 + scale_mm / 2, y0 - 2.0, f"{scale_mm} mm", color="white", ha="center",
            va="bottom", fontsize=6.5)
    ax.set_title(title, fontsize=8)
    ax.axis("off")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pddca_dir", required=True)
    ap.add_argument("--segrap_dir", required=True)
    ap.add_argument("--taus", nargs="+", type=float, default=[1.3, 1.6, 1.9])
    ap.add_argument("--inplane", type=float, default=0.75)
    ap.add_argument("--fov_mm", nargs=2, type=float, default=[130, 100],
                    help="lebar x tinggi bidang pandang panel A/B (mm)")
    ap.add_argument("--wl", type=float, default=500)
    ap.add_argument("--ww", type=float, default=1800)
    ap.add_argument("--out_prefix", default="fig4_reference_extent")
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args()

    rows = collect(args.pddca_dir, "PDDCA", args.taus, args.inplane)
    rows += collect(args.segrap_dir, "SegRap", args.taus, args.inplane)
    df = pd.DataFrame(rows)
    df.to_csv(f"{args.out_prefix}_per_case.csv", index=False)

    print("\nRINGKASAN (kehilangan volume, %):")
    for t in args.taus:
        a = df[(df.dataset == "PDDCA") & (df.tau_mm == t)].pct_loss.values
        b = df[(df.dataset == "SegRap") & (df.tau_mm == t)].pct_loss.values
        p = mannwhitneyu(a, b, alternative="two-sided").pvalue
        overlap = "TIDAK tumpang tindih" if a.min() > b.max() or b.min() > a.max() else "tumpang tindih"
        line = (f"  tau={t}: PDDCA {a.mean():.1f}±{a.std(ddof=1):.1f} (n={len(a)}) | "
                f"SegRap {b.mean():.1f}±{b.std(ddof=1):.1f} (n={len(b)}) | p={p:.2e} | {overlap}")
        if t in EXPECTED:
            ea, eb = EXPECTED[t]
            line += f" | selisih dari tabel: {a.mean() - ea:+.1f} / {b.mean() - eb:+.1f}"
        print(line)

    # kasus representatif pada tau pertama
    t0 = args.taus[0]
    picks = {}
    for name in ("PDDCA", "SegRap"):
        d = df[(df.dataset == name) & (df.tau_mm == t0)]
        med = d.pct_loss.median()
        r = d.iloc[(d.pct_loss - med).abs().argmin()]
        picks[name] = (r.case, r.pct_loss)
        print(f"representatif {name}: {r.case} (hilang {r.pct_loss:.1f}% pada {t0} mm; median {med:.1f}%)")

    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(8.4, 3.5))
    # kolom: A | jarak | B | jarak lebih lebar | C
    gs = fig.add_gridspec(1, 5, width_ratios=[1.0, 0.12, 1.0, 0.32, 1.35], wspace=0.0,
                          left=0.02, right=0.99, top=0.82, bottom=0.17)
    dirs = {"PDDCA": args.pddca_dir, "SegRap": args.segrap_dir}
    panel_axes = []
    for k, name in enumerate(("PDDCA", "SegRap")):
        ax = fig.add_subplot(gs[2 * k])
        ax.set_anchor("N")                     # sisi atas gambar sejajar dengan panel C
        panel_axes.append(ax)
        cid, loss = picks[name]
        ct, ref, ero = make_view(dirs[name], cid, t0, args.inplane, args.fov_mm)
        draw_view(ax, ct, ref, ero, args.inplane, f"{name}\n{loss:.1f}% lost at {t0} mm",
                  args.wl, args.ww)
        if k == 0:
            ax.plot([], [], color="#00E5FF", lw=1.2, label="reference")
            ax.plot([], [], color="#FFEB3B", lw=1.2, ls="--", label=f"eroded ({t0} mm)")
            ax.legend(loc="lower right", fontsize=6, frameon=True, facecolor="black",
                      labelcolor="white", framealpha=0.55, borderpad=0.3)

    axC = fig.add_subplot(gs[4])
    panel_axes.append(axC)
    rng = np.random.default_rng(0)
    for j, t in enumerate(args.taus):
        for o, name in enumerate(("PDDCA", "SegRap")):
            v = df[(df.dataset == name) & (df.tau_mm == t)].pct_loss.values
            pos = j * 3 + o
            axC.boxplot([v], positions=[pos], widths=0.7, showfliers=False, patch_artist=True,
                        boxprops=dict(facecolor=COL[name], alpha=0.2, edgecolor=COL[name]),
                        medianprops=dict(color=COL[name], lw=1.5),
                        whiskerprops=dict(color=COL[name]), capprops=dict(color=COL[name]))
            axC.scatter(pos + rng.uniform(-0.22, 0.22, len(v)), v, s=7, color=COL[name],
                        alpha=0.65, edgecolor="none", zorder=3)
    axC.set_xticks([j * 3 + 0.5 for j in range(len(args.taus))])
    axC.set_xticklabels([f"{t:g}" for t in args.taus])
    axC.set_xlabel("Erosion distance (mm)")
    axC.set_ylabel("Foreground volume lost (%)")
    n = {nm: int((df[(df.dataset == nm) & (df.tau_mm == args.taus[0])]).shape[0]) for nm in COL}
    axC.legend(handles=[plt.Line2D([], [], marker="o", ls="", color=COL[nm],
                                   label=f"{nm} ($n$={n[nm]})") for nm in COL],
               frameon=False, fontsize=7, loc="upper left")

    # label panel pada satu garis horizontal (y sama), rata dengan sisi kiri tiap panel
    for letter, ax in zip("ABC", panel_axes):
        x0 = ax.get_position().x0
        fig.text(x0, 0.965, letter, fontsize=11, fontweight="bold", ha="left", va="top")

    for ext in ("png", "pdf"):
        out = f"{args.out_prefix}.{ext}"
        fig.savefig(out, dpi=args.dpi, bbox_inches="tight")
        print("tersimpan:", out)
    print(f"tersimpan: {args.out_prefix}_per_case.csv")


if __name__ == "__main__":
    main()