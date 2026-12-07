"""
figure_ct_annotation_matrix.py
================================
Figure 2: matriks CT + anotasi referensi.
  Baris  : satu pasien per dataset (mis. PDDCA / SegRap2023 / Wallner-Egger)
  Kolom  : axial | coronal | sagittal (CT + overlay mask referensi) | 3D reference

Semua volume direorientasi ke LPS (sitk.DICOMOrient) sebelum diiris, sehingga
tampilan konsisten antar dataset:
  axial   : anterior di atas, kiri pasien di sisi kanan gambar (konvensi radiologi)
  coronal : superior di atas, kiri pasien di sisi kanan gambar
  sagittal: superior di atas, anterior di sisi kiri gambar

Tiap baris diberikan lewat --row (ulangi sesuai jumlah baris):
  --row "Label|path_ct|path_mask"
  --row "Label|path_ct|path_mask|ax=0.4,cor=0.5,sag=0.8"     (opsional: posisi irisan)
Posisi irisan opsional berupa PECAHAN rentang mask pada sumbu tsb (0 = tepi bawah/
belakang/kanan mask, 1 = tepi seberang). Tanpa itu:
  axial   = irisan dengan luas mask terbesar
  coronal = irisan di centroid mask pada sumbu anterior-posterior
  sagittal= irisan di centroid salah satu sisi mandibula (--side)
Indeks irisan yang terpilih dicetak di layar.

Cara pakai (contoh):
  python figure_ct_annotation_matrix.py \
    --row "PDDCA|nnUNet_raw/Dataset003_MandibleCombined/imagesTr/pddca_0522c0003_0000.nii.gz|nnUNet_raw/Dataset003_MandibleCombined/labelsTr/pddca_0522c0003.nii.gz" \
    --row "SegRap2023|nnUNet_raw/Dataset003_MandibleCombined/imagesTr/segrap_0009_0000.nii.gz|nnUNet_raw/Dataset003_MandibleCombined/labelsTr/segrap_0009.nii.gz" \
    --row "Wallner\\u2013Egger (external, rater A)|PATH/pat1_0000.nii.gz|wallner_egger_processed/pat1_a.nii.gz" \
    --out_prefix fig2_ct_annotation_matrix
"""

import argparse
import numpy as np
import SimpleITK as sitk
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy import ndimage as ndi
from skimage import measure

FILL = (0.20, 0.62, 0.25)          # warna isi overlay 2D
LINE = "#66FF33"                   # warna kontur overlay 2D
SURF = (0.35, 0.72, 0.38)          # warna permukaan 3D (sama dengan figur 3D sebelumnya)
HALO = [pe.withStroke(linewidth=2.2, foreground="black")]


# --------------------------------------------------------------------------
# I/O
# --------------------------------------------------------------------------
def same_grid(a, b):
    return (a.GetSize() == b.GetSize()
            and np.allclose(a.GetSpacing(), b.GetSpacing(), atol=1e-4)
            and np.allclose(a.GetOrigin(), b.GetOrigin(), atol=1e-3)
            and np.allclose(a.GetDirection(), b.GetDirection(), atol=1e-4))


def to_lps(img):
    out = sitk.DICOMOrient(img, "LPS")
    d = np.array(out.GetDirection()).reshape(3, 3)
    if not np.allclose(d, np.eye(3), atol=1e-3):
        print("  PERINGATAN: arah setelah reorientasi bukan identitas:", d.round(3).tolist())
    return out


def load_pair(ct_path, mask_path):
    ct = sitk.ReadImage(ct_path)
    m = sitk.ReadImage(mask_path)
    vals = np.unique(sitk.GetArrayFromImage(m))
    if len(vals) > 2:
        print(f"  PERINGATAN: mask punya {len(vals)} nilai {vals[:6].tolist()}; "
              f"semua nilai > 0 dianggap mandibula")
    if not same_grid(ct, m):
        print("  [resample] mask -> grid CT (nearest-neighbour)")
        m = sitk.Resample(m, ct, sitk.Transform(), sitk.sitkNearestNeighbor, 0, m.GetPixelID())
    ct, m = to_lps(ct), to_lps(m)
    arr = sitk.GetArrayFromImage(ct).astype(np.float32)       # [z, y, x]
    msk = sitk.GetArrayFromImage(m) > 0
    return arr, msk, ct.GetSpacing()[::-1]                     # spacing (z, y, x)


def crop(arr, msk, spacing, margin_mm):
    idx = np.argwhere(msk)
    if len(idx) == 0:
        raise SystemExit("mask kosong")
    mg = np.ceil(margin_mm / np.array(spacing)).astype(int)
    lo = np.maximum(idx.min(0) - mg, 0)
    hi = np.minimum(idx.max(0) + 1 + mg, np.array(msk.shape))
    sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
    return arr[sl], msk[sl]


def parse_fracs(s):
    d = {}
    if s:
        for kv in s.split(","):
            k, v = kv.split("=")
            d[k.strip()] = float(v)
    return d


def choose_slices(msk, fr, side):
    idx = np.argwhere(msk)
    lo, hi = idx.min(0), idx.max(0)

    def by_frac(key, axis, auto):
        if key in fr:
            return int(round(lo[axis] + fr[key] * (hi[axis] - lo[axis])))
        return auto

    z_auto = int(np.argmax(msk.sum(axis=(1, 2))))
    y_auto = int(round(idx[:, 1].mean()))
    xs = idx[:, 2]
    mid = xs.mean()
    half = xs[xs > mid] if side == "left" else xs[xs < mid]   # x naik ke kiri pasien (LPS)
    x_auto = int(round(half.mean())) if len(half) else int(round(mid))
    return by_frac("ax", 0, z_auto), by_frac("cor", 1, y_auto), by_frac("sag", 2, x_auto)


# --------------------------------------------------------------------------
# panel 2D
# --------------------------------------------------------------------------
def window(a, wl, ww):
    lo = wl - ww / 2.0
    return np.clip((a - lo) / ww, 0, 1)


def panel_2d(ax, ct2d, m2d, origin, aspect, sp_h_mm, markers, scale_mm):
    nr, nc = ct2d.shape
    ax.imshow(ct2d, cmap="gray", vmin=0, vmax=1, origin=origin, aspect=aspect,
              interpolation="bilinear")
    ov = np.zeros(m2d.shape + (4,), dtype=np.float32)
    ov[m2d] = (FILL[0], FILL[1], FILL[2], 0.35)
    ax.imshow(ov, origin=origin, aspect=aspect, interpolation="nearest")
    if m2d.any():
        ax.contour(m2d.astype(float), levels=[0.5], colors=[LINE], linewidths=0.9)
    ax.set_xlim(-0.5, nc - 0.5)
    ax.set_ylim((nr - 0.5, -0.5) if origin == "upper" else (-0.5, nr - 0.5))
    ax.set_axis_off()

    if markers:
        top, bottom, left, right = markers
        kw = dict(transform=ax.transAxes, color="white", fontsize=8, fontweight="bold",
                  path_effects=HALO)
        ax.text(0.5, 0.98, top, ha="center", va="top", **kw)
        ax.text(0.5, 0.02, bottom, ha="center", va="bottom", **kw)
        ax.text(0.02, 0.5, left, ha="left", va="center", **kw)
        ax.text(0.98, 0.5, right, ha="right", va="center", **kw)

    if scale_mm > 0:
        L = scale_mm / sp_h_mm
        x0 = 0.05 * nc
        yb = 0.93 * nr if origin == "upper" else 0.07 * nr
        ax.plot([x0, x0 + L], [yb, yb], color="white", lw=2.0, solid_capstyle="butt",
                path_effects=HALO)
        ax.text(x0 + L / 2, yb, f"{scale_mm:g} mm", color="white", fontsize=7,
                ha="center", va="bottom", path_effects=HALO)


# --------------------------------------------------------------------------
# panel 3D
# --------------------------------------------------------------------------
def smooth_levelset(mask_pad, spacing, sigma_mm):
    d_out = ndi.distance_transform_edt(~mask_pad, sampling=spacing)
    d_in = ndi.distance_transform_edt(mask_pad, sampling=spacing)
    ls = (d_in - d_out).astype(np.float32)
    sig = [max(sigma_mm / s, 0.8) for s in spacing]
    return ndi.gaussian_filter(ls, sig)


def build_mesh(msk, spacing, sigma_mm):
    pad = 2
    ls = smooth_levelset(np.pad(msk, pad), spacing, sigma_mm)
    verts, faces, _, _ = measure.marching_cubes(ls, level=0.0)
    verts = (verts - pad)[:, ::-1] * np.array(spacing[::-1])   # mm, urutan (x, y, z)
    return verts, faces


def panel_3d(ax, msk, spacing, sigma_mm, zoom, elev=12, azim=-70):
    v, f = build_mesh(msk, spacing, sigma_mm)
    el, az = np.radians(elev), np.radians(azim)
    view = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    tri = v[f]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= (np.linalg.norm(n, axis=1, keepdims=True) + 1e-9)
    light = np.abs(n @ view)
    rgba = np.tile(np.array(SURF + (1.0,)), (len(f), 1))
    rgba[:, :3] *= (0.45 + 0.55 * light)[:, None]
    ax.add_collection3d(Poly3DCollection(tri, facecolors=rgba, linewidths=0))
    mn, mx = v.min(0), v.max(0)
    c, h = (mn + mx) / 2, (mx - mn).max() / 2
    ax.set_xlim(c[0] - h, c[0] + h)
    ax.set_ylim(c[1] - h, c[1] + h)
    ax.set_zlim(c[2] - h, c[2] + h)
    ax.set_box_aspect((1, 1, 1), zoom=zoom)
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--row", action="append", required=True,
                    help='"Label|path_ct|path_mask[|ax=..,cor=..,sag=..]"; ulangi per baris')
    ap.add_argument("--out_prefix", default="fig_ct_annotation_matrix")
    ap.add_argument("--wl", type=float, default=500, help="window level tampilan CT")
    ap.add_argument("--ww", type=float, default=1800, help="window width tampilan CT")
    ap.add_argument("--margin_mm", type=float, default=15)
    ap.add_argument("--smooth_mm", type=float, default=1.0, help="penghalusan mesh 3D (hanya tampilan)")
    ap.add_argument("--zoom", type=float, default=1.25, help="pembesaran panel 3D")
    ap.add_argument("--scale_mm", type=float, default=20, help="panjang scale bar; 0 = tanpa")
    ap.add_argument("--side", choices=["left", "right"], default="left",
                    help="sisi mandibula untuk irisan sagittal otomatis")
    ap.add_argument("--no_markers", action="store_true", help="tanpa huruf orientasi (A/P/R/L/S/I)")
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args()

    rows = []
    for spec in args.row:
        parts = spec.split("|")
        if len(parts) not in (3, 4):
            raise SystemExit(f'format --row salah: "{spec}"  (Label|ct|mask[|ax=..,cor=..,sag=..])')
        rows.append((parts[0].replace("\\n", "\n"), parts[1], parts[2],
                     parse_fracs(parts[3]) if len(parts) == 4 else {}))

    nrow, ncol = len(rows), 4
    fig = plt.figure(figsize=(3.1 * ncol + 0.5, 3.1 * nrow + 0.8))
    gs = fig.add_gridspec(nrow, ncol, left=0.07, right=0.995, top=0.93, bottom=0.07,
                          wspace=0.02, hspace=0.04)
    titles = ["Axial", "Coronal", "Sagittal", "3D reference"]
    axes_grid = []

    for i, (label, ct_path, mask_path, fr) in enumerate(rows):
        print(f"[{label.splitlines()[0]}] {ct_path}")
        arr, msk, sp = load_pair(ct_path, mask_path)
        arr, msk = crop(arr, msk, sp, args.margin_mm)
        z, y, x = choose_slices(msk, fr, args.side)
        print(f"  spacing (z,y,x) mm = {tuple(round(s, 3) for s in sp)}; "
              f"irisan terpilih (koordinat crop): axial z={z}, coronal y={y}, sagittal x={x}")
        img = window(arr, args.wl, args.ww)
        sz, sy, sx = sp
        mk = None if args.no_markers else {
            "ax": ("A", "P", "R", "L"), "cor": ("S", "I", "R", "L"), "sag": ("S", "I", "A", "P")}

        axs = []
        ax = fig.add_subplot(gs[i, 0])
        panel_2d(ax, img[z], msk[z], "upper", sy / sx, sx, mk and mk["ax"], args.scale_mm)
        axs.append(ax)
        ax = fig.add_subplot(gs[i, 1])
        panel_2d(ax, img[:, y, :], msk[:, y, :], "lower", sz / sx, sx, mk and mk["cor"], args.scale_mm)
        axs.append(ax)
        ax = fig.add_subplot(gs[i, 2])
        panel_2d(ax, img[:, :, x], msk[:, :, x], "lower", sz / sy, sy, mk and mk["sag"], args.scale_mm)
        axs.append(ax)
        ax = fig.add_subplot(gs[i, 3], projection="3d")
        panel_3d(ax, msk, sp, args.smooth_mm, args.zoom)
        axs.append(ax)
        axes_grid.append(axs)

    for j, t in enumerate(titles):
        axes_grid[0][j].set_title(t, fontsize=11)
    for i, (label, _, _, _) in enumerate(rows):
        pos = axes_grid[i][0].get_position()
        fig.text(0.015, (pos.y0 + pos.y1) / 2, label, rotation=90, ha="center", va="center",
                 fontsize=10)

    fig.legend(handles=[Patch(facecolor=FILL, edgecolor=LINE, alpha=0.6,
                              label="Reference mandible mask")],
               loc="lower center", frameon=False, fontsize=9)

    for ext in ("png", "pdf"):
        out = f"{args.out_prefix}.{ext}"
        fig.savefig(out, dpi=args.dpi, bbox_inches="tight")
        print("tersimpan:", out)


if __name__ == "__main__":
    main()