"""
figure_3d_comparison.py
==========================
Figur 3D per kasus: Reference | PDDCA-trained | SegRap-trained | Union.
Permukaan prediksi diwarnai dengan SIGNED surface distance terhadap
reference (mm):
    merah  = permukaan prediksi menonjol KELUAR dari reference
    biru   = permukaan prediksi berada di DALAM reference
    putih  = tepat di reference
Skala warna dijepit di +/- --clim mm (default 2 mm).

Membutuhkan surface_analysis.py di folder yang sama.

Cara pakai:
  python figure_3d_comparison.py \
      --ref_dir wallner_egger_processed \
      --pred pddca=output_wallner_by_pddca segrap=output_wallner_by_segrap \
      --cases 1 10n --rater a --out_dir surface_analysis_out/figures
"""

import os
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm, colors
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy import ndimage as ndi
from skimage import measure

from surface_analysis import read_mask, compare, smooth_levelset

TITLES = {"reference": "Reference", "pddca": "PDDCA-trained",
          "segrap": "SegRap-trained", "union": "Union"}


def build_mesh(mask, sl, sgn, spacing_zyx, step, sigma_mm=1.0):
    sub = smooth_levelset(np.pad(mask[sl], 1), spacing_zyx, sigma_mm)
    verts, faces, _, _ = measure.marching_cubes(sub, level=0.0, step_size=step)
    verts = verts - 1
    scal = (ndi.map_coordinates(sgn, verts.T, order=1, mode="nearest")
            if sgn is not None else None)
    offs = np.array([s.start for s in sl])
    xyz = ((verts + offs)[:, ::-1]) * np.array(spacing_zyx[::-1])   # mm, urutan (x,y,z)
    return xyz, faces, scal


def face_colors(verts, faces, scal, cmap, norm, view_vec, flat_rgb=None):
    tri = verts[faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= (np.linalg.norm(n, axis=1, keepdims=True) + 1e-9)
    light = np.abs(n @ view_vec)                 # headlight dua sisi
    if scal is not None:
        rgba = cmap(norm(scal[faces].mean(axis=1)))
    else:
        rgba = np.tile(np.array(flat_rgb + (1.0,)), (len(faces), 1))
    rgba[:, :3] *= (0.5 + 0.5 * light)[:, None]
    return rgba


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref_dir", required=True)
    ap.add_argument("--pred", nargs="+", required=True)
    ap.add_argument("--union_of", nargs=2, default=None)
    ap.add_argument("--cases", nargs="+", required=True)
    ap.add_argument("--rater", default="a")
    ap.add_argument("--case_prefix", default="pat",
                    help="awalan nama kasus; Wallner-Egger: 'pat' (default). "
                         "Untuk PDDCA/SegRap di nnUNet_raw pakai '' dan beri id lengkap di --cases")
    ap.add_argument("--ref_pattern", default="{cid}_{rater}.nii.gz",
                    help="pola nama file reference; untuk labelsTr nnU-Net: '{cid}.nii.gz'")
    ap.add_argument("--pred_pattern", default="{cid}.nii.gz",
                    help="pola nama file prediksi di tiap folder --pred")
    ap.add_argument("--out_dir", default="surface_analysis_out/figures")
    ap.add_argument("--clim", type=float, default=2.0)
    ap.add_argument("--step", type=int, default=2, help="step_size marching cubes (naik = lebih cepat, lebih kasar)")
    ap.add_argument("--views", nargs="+", default=["anterior", "left"],
                    choices=["anterior", "left", "right", "superior", "inferior"])
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--zoom", type=float, default=1.4,
                    help="pembesaran objek di tiap panel (1.0 = ukuran lama; naik jika masih kecil, "
                         "turun jika objek terpotong atau menabrak panel sebelah)")
    ap.add_argument("--smooth_mm", type=float, default=1.0,
                    help="sigma penghalusan mesh (mm), hanya untuk tampilan")
    args = ap.parse_args()

    # (elev, azim) -- SESUAIKAN kalau orientasi array Anda berbeda (lihat catatan di langkah)
    VIEWS = {"anterior": (10, -90), "left": (10, 180), "right": (10, 0),
             "superior": (85, -90), "inferior": (-85, -90)}

    pred_dirs = dict(p.split("=", 1) for p in args.pred)
    names = list(pred_dirs)
    union_pair = args.union_of or (names[:2] if len(names) >= 2 else None)
    os.makedirs(args.out_dir, exist_ok=True)

    cmap = plt.get_cmap("RdBu_r")
    norm = colors.Normalize(vmin=-args.clim, vmax=args.clim)

    for pid in args.cases:
        cid = f"{args.case_prefix}{pid}"
        tag = f"_rater{args.rater}" if "{rater}" in args.ref_pattern else ""
        ref_img, ref = read_mask(os.path.join(
            args.ref_dir, args.ref_pattern.format(cid=cid, rater=args.rater)))
        spacing = ref_img.GetSpacing()[::-1]
        preds = {}
        for name, d in pred_dirs.items():
            _, preds[name] = read_mask(os.path.join(d, args.pred_pattern.format(cid=cid)),
                                       like=ref_img)
        if union_pair:
            preds["union"] = preds[union_pair[0]] | preds[union_pair[1]]

        panels = [("reference", ref, None)]
        for name, m in preds.items():
            res, extra = compare(m, ref, spacing, keep=True)
            if res is None:
                print(f"  SKIP {cid} [{name}] kosong")
                continue
            panels.append((name, m, (extra, res)))

        # satu sl bersama (union dari semua) supaya semua panel punya kerangka sama
        all_union = ref.copy()
        for _, m, _ in panels[1:]:
            all_union |= m
        from surface_analysis import crop_slices
        sl_all = crop_slices(all_union, all_union)

        ncol, nrow = len(panels), len(args.views)
        fig = plt.figure(figsize=(3.4 * ncol, 3.4 * nrow + 0.6))
        mesh_cache = {}
        lims = None
        for j, (name, m, info) in enumerate(panels):
            if info is None:
                v, f, s = build_mesh(ref, sl_all, None, spacing, args.step, args.smooth_mm)
            else:
                # sgn dihitung pada crop pasangan (pred, ref); hitung ulang pada sl_all
                from surface_analysis import surface
                rs = surface(ref[sl_all])
                dt = ndi.distance_transform_edt(~rs, sampling=spacing)
                dt_in = ndi.distance_transform_edt(ref[sl_all], sampling=spacing)
                h = 0.5 * min(spacing)
                sgn_all = ndi.gaussian_filter(
                    np.where(ref[sl_all], -(dt_in - h), dt - h), sigma=1.0)
                v, f, s = build_mesh(m, sl_all, sgn_all, spacing, args.step, args.smooth_mm)
            mesh_cache[name] = (v, f, s)
            lims = v if lims is None else np.vstack([lims, v])

        mn, mx = lims.min(0), lims.max(0)
        ctr, half = (mn + mx) / 2, (mx - mn).max() / 2

        for i, view in enumerate(args.views):
            elev, azim = VIEWS[view]
            el, az = np.radians(elev), np.radians(azim)
            view_vec = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
            for j, (name, m, info) in enumerate(panels):
                ax = fig.add_subplot(nrow, ncol, i * ncol + j + 1, projection="3d")
                v, f, s = mesh_cache[name]
                fc = face_colors(v, f, s, cmap, norm, view_vec, flat_rgb=(0.35, 0.72, 0.38))
                ax.add_collection3d(Poly3DCollection(v[f], facecolors=fc, linewidths=0))
                ax.set_xlim(ctr[0] - half, ctr[0] + half)
                ax.set_ylim(ctr[1] - half, ctr[1] + half)
                ax.set_zlim(ctr[2] - half, ctr[2] + half)
                ax.set_box_aspect((1, 1, 1), zoom=args.zoom)
                ax.view_init(elev=elev, azim=azim)
                ax.set_axis_off()
                if i == 0:
                    ttl = TITLES.get(name, name)
                    if info is not None:
                        r = info[1]
                        ttl += f"\nHD95 {r['HD95_mm']:.2f} mm | ASSD {r['ASSD_mm']:.2f} mm"
                    ax.set_title(ttl, fontsize=9)
                if j == 0:
                    ax.text2D(0.0, 0.5, view, transform=ax.transAxes, rotation=90,
                              va="center", ha="right", fontsize=9)

        fig.subplots_adjust(left=0.03, right=0.99, top=0.92, bottom=0.09, wspace=0.0, hspace=0.0)
        cax = fig.add_axes([0.35, 0.03, 0.3, 0.018])
        fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal",
                     label="signed surface distance to reference (mm)\n"
                           "blue = inside reference | red = outside reference")
        fig.suptitle(f"{cid} (reference rater {args.rater})" if tag else f"{cid} (reference)",
                     fontsize=11)
        out = os.path.join(args.out_dir, f"fig3d_{cid}{tag}.png")
        fig.savefig(out, dpi=args.dpi, bbox_inches="tight")
        plt.close(fig)
        print(f"tersimpan: {out}")


if __name__ == "__main__":
    main()