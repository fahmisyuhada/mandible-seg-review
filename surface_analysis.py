"""
surface_analysis.py
=====================
Analisis jarak permukaan tambahan untuk Wallner-Egger:

  1. Symmetric surface distance (ASSD) dan HD95, dalam mm
  2. Signed surface distance (positif = permukaan prediksi di LUAR reference,
     negatif = di DALAM reference)
  3. Persentase permukaan dalam toleransi 0.5 / 1 / 2 mm
  4. (opsional) ekspor mesh VTK berwarna signed distance untuk 3D Slicer

Model yang dibandingkan: tiap folder prediksi yang diberikan (mis. pddca,
segrap) + UNION (OR) dari dua model pertama.

Definisi (sama dengan medpy.metric.binary.hd95 / assd, supaya angkanya
bisa dicocokkan dengan tabel yang sudah ada):
  - permukaan = voxel mask yang hilang setelah erosi (konektivitas 6)
  - d(P->R) = jarak tiap voxel permukaan prediksi ke voxel permukaan reference
  - HD95    = persentil ke-95 dari gabungan d(P->R) dan d(R->P)
  - ASSD    = rata-rata dari (mean d(P->R), mean d(R->P))

Cara pakai (jalankan dari folder MANDIBULA):
  python surface_analysis.py \
      --ref_dir wallner_egger_processed \
      --pred pddca=output_wallner_by_pddca segrap=output_wallner_by_segrap \
      --out_dir surface_analysis_out \
      --export_meshes
"""

import os
import argparse
import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy import ndimage as ndi

TOLS = (0.5, 1.0, 2.0)
STRUCT = ndi.generate_binary_structure(3, 1)


# --------------------------------------------------------------------------
# I/O
# --------------------------------------------------------------------------
def same_grid(a, b):
    return (a.GetSize() == b.GetSize()
            and np.allclose(a.GetSpacing(), b.GetSpacing(), atol=1e-4)
            and np.allclose(a.GetOrigin(), b.GetOrigin(), atol=1e-3)
            and np.allclose(a.GetDirection(), b.GetDirection(), atol=1e-4))


def read_mask(path, like=None):
    img = sitk.ReadImage(path)
    if like is not None and not same_grid(img, like):
        print(f"  [resample] {os.path.basename(path)}: grid berbeda dari reference, "
              f"resample nearest-neighbour")
        img = sitk.Resample(img, like, sitk.Transform(), sitk.sitkNearestNeighbor,
                            0, img.GetPixelID())
    return img, sitk.GetArrayFromImage(img) > 0


# --------------------------------------------------------------------------
# Inti metrik
# --------------------------------------------------------------------------
def surface(mask):
    return mask & ~ndi.binary_erosion(mask, structure=STRUCT, border_value=0)


def crop_slices(a, b, margin=2):
    idx = np.argwhere(a | b)
    lo = np.maximum(idx.min(0) - margin, 0)
    hi = np.minimum(idx.max(0) + margin + 1, a.shape)
    return tuple(slice(int(l), int(h)) for l, h in zip(lo, hi))


def compare(pred, ref, spacing, keep=False):
    """spacing dalam urutan array (z, y, x), satuan mm.
    Mengembalikan (dict metrik, extra). extra berisi sl & sgn kalau keep=True."""
    if not pred.any() or not ref.any():
        return None, None

    sl = crop_slices(pred, ref)
    p, r = pred[sl], ref[sl]
    ps, rs = surface(p), surface(r)

    dt_to_ref = ndi.distance_transform_edt(~rs, sampling=spacing)
    dt_to_pred = ndi.distance_transform_edt(~ps, sampling=spacing)

    d_pr = dt_to_ref[ps]      # permukaan prediksi -> permukaan reference
    d_rp = dt_to_pred[rs]     # permukaan reference -> permukaan prediksi
    pooled = np.concatenate([d_pr, d_rp])

    # signed: negatif jika titik berada di dalam reference (dipakai untuk METRIK)
    sgn = np.where(r, -dt_to_ref, dt_to_ref)
    sd = sgn[ps]

    # medan khusus VISUALISASI: jarak bertanda sub-voxel yang dihaluskan,
    # supaya warna mesh tidak berbintik di batas reference
    h = 0.5 * min(spacing)
    dt_in = ndi.distance_transform_edt(r, sampling=spacing)
    sgn_vis = ndi.gaussian_filter(np.where(r, -(dt_in - h), dt_to_ref - h), sigma=1.0)

    out = {
        "HD95_mm": float(np.percentile(pooled, 95)),
        "HD_mm": float(pooled.max()),
        "ASSD_mm": float(0.5 * (d_pr.mean() + d_rp.mean())),
        "HD95_pred_to_ref_mm": float(np.percentile(d_pr, 95)),
        "HD95_ref_to_pred_mm": float(np.percentile(d_rp, 95)),
        "signed_mean_mm": float(sd.mean()),
    }
    for t in TOLS:
        out[f"pred_surf_within_{t}mm_pct"] = float((d_pr <= t).mean() * 100)
        out[f"ref_surf_within_{t}mm_pct"] = float((d_rp <= t).mean() * 100)
        out[f"surf_dice_{t}mm_pct"] = float(
            ((d_pr <= t).sum() + (d_rp <= t).sum()) / (len(d_pr) + len(d_rp)) * 100)
        out[f"outward_gt_{t}mm_pct"] = float((sd > t).mean() * 100)
        out[f"inward_gt_{t}mm_pct"] = float((sd < -t).mean() * 100)

    extra = {"sl": sl, "sgn": sgn_vis} if keep else None
    return out, extra


# --------------------------------------------------------------------------
# Mesh untuk 3D Slicer
# --------------------------------------------------------------------------
def smooth_levelset(mask_pad, spacing, sigma_mm=1.0):
    """Level-set bertanda (positif = di dalam) dari mask biner, dihaluskan.
    Memakai jarak bertanda (bukan mask biner) sehingga berundak antar-slice
    ikut ter-interpolasi, juga ketika spacing z jauh lebih besar dari x/y.
    sigma dalam mm, dikonversi per sumbu; minimal 0.8 voxel per sumbu."""
    d_out = ndi.distance_transform_edt(~mask_pad, sampling=spacing)
    d_in = ndi.distance_transform_edt(mask_pad, sampling=spacing)
    ls = (d_in - d_out).astype(np.float32)
    sig = [max(sigma_mm / s, 0.8) for s in spacing]
    return ndi.gaussian_filter(ls, sig)


def mesh_world(mask, sl, sgn, img, coord="lps", sigma_mm=1.0):
    from skimage import measure
    sub = smooth_levelset(np.pad(mask[sl], 1), img.GetSpacing()[::-1], sigma_mm)
    verts, faces, _, _ = measure.marching_cubes(sub, level=0.0)
    verts = verts - 1                                   # buang padding
    scal = (ndi.map_coordinates(sgn, verts.T, order=1, mode="nearest")
            if sgn is not None else np.zeros(len(verts)))
    offs = np.array([s.start for s in sl])
    idx_xyz = (verts + offs)[:, ::-1]                   # (z,y,x) -> (x,y,z)
    sp = np.array(img.GetSpacing())
    org = np.array(img.GetOrigin())
    D = np.array(img.GetDirection()).reshape(3, 3)
    phys = org + (idx_xyz * sp) @ D.T                   # koordinat LPS
    if coord == "ras":
        phys = phys * np.array([-1.0, -1.0, 1.0])
    return phys, faces, scal


def write_vtk(path, verts, faces, scal):
    with open(path, "w") as f:
        f.write("# vtk DataFile Version 3.0\nsurface\nASCII\nDATASET POLYDATA\n")
        f.write(f"POINTS {len(verts)} float\n")
        np.savetxt(f, verts, fmt="%.4f")
        f.write(f"POLYGONS {len(faces)} {4 * len(faces)}\n")
        np.savetxt(f, np.hstack([np.full((len(faces), 1), 3), faces]), fmt="%d")
        f.write(f"POINT_DATA {len(verts)}\nSCALARS signed_distance_mm float 1\n"
                f"LOOKUP_TABLE default\n")
        np.savetxt(f, scal, fmt="%.4f")


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref_dir", required=True,
                    help="folder reference; file: pat{id}_{rater}.nii.gz")
    ap.add_argument("--pred", nargs="+", required=True,
                    help="pasangan nama=folder, mis. pddca=output_wallner_by_pddca "
                         "segrap=output_wallner_by_segrap; file: pat{id}.nii.gz")
    ap.add_argument("--union_of", nargs=2, default=None,
                    help="dua nama model untuk dibuat union; default = dua model pertama")
    ap.add_argument("--cases", nargs="+",
                    default=["1", "2", "3", "4", "5", "6", "7", "8", "9n", "10n"])
    ap.add_argument("--raters", nargs="+", default=["a", "b"])
    ap.add_argument("--out_dir", default="surface_analysis_out")
    ap.add_argument("--export_meshes", action="store_true")
    ap.add_argument("--mesh_rater", default="a")
    ap.add_argument("--coord", choices=["lps", "ras"], default="lps")
    ap.add_argument("--smooth_mm", type=float, default=1.0,
                    help="sigma penghalusan mesh (mm), hanya untuk tampilan; 0.8 voxel minimum per sumbu")
    args = ap.parse_args()

    pred_dirs = dict(p.split("=", 1) for p in args.pred)
    names = list(pred_dirs)
    union_pair = args.union_of or (names[:2] if len(names) >= 2 else None)

    os.makedirs(args.out_dir, exist_ok=True)
    mesh_dir = os.path.join(args.out_dir, "meshes")
    if args.export_meshes:
        os.makedirs(mesh_dir, exist_ok=True)

    rows = []
    for pid in args.cases:
        cid = f"pat{pid}"
        for rater in args.raters:
            ref_img, ref = read_mask(os.path.join(args.ref_dir, f"{cid}_{rater}.nii.gz"))
            spacing = ref_img.GetSpacing()[::-1]

            preds = {}
            for name, d in pred_dirs.items():
                _, preds[name] = read_mask(os.path.join(d, f"{cid}.nii.gz"), like=ref_img)
            if union_pair:
                preds["union"] = preds[union_pair[0]] | preds[union_pair[1]]

            want_mesh = args.export_meshes and rater == args.mesh_rater
            ref_written = False
            for name, m in preds.items():
                res, extra = compare(m, ref, spacing, keep=want_mesh)
                if res is None:
                    print(f"  SKIP {cid} rater {rater} [{name}]: mask kosong")
                    continue
                res.update({"model": name, "pat_id": pid, "rater": rater})
                rows.append(res)

                if want_mesh:
                    v, f, s = mesh_world(m, extra["sl"], extra["sgn"], ref_img, args.coord,
                                         args.smooth_mm)
                    write_vtk(os.path.join(mesh_dir, f"{cid}_rater{rater}_{name}.vtk"), v, f, s)
                    if not ref_written:
                        v, f, s = mesh_world(ref, extra["sl"], None, ref_img, args.coord,
                                             args.smooth_mm)
                        write_vtk(os.path.join(mesh_dir, f"{cid}_rater{rater}_reference.vtk"),
                                  v, f, s)
                        ref_written = True
            print(f"selesai {cid} rater {rater}")

    df = pd.DataFrame(rows)
    per_case = os.path.join(args.out_dir, "surface_metrics_per_case.csv")
    df.to_csv(per_case, index=False)

    metric_cols = [c for c in df.columns if c not in ("model", "pat_id", "rater")]
    summ = df.groupby("model")[metric_cols].agg(["mean", "std"])
    summ.to_csv(os.path.join(args.out_dir, "surface_metrics_summary.csv"))

    print("\n" + "=" * 78)
    print(f"RINGKASAN (mean ± SD atas {df.groupby('model').size().iloc[0]} pasangan kasus-rater)")
    print("=" * 78)
    show = ["ASSD_mm", "HD95_mm", "signed_mean_mm",
            "pred_surf_within_0.5mm_pct", "pred_surf_within_1.0mm_pct", "pred_surf_within_2.0mm_pct",
            "surf_dice_0.5mm_pct", "surf_dice_1.0mm_pct", "surf_dice_2.0mm_pct"]
    for model in df["model"].unique():
        print(f"\n[{model}]")
        sub = df[df["model"] == model]
        for c in show:
            print(f"  {c:32s} {sub[c].mean():7.2f} ± {sub[c].std():6.2f}")
    print(f"\nCSV per kasus : {per_case}")
    if args.export_meshes:
        print(f"Mesh VTK      : {mesh_dir}/  (koordinat {args.coord.upper()})")


if __name__ == "__main__":
    main()