"""
09_export_and_render.py - (1) tulis masker fusi MACF ke NIfTI, (2) buat gambar 3D mandibula + overlay 2D.

Tidak melatih dan tidak mengubah hasil apa pun; hanya membaca:
  <WORK>/<ext-set>/<anggota>/pat{id}.npz            (probabilitas, dari 05)
  <WORK>/<ext-set>/da5/pat{id}.nii.gz               (dipakai sebagai acuan geometri)
  <WORK>/results/<ext-set>/selected_configs.json    (dari 07)
dan menulis:
  <WORK>/fused/<ext-set>/<nama>/pat{id}.nii.gz      masker biner (geometri sama dengan prediksi nnU-Net)
  <WORK>/fused/<ext-set>/export_summary.csv         DSC per pasien terhadap rater a dan b
  <WORK>/fused/<ext-set>/figs/pat{id}_*.png         gambar 3D + overlay 2D

Contoh:
    python 09_export_and_render.py                 # ekspor semua pasien + render 1 pasien representatif
    python 09_export_and_render.py --render 5      # render pasien 5
    python 09_export_and_render.py --no-render     # hanya ekspor NIfTI
    python 09_export_and_render.py --render 5 --elev 25 --azim -90 --flip-z   # atur sudut pandang

CATATAN: penghalusan pada gambar 3D hanya untuk tampilan (sigma ~0,8 mm); angka metrik tidak memakainya.
Butuh scikit-image dan matplotlib (pip install scikit-image matplotlib bila belum ada).
"""
import argparse
import json
import sys

import numpy as np

import macf_config as C
import macf_lib as L


# ----------------------------------------------------------------------------- fusi
def load_weights(sel, name, members):
    s = sel[name]
    w = [float(s["weights"].get(m, 0.0)) for m in members]
    tau = float("inf") if str(s["tau_mm"]) == "inf" else float(s["tau_mm"])
    return w, tau, float(s["delta_mm"])


def fused_masks(fusion, specs):
    """specs: {nama: (w, tau, delta)} -> {nama: masker bool ukuran penuh}"""
    return {n: fusion.embed(fusion.mask(w, tau, d)) for n, (w, tau, d) in specs.items()}


def dice(a, b):
    s = a.sum() + b.sum()
    return float(2.0 * (a & b).sum() / s) if s else float("nan")


# ----------------------------------------------------------------------------- render 3D
def _mesh(mask, sp, sigma_mm=0.8, step=1):
    from scipy import ndimage as ndi
    from skimage import measure
    sl = L.bbox_of([mask], (3, 3, 3))
    m = mask[sl].astype(np.float32)
    sig = [max(sigma_mm / s, 0.0) for s in sp]
    m = ndi.gaussian_filter(m, sig)
    verts, faces, _, _ = measure.marching_cubes(m, level=0.5, spacing=sp, step_size=step)
    off = np.array([s.start or 0 for s in sl], float) * np.array(sp)
    return verts + off, faces


def render_3d(mask, sp, out_png, title=None, elev=20, azim=-90, flip_z=False, color=(0.82, 0.84, 0.9),
              limits=None, step=1, dpi=300):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    v, f = _mesh(mask, sp, step=step)
    X, Y, Z = v[:, 2], v[:, 1], v[:, 0]               # (z,y,x) mm -> sumbu x,y,z
    tri = np.stack([X[f], Y[f], Z[f]], axis=-1)       # [nf,3,3]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
    light = np.array([-0.4, -0.7, 0.6])
    light /= np.linalg.norm(light)
    shade = 0.45 + 0.55 * np.clip(n @ light, 0, 1)
    col = np.clip(np.array(color)[None, :] * shade[:, None], 0, 1)

    fig = plt.figure(figsize=(4, 4))
    ax = fig.add_subplot(111, projection="3d")
    pc = Poly3DCollection(tri, facecolors=col, edgecolor="none", linewidths=0)
    ax.add_collection3d(pc)
    lo = np.array([X.min(), Y.min(), Z.min()]) if limits is None else limits[0]
    hi = np.array([X.max(), Y.max(), Z.max()]) if limits is None else limits[1]
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(hi - lo)
    if flip_z:
        ax.invert_zaxis()
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    if title:
        ax.set_title(title, fontsize=10, pad=0)
    fig.subplots_adjust(0, 0, 1, 0.94)
    fig.savefig(out_png, dpi=dpi, facecolor="white")
    plt.close(fig)
    return (np.array([X.min(), Y.min(), Z.min()]), np.array([X.max(), Y.max(), Z.max()]))


def montage(pngs, labels, out_png, dpi=300):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.image as mpimg
    fig, axs = plt.subplots(1, len(pngs), figsize=(3.6 * len(pngs), 3.8))
    for a, p, t in zip(np.atleast_1d(axs), pngs, labels):
        a.imshow(mpimg.imread(p))
        a.set_title(t, fontsize=10)
        a.axis("off")
    fig.tight_layout()
    fig.savefig(out_png, dpi=dpi, facecolor="white")
    plt.close(fig)


def overlay_2d(ct, masks, ref, sp, out_png, dpi=300):
    """Irisan axial dengan luas referensi terbesar; kontur tiap masker di atas CT (zoom ke mandibula)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    z = int(np.argmax(ref.sum(axis=(1, 2))))
    sl = L.bbox_of([ref], (0, 12, 12))
    y0, y1, x0, x1 = sl[1].start, sl[1].stop, sl[2].start, sl[2].stop
    img = ct[z, y0:y1, x0:x1].astype(float)
    lo, hi = np.percentile(img, [1, 99.5])
    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    ax.imshow(img, cmap="gray", vmin=lo, vmax=hi, aspect=sp[1] / sp[2])
    styles = [("reference", ref, "#2ca02c", "-"), ] + [(n, m, c, "-") for (n, m), c in
                                                       zip(masks.items(), ["#1f77b4", "#ff7f0e", "#d62728", "#9467bd"])]
    for name, m, c, ls in styles:
        mm = m[z, y0:y1, x0:x1]
        if mm.any():
            ax.contour(mm.astype(float), levels=[0.5], colors=[c], linewidths=1.0, linestyles=ls)
            ax.plot([], [], color=c, label=name)
    ax.legend(loc="lower right", fontsize=7, framealpha=0.8)
    ax.set_axis_off()
    fig.tight_layout(pad=0.2)
    fig.savefig(out_png, dpi=dpi, facecolor="white")
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ext-set", default="ext_ens")
    ap.add_argument("--patients", nargs="+", default=C.EXT_PAT_IDS)
    ap.add_argument("--render", default="auto", help="id pasien, 'auto' (paling dekat rata-rata), atau 'all'")
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--elev", type=float, default=20)
    ap.add_argument("--azim", type=float, default=-90)
    ap.add_argument("--flip-z", action="store_true", help="balik sumbu atas-bawah bila gambar terbalik")
    ap.add_argument("--step", type=int, default=1, help="step_size marching cubes (2 = lebih cepat)")
    args = ap.parse_args()

    import pandas as pd
    res = C.WORK / "results" / args.ext_set
    sel = json.loads((res / "selected_configs.json").read_text())
    members = C.MEMBERS
    names = {"da5_tunggal": "single:da5", "MACF_M1_mean": "M1_mean", "MACF_M1_min": "M1_min"}
    specs = {}
    for out_name, key in names.items():
        specs[out_name] = load_weights(sel, key, members)
    # pembanding margin saja: da5 didilatasi 0,5 mm (tanpa fusi)
    w_da5, _, _ = load_weights(sel, "single:da5", members)
    specs["da5_dilatasi_0.5mm"] = (w_da5, 0.0, 0.5)

    outroot = C.WORK / "fused" / args.ext_set
    rows = []
    cache = {}
    for pid in args.patients:
        ref_nii = C.WORK / args.ext_set / "da5" / f"pat{pid}.nii.gz"
        if not ref_nii.exists():
            ref_nii = L.ext_image(pid)
        _, sp = L.read_image(ref_nii)
        probs = [L.read_prob_fg(C.WORK / args.ext_set / m / f"pat{pid}.npz") for m in members]
        masks = [p > C.THRESH for p in probs]
        fusion = L.CaseFusion(masks, sp)
        fm = fused_masks(fusion, specs)
        gts = {r: L.read_mask(L.ext_label(pid, r))[0] for r in C.EXT_RATERS if L.ext_label(pid, r).exists()}
        row = {"pasien": pid}
        for n, m in fm.items():
            d = outroot / n
            d.mkdir(parents=True, exist_ok=True)
            L.write_mask_like(m, ref_nii, d / f"pat{pid}.nii.gz")
            for r, g in gts.items():
                row[f"{n}|DSC_{r}"] = round(dice(m, g), 4)
        rows.append(row)
        cache[pid] = (sp, fm, gts, ref_nii)
        print(f"[{pid}] ditulis: " + ", ".join(fm.keys()), flush=True)
    df = pd.DataFrame(rows)
    outroot.mkdir(parents=True, exist_ok=True)
    df.to_csv(outroot / "export_summary.csv", index=False)
    print("\nRingkasan DSC (rata-rata kedua rater) per konfigurasi:")
    for n in specs:
        cols = [c for c in df.columns if c.startswith(n + "|")]
        print(f"  {n:22s} {df[cols].mean(axis=1).mean():.4f}")
    print(f"\nNIfTI: {outroot}/<nama>/pat<id>.nii.gz\nRingkasan: {outroot/'export_summary.csv'}")

    if args.no_render:
        return
    # pilih pasien untuk gambar
    if args.render == "all":
        targets = list(args.patients)
    elif args.render == "auto":
        cols = [c for c in df.columns if c.startswith("MACF_M1_min|")]
        s = df[cols].mean(axis=1)
        targets = [str(df.loc[(s - s.mean()).abs().idxmin(), "pasien"])]
        print(f"\nPasien representatif (DSC paling dekat rata-rata MACF_M1_min): {targets[0]}")
    else:
        targets = [args.render]

    figs = outroot / "figs"
    figs.mkdir(exist_ok=True)
    show = ["da5_tunggal", "MACF_M1_min", "MACF_M1_mean"]
    labels = {"da5_tunggal": "Single model (DA5)", "MACF_M1_min": "MACF (hard union)", "MACF_M1_mean": "MACF (soft-min)",
              "reference": "Reference (rater a)"}
    for pid in targets:
        sp, fm, gts, ref_nii = cache[pid]
        items = [(n, fm[n]) for n in show]
        if "a" in gts:
            items.append(("reference", gts["a"]))
        # batas yang sama untuk semua panel agar skala sebanding
        lows, highs = [], []
        for n, m in items:
            v, _ = _mesh(m, sp, step=max(args.step, 2))
            lows.append(v[:, [2, 1, 0]].min(0))
            highs.append(v[:, [2, 1, 0]].max(0))
        lim = (np.min(lows, 0), np.max(highs, 0))
        pngs = []
        for n, m in items:
            p = figs / f"pat{pid}_{n}_3d.png"
            render_3d(m, sp, p, elev=args.elev, azim=args.azim, flip_z=args.flip_z, limits=lim, step=args.step)
            pngs.append(p)
            print("  ", p.name)
        montage(pngs, [labels[n] for n, _ in items], figs / f"pat{pid}_montage_3d.png")
        ct, _ = L.read_image(L.ext_image(pid))
        ref = gts.get("a")
        if ref is not None:
            overlay_2d(ct, {labels[n]: fm[n] for n in ("da5_tunggal", "MACF_M1_min")}, ref, sp,
                       figs / f"pat{pid}_overlay_axial.png")
        print(f"[{pid}] gambar di {figs}")


if __name__ == "__main__":
    sys.exit(main())