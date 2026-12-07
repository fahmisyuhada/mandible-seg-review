"""
06_build_tables.py - untuk tiap kasus: SDF anggota -> tabel hitungan (P, TP) pada SELURUH grid (w, tau, delta)
+ baseline (vote, intersect, probavg). Setelah ini kalibrasi/evaluasi (07) hanya aritmetika tabel.

    python 06_build_tables.py                       # oof + ext_ens
    python 06_build_tables.py --sets oof --jobs 4
    python 06_build_tables.py --sets ext_f0 ext_f1  # hasil 05 --mode perfold
Bisa dilanjutkan (tabel yang ada dilewati). Memori ~2-3 GB per job.
"""
import argparse
import json
import sys
import time

import numpy as np

import macf_config as C
import macf_lib as L

ap = argparse.ArgumentParser()
ap.add_argument("--sets", nargs="+", default=["oof", "ext_ens"])
ap.add_argument("--jobs", type=int, default=2)
ap.add_argument("--force", action="store_true")
args = ap.parse_args()

members = C.MEMBERS
grid = L.Grid(len(members))
if (C.WORK / "tables" / "meta.json").exists() and not args.force:
    old, og = L.load_meta()
    if old["members"] != members or og.to_json() != grid.to_json():
        sys.exit("meta.json ada tetapi anggota/grid berbeda dari konfigurasi saat ini. "
                 "Pakai --force (menghapus semua tabel lama) atau kembalikan konfigurasi.")
if args.force:
    import shutil
    shutil.rmtree(C.WORK / "tables", ignore_errors=True)
L.save_meta(grid, members)
print(f"anggota={members}  sel={grid.n_cells} (bobot={len(grid.W)} x tau={len(grid.taus)})  delta={len(grid.deltas)}")


def process(cid, prob_paths, gt_paths, raters, out):
    t0 = time.time()
    probs = [L.read_prob_fg(p) for p in prob_paths]
    gts, sp = [], None
    for gp in gt_paths:
        g, s = L.read_mask(gp)
        gts.append(g)
        sp = sp or s
    for p, pp in zip(probs, prob_paths):
        if p.shape != gts[0].shape:
            raise RuntimeError(f"{cid}: bentuk {pp.name} {p.shape} != GT {gts[0].shape}")
    masks = [p > C.THRESH for p in probs]
    if not any(m.any() for m in masks):
        return cid, "SEMUA ANGGOTA KOSONG - dilewati", 0
    cf = L.CaseFusion(masks, sp, extra=gts)
    P, TP, G = cf.tables(grid, gts)
    bm = L.baseline_masks(masks, probs)
    BP = np.zeros(len(L.BASELINES), np.int64)
    BTP = np.zeros((len(gts), len(L.BASELINES)), np.int64)
    for i, n in enumerate(L.BASELINES):
        BP[i] = int(bm[n].sum())
        for r, g in enumerate(gts):
            BTP[r, i] = int((bm[n] & g).sum())
    np.savez_compressed(out, P=P, TP=TP, G=G, BP=BP, BTP=BTP, raters=np.array(raters),
                        spacing=np.array(sp), member_vox=np.array([int(m.sum()) for m in masks]))
    return cid, "ok", time.time() - t0


for setname in args.sets:
    out_dir = L.tables_dir(setname)
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    if setname == "oof":
        for cid in L.universe_cases():
            out = out_dir / f"{cid}.npz"
            if out.exists():
                continue
            pp = [C.WORK / "oof" / m / f"{cid}.npz" for m in members]
            if not all(p.exists() for p in pp):
                print(f"  lewati {cid}: prediksi OOF belum lengkap")
                continue
            jobs.append((cid, pp, [L.universe_label(cid)], ["gt"], out))
    else:
        for pid in C.EXT_PAT_IDS:
            out = out_dir / f"pat{pid}.npz"
            if out.exists():
                continue
            pp = [C.WORK / setname / m / f"pat{pid}.npz" for m in members]
            if not all(p.exists() for p in pp):
                print(f"  lewati pat{pid}: prediksi {setname} belum lengkap")
                continue
            jobs.append((f"pat{pid}", pp, [L.ext_label(pid, r) for r in C.EXT_RATERS], list(C.EXT_RATERS), out))
    print(f"[{setname}] {len(jobs)} kasus diproses")
    if not jobs:
        continue
    try:
        from joblib import Parallel, delayed
        res = Parallel(n_jobs=args.jobs, verbose=5)(delayed(process)(*j) for j in jobs)
    except ImportError:
        res = [process(*j) for j in jobs]
    for cid, st, t in res:
        if st != "ok":
            print("  ", cid, st)
    print(f"[{setname}] selesai: {len(list(out_dir.glob('*.npz')))} tabel")
