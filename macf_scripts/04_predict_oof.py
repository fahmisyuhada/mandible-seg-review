"""
04_predict_oof.py - prediksi out-of-fold: model fold f hanya memprediksi kasus semesta yang ber-fold f
(tidak pernah dilihat saat latih). Hasil: <WORK>/oof/<anggota>/<kasus>.npz (+ .nii.gz) dengan probabilitas.
Bisa dilanjutkan: kasus yang sudah ada dan UTUH dilewati; berkas rusak (worker mati saat menulis) dihapus
otomatis lalu diprediksi ulang. Tiap fold dicoba ulang sampai --retries kali (hanya kasus yang kurang).

    python 04_predict_oof.py
    python 04_predict_oof.py --members da5 --npp 1 --nps 1     # RAM terbatas: kurangi worker
"""
import argparse
import os
import shutil
import subprocess
import sys
import zipfile

import macf_config as C
import macf_lib as L

ap = argparse.ArgumentParser()
ap.add_argument("--members", nargs="+", default=C.MEMBERS)
ap.add_argument("--folds", nargs="+", type=int, default=list(range(C.N_FOLDS)))
ap.add_argument("--device", default="cuda")
ap.add_argument("--npp", type=int, default=None, help="worker preprocessing nnU-Net (default nnU-Net: 3)")
ap.add_argument("--nps", type=int, default=None, help="worker export segmentasi nnU-Net (default nnU-Net: 3)")
ap.add_argument("--retries", type=int, default=3)
ap.add_argument("--dry-run", action="store_true")
args = ap.parse_args()

assign = L.load_assignment()
uni = L.universe_cases()
env = dict(os.environ, nnUNet_raw=str(C.RAW), nnUNet_preprocessed=str(C.PRE), nnUNet_results=str(C.RES))


def link(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.symlink(src, dst)
    except OSError:
        shutil.copy(src, dst)


def npz_ok(p):
    """True bila .npz utuh (direktori zip terbaca & memuat 'probabilities')."""
    try:
        with zipfile.ZipFile(p) as z:
            return any(n.startswith("probabilities") for n in z.namelist())
    except Exception:
        return False


def clean_and_missing(outdir, ids):
    miss = []
    for c in ids:
        p = outdir / f"{c}.npz"
        if p.exists() and not npz_ok(p):
            print(f"   berkas rusak dihapus: {p.name}")
            p.unlink()
            (outdir / f"{c}.nii.gz").unlink(missing_ok=True)
        if not p.exists():
            miss.append(c)
    return miss


fails = []
for m in args.members:
    md = C.MEMBER_DEFS[m]
    outdir = C.WORK / "oof" / m
    outdir.mkdir(parents=True, exist_ok=True)
    for f in args.folds:
        ids = [c for c in uni if assign[c] == f]
        todo = clean_and_missing(outdir, ids)
        print(f"[{m}] fold {f}: {len(ids)} kasus, {len(todo)} belum diprediksi", flush=True)
        attempt = 0
        while todo and attempt < args.retries:
            attempt += 1
            indir = C.WORK / "pred_in" / f"{m}_f{f}"
            if indir.exists():
                shutil.rmtree(indir)
            for c in todo:
                link(L.universe_image(c), indir / f"{c}_0000.nii.gz")
            cmd = ["nnUNetv2_predict", "-i", str(indir), "-o", str(outdir), "-d", md["dataset_id"],
                   "-c", C.CONFIGURATION, "-tr", md["trainer"], "-p", md["plans"], "-f", str(f),
                   "-chk", C.CHECKPOINT, "--save_probabilities", "-device", args.device]
            if args.npp:
                cmd += ["-npp", str(args.npp)]
            if args.nps:
                cmd += ["-nps", str(args.nps)]
            print(f"   percobaan {attempt}/{args.retries}: " + " ".join(cmd), flush=True)
            if args.dry_run:
                todo = []
                break
            rc = subprocess.call(cmd, env=env)
            shutil.rmtree(indir, ignore_errors=True)
            todo = clean_and_missing(outdir, ids)
            if rc or todo:
                print(f"   rc={rc}, masih kurang {len(todo)} kasus", flush=True)
        if todo:
            fails.append((m, f, len(todo)))
print("\nGagal:", fails or "tidak ada")
sys.exit(1 if fails else 0)