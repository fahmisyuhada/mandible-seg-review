"""
05_predict_external.py - prediksi Wallner-Egger (10 pasien).
  --mode ensemble (default): tiap anggota memakai ENSEMBLE 5 fold (probabilitas dirata-rata) -> <WORK>/ext_ens/
  --mode perfold           : tiap fold terpisah (tanpa ensemble; distribusi sama dengan OOF) -> <WORK>/ext_f{f}/
Jalankan keduanya bila ingin analisis sensitivitas (perfold ~5x lebih lama).
"""
import argparse
import os
import shutil
import subprocess
import sys

import macf_config as C
import macf_lib as L

ap = argparse.ArgumentParser()
ap.add_argument("--members", nargs="+", default=C.MEMBERS)
ap.add_argument("--mode", choices=["ensemble", "perfold"], default="ensemble")
ap.add_argument("--device", default="cuda")
ap.add_argument("--dry-run", action="store_true")
args = ap.parse_args()
env = dict(os.environ, nnUNet_raw=str(C.RAW), nnUNet_preprocessed=str(C.PRE), nnUNet_results=str(C.RES))

indir = C.WORK / "pred_in" / "external"
if indir.exists():
    shutil.rmtree(indir)
indir.mkdir(parents=True)
for pid in C.EXT_PAT_IDS:
    src = L.ext_image(pid)
    if not src.exists():
        sys.exit(f"tidak ada {src}")
    try:
        os.symlink(src, indir / f"pat{pid}_0000.nii.gz")
    except OSError:
        shutil.copy(src, indir / f"pat{pid}_0000.nii.gz")

jobs = ([("ext_ens", [str(f) for f in range(C.N_FOLDS)])] if args.mode == "ensemble"
        else [(f"ext_f{f}", [str(f)]) for f in range(C.N_FOLDS)])
fails = []
for setname, folds in jobs:
    for m in args.members:
        md = C.MEMBER_DEFS[m]
        outdir = C.WORK / setname / m
        outdir.mkdir(parents=True, exist_ok=True)
        if all((outdir / f"pat{p}.npz").exists() for p in C.EXT_PAT_IDS):
            print(f"[{setname}/{m}] sudah lengkap")
            continue
        cmd = ["nnUNetv2_predict", "-i", str(indir), "-o", str(outdir), "-d", md["dataset_id"],
               "-c", C.CONFIGURATION, "-tr", md["trainer"], "-p", md["plans"], "-f", *folds,
               "-chk", C.CHECKPOINT, "--save_probabilities", "-device", args.device]
        print(" ".join(cmd), flush=True)
        if args.dry_run:
            continue
        rc = subprocess.call(cmd, env=env)
        miss = [p for p in C.EXT_PAT_IDS if not (outdir / f"pat{p}.npz").exists()]
        if rc or miss:
            fails.append((setname, m, rc, miss))
shutil.rmtree(indir, ignore_errors=True)
print("Gagal:", fails or "tidak ada")
sys.exit(1 if fails else 0)
