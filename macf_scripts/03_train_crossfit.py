"""
03_train_crossfit.py - melatih 5 fold x anggota (default 3 anggota = 15 run), berurutan, bisa dilanjutkan.

Perkiraan waktu (RTX 3080 Ti, ~60-70 s/epoch): 250 epoch ~ 4-5 jam/run -> 15 run ~ 60-70 jam.
SARAN: jalankan --pilot dulu (1 run), cek hasilnya (03b_report_training.py), baru jalankan semuanya.

    python 03_train_crossfit.py --list                 # lihat antrean & status
    python 03_train_crossfit.py --pilot                # hanya fold 0 dari anggota pertama
    python 03_train_crossfit.py                        # semua (lanjut otomatis; yang selesai dilewati)
    python 03_train_crossfit.py --members pddca --folds 0 1
    python 03_train_crossfit.py --dry-run
"""
import argparse
import os
import subprocess
import sys
import time

import macf_config as C
import macf_lib as L

ap = argparse.ArgumentParser()
ap.add_argument("--members", nargs="+", default=C.MEMBERS)
ap.add_argument("--folds", nargs="+", type=int, default=list(range(C.N_FOLDS)))
ap.add_argument("--pilot", action="store_true")
ap.add_argument("--list", action="store_true")
ap.add_argument("--dry-run", action="store_true")
ap.add_argument("--device", default="cuda")
ap.add_argument("--stop-on-error", action="store_true")
args = ap.parse_args()

if args.pilot:
    args.members, args.folds = args.members[:1], [0]


def run_dir(m, f):
    md = C.MEMBER_DEFS[m]
    ds = L.dataset_dir(C.RAW, md["dataset_id"]).name
    return C.RES / ds / f"{md['trainer']}__{md['plans']}__{C.CONFIGURATION}" / f"fold_{f}"


queue = [(m, f) for f in args.folds for m in args.members]       # fold-major
env = dict(os.environ, nnUNet_raw=str(C.RAW), nnUNet_preprocessed=str(C.PRE), nnUNet_results=str(C.RES),
           MACF_SPLITS_DIR=str(L.splits_dir()), MACF_EPOCHS=str(C.EPOCHS))
if not (L.splits_dir() / "assignment.json").exists():
    sys.exit("jalankan 01_make_crossfit_splits.py dulu")

(C.WORK / "logs").mkdir(parents=True, exist_ok=True)
todo = []
for m, f in queue:
    rd = run_dir(m, f)
    st = "SELESAI" if (rd / C.CHECKPOINT).exists() else ("LANJUT" if (rd / "checkpoint_latest.pth").exists() else "BARU")
    print(f"  {m:7s} fold {f}: {st:8s} {rd}")
    if st != "SELESAI":
        todo.append((m, f, st))
print(f"\n{len(todo)} run tersisa dari {len(queue)}; epoch/run = {C.EPOCHS}")
if args.list or not todo:
    sys.exit(0)

fails = []
t_all = time.time()
for i, (m, f, st) in enumerate(todo, 1):
    md = C.MEMBER_DEFS[m]
    cmd = ["nnUNetv2_train", md["dataset_id"], C.CONFIGURATION, str(f), "-tr", md["trainer"], "-p", md["plans"],
           "-device", args.device]
    if st == "LANJUT":
        cmd.append("--c")
    print(f"\n[{i}/{len(todo)}] {' '.join(cmd)}", flush=True)
    if args.dry_run:
        continue
    logf = C.WORK / "logs" / f"train_{m}_f{f}.log"
    t0 = time.time()
    with open(logf, "a") as lf:
        rc = subprocess.call(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    ok = rc == 0 and (run_dir(m, f) / C.CHECKPOINT).exists()
    print(f"    {'OK' if ok else 'GAGAL rc=%d' % rc}  {(time.time() - t0) / 3600:.2f} jam  (log: {logf})", flush=True)
    if not ok:
        fails.append((m, f))
        if args.stop_on_error:
            break
print(f"\nTotal {(time.time() - t_all) / 3600:.1f} jam. Gagal: {fails or 'tidak ada'}")
if args.pilot:
    print("Pilot selesai -> jalankan: python 03b_report_training.py  lalu periksa Pseudo-Dice akhir.")
sys.exit(1 if fails else 0)
