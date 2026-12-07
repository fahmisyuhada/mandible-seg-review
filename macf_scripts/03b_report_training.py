"""
03b_report_training.py - ringkas status/kemajuan pelatihan dari training_log_*.txt (aman dijalankan kapan saja,
termasuk saat training berjalan).
"""
import re
import numpy as np

import macf_config as C
import macf_lib as L

num = r"(?:np\.float32\()?([0-9]*\.?[0-9]+(?:e-?\d+)?)\)?"
print(f"{'anggota':8s} {'fold':>4s} {'status':8s} {'epoch':>6s} {'pseudoDice(ep akhir)':>22s} {'s/epoch':>8s} {'ETA jam':>8s}")
for m in C.MEMBERS:
    md = C.MEMBER_DEFS[m]
    ds = L.dataset_dir(C.RAW, md["dataset_id"]).name
    for f in range(C.N_FOLDS):
        rd = C.RES / ds / f"{md['trainer']}__{md['plans']}__{C.CONFIGURATION}" / f"fold_{f}"
        logs = sorted(rd.glob("training_log_*.txt"))
        if not logs:
            print(f"{m:8s} {f:4d} {'-':8s}")
            continue
        txt = "\n".join(p.read_text(errors="ignore") for p in logs)
        epochs = [int(x) for x in re.findall(r"^\S*\s*Epoch (\d+)\s*$", txt, re.M)] or \
                 [int(x) for x in re.findall(r"Epoch (\d+)", txt)]
        ep = max(epochs) + 1 if epochs else 0
        pds = re.findall(r"Pseudo dice \[([^\]]*)\]", txt)
        last = "-"
        if pds:
            vals = [float(v) for v in re.findall(num, pds[-1])]
            last = f"{np.mean(vals):.4f}"
        times = [float(x) for x in re.findall(r"Epoch time: ([0-9.]+) s", txt)]
        spe = np.mean(times[-20:]) if times else float("nan")
        done = (rd / C.CHECKPOINT).exists()
        eta = (C.EPOCHS - ep) * spe / 3600 if times and not done else 0.0
        print(f"{m:8s} {f:4d} {'SELESAI' if done else 'jalan':8s} {ep:6d} {last:>22s} {spe:8.1f} {eta:8.1f}")
