"""
00_preflight.py - cek lingkungan & data sebelum apa pun dijalankan. Tidak mengubah apa pun.
    python 00_preflight.py
"""
import importlib.util
import json
import shutil
import subprocess
import sys

import macf_config as C
import macf_lib as L

res = {"PASS": 0, "WARN": 0, "FAIL": 0}


def say(level, msg):
    res[level] += 1
    print(f"[{level}] {msg}")


print(f"BASE={C.BASE}\nRAW={C.RAW}\nPRE={C.PRE}\nRES={C.RES}\nWORK={C.WORK}\n"
      f"EXT_IMAGES={C.EXT_IMAGES}\nEXT_LABELS={C.EXT_LABELS}\nMEMBERS={C.MEMBERS}  EPOCHS={C.EPOCHS}\n")

# --- paket
for mod, need in [("numpy", True), ("scipy", True), ("pandas", True), ("matplotlib", True),
                  ("SimpleITK", True), ("nnunetv2", True), ("joblib", False), ("medpy", False), ("torch", False)]:
    ok = importlib.util.find_spec(mod) is not None
    say("PASS" if ok else ("FAIL" if need else "WARN"),
        f"paket {mod}" + ("" if ok else ("  <- WAJIB" if need else "  (opsional; fallback internal dipakai)")))
for exe in ["nnUNetv2_train", "nnUNetv2_predict"]:
    say("PASS" if shutil.which(exe) else "FAIL", f"perintah {exe}")
try:
    out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used", "--format=csv,noheader"],
                         capture_output=True, text=True, timeout=20).stdout.strip()
    say("PASS" if out else "WARN", f"GPU: {out or 'tidak terdeteksi'}")
except Exception as e:
    say("WARN", f"nvidia-smi gagal: {e}")
C.WORK.mkdir(parents=True, exist_ok=True)
free = shutil.disk_usage(C.WORK).free / 1e9
say("PASS" if free > 120 else "WARN", f"ruang kosong di WORK: {free:.0f} GB (butuh ~100 GB: 15 run x ~1 GB + prediksi .npz)")

# --- dataset
need_ds = sorted({C.MEMBER_DEFS[m]["dataset_id"] for m in C.MEMBERS} | {C.UNIVERSE_DATASET_ID})
cases = {}
for d in need_ds:
    try:
        cases[d] = L.list_cases(d)
        say("PASS", f"Dataset{d}: {len(cases[d])} kasus di imagesTr")
    except Exception as e:
        say("FAIL", f"Dataset{d}: {e}")
for m in C.MEMBERS:
    md = C.MEMBER_DEFS[m]
    try:
        pdir = L.dataset_dir(C.PRE, md["dataset_id"])
        pj = pdir / f"{md['plans']}.json"
        if not pj.exists():
            say("FAIL", f"[{m}] {pj} tidak ada (plans '{md['plans']}' belum dibuat)")
            continue
        plans = json.loads(pj.read_text())
        di = plans["configurations"][C.CONFIGURATION]["data_identifier"]
        say("PASS" if (pdir / di).is_dir() else "FAIL", f"[{m}] plans {md['plans']} -> data '{di}'")
    except Exception as e:
        say("FAIL", f"[{m}] {e}")
# universe vs. dataset 001/002
try:
    uni = set(L.universe_cases())
    p001 = {L.canon_from_ds("001", k) for k in L.list_cases("001")}
    s002 = set(L.list_cases("002"))
    say("PASS" if len(uni) == 159 else "WARN", f"semesta (Dataset003) = {len(uni)} kasus (diharapkan 159)")
    say("PASS" if {c for c in uni if c.startswith('pddca_')} <= p001 else "FAIL",
        "semua PDDCA di Dataset003 ada di Dataset001 (setelah normalisasi nama)")
    say("PASS" if {c for c in uni if c.startswith('segrap_')} <= s002 else "FAIL",
        "semua SegRap di Dataset003 ada di Dataset002")
except Exception as e:
    say("FAIL", f"cek semesta: {e}")

# --- eksternal
miss = []
for pid in C.EXT_PAT_IDS:
    if not L.ext_image(pid).exists():
        miss.append(f"pat{pid}_0000")
    for r in C.EXT_RATERS:
        if not L.ext_label(pid, r).exists():
            miss.append(f"pat{pid}_{r}")
say("PASS" if not miss else "FAIL", f"Wallner-Egger: {len(C.EXT_PAT_IDS)} pasien x {len(C.EXT_RATERS)} rater"
    + ("" if not miss else f"; HILANG: {miss[:6]}"))
if not miss and importlib.util.find_spec("SimpleITK"):
    for pid in C.EXT_PAT_IDS[:3]:
        a, _ = L.read_image(L.ext_image(pid))
        b, _ = L.read_mask(L.ext_label(pid, "a"))
        say("PASS" if a.shape == b.shape else "FAIL", f"pat{pid}: bentuk citra {a.shape} vs label {b.shape}")

print(f"\nRingkasan: {res}")
sys.exit(1 if res["FAIL"] else 0)
