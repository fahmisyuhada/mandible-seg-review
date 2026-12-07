"""
kemas_model_terbaik.py
======================
Mengemas model nnU-Net terbaik menjadi SATU zip yang siap dipakai di perangkat
lain untuk menguji data klinis baru, lengkap dengan:
  - bobot (checkpoint_final.pth) + plans.json + dataset.json tiap model
  - file kelas trainer kustom (mis. nnUNetTrainerDomainRandomization)
  - run_inference.sh  : menjalankan nnUNetv2_predict untuk tiap model (+ union)
  - union_masks.py    : union biner dua prediksi
  - README_model.txt  : deskripsi model (isi otomatis + keterangan statis)
  - SHA256SUMS.txt    : checksum untuk memeriksa integritas file

Dua langkah:

  1) Lihat model apa saja yang ada dan salin nama persisnya:
       python kemas_model_terbaik.py scan

  2) Kemas model yang dipilih (nama folder disalin dari hasil langkah 1):
       python kemas_model_terbaik.py pack \
          --model "PDDCA-only=Dataset001_X/nnUNetTrainer__nnUNetPlans__3d_fullres" \
          --model "Domain-randomized=Dataset00Y_Z/nnUNetTrainerDomainRandomization__nnUNetPlans__3d_fullres" \
          --union "PDDCA-only" "Domain-randomized" \
          --out ~/model_terbaik_mandibula.zip

Lokasi hasil pelatihan diambil dari --results_dir, atau dari variabel
lingkungan nnUNet_results bila tidak diberikan.
"""

import argparse
import hashlib
import json
import os
import re
import sys
import zipfile
from datetime import datetime
from pathlib import Path

ROOT = "model_terbaik_mandibula"

UNION_PY = r'''"""union_masks.py : union biner dua folder prediksi (nama file harus sama).
Pemakaian: python union_masks.py FOLDER_A FOLDER_B FOLDER_KELUARAN"""
import os
import sys
import glob
import SimpleITK as sitk

a, b, out = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
for fa in sorted(glob.glob(os.path.join(a, "*.nii.gz"))):
    name = os.path.basename(fa)
    fb = os.path.join(b, name)
    if not os.path.exists(fb):
        print("lewati (tidak ada di folder B):", name)
        continue
    ia, ib = sitk.ReadImage(fa), sitk.ReadImage(fb)
    ma = sitk.GetArrayFromImage(ia) > 0
    mb = sitk.GetArrayFromImage(ib) > 0
    u = sitk.GetImageFromArray((ma | mb).astype("uint8"))
    u.CopyInformation(ia)
    sitk.WriteImage(u, os.path.join(out, name), True)
    print("ok", name)
'''


def sha256(path, block=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(block), b""):
            h.update(chunk)
    return h.hexdigest()


def results_root(arg):
    r = arg or os.environ.get("nnUNet_results")
    if not r or not Path(r).is_dir():
        sys.exit("Folder nnUNet_results tidak ditemukan. Beri --results_dir atau atur variabel nnUNet_results.")
    return Path(r)


def trainer_dirs(root):
    out = []
    for dsd in sorted(root.glob("Dataset*")):
        if not dsd.is_dir():
            continue
        for td in sorted(dsd.iterdir()):
            if td.is_dir() and td.name.count("__") == 2:
                out.append(td)
    return out


def read_json(p):
    try:
        return json.load(open(p, encoding="utf-8"))
    except Exception:
        return {}


def nnunet_trainer_folder():
    try:
        import nnunetv2
        p = Path(nnunetv2.__file__).parent / "training" / "nnUNetTrainer"
        return p if p.is_dir() else None
    except Exception:
        return None


def find_trainer_file(trainer_name):
    """Cari file .py yang mendefinisikan `class <trainer_name>`; None bila bawaan nnU-Net atau tak ketemu."""
    base = nnunet_trainer_folder()
    if base is None or trainer_name == "nnUNetTrainer":
        return None
    pat = re.compile(r"^class\s+" + re.escape(trainer_name) + r"\b", re.M)
    for p in base.rglob("*.py"):
        try:
            if pat.search(p.read_text(encoding="utf-8", errors="ignore")):
                return p
        except Exception:
            continue
    return None


# ----------------------------------------------------------------------------
def cmd_scan(args):
    root = results_root(args.results_dir)
    print(f"nnUNet_results : {root}")
    tf = nnunet_trainer_folder()
    print(f"folder trainer nnunetv2 : {tf}\n")
    for td in trainer_dirs(root):
        trainer, plans, conf = td.name.split("__")
        ds = read_json(td / "dataset.json")
        pl = read_json(td / "plans.json")
        cfg = pl.get("configurations", {}).get(conf, {})
        print(f"{td.parent.name}/{td.name}")
        print(f"   kasus latih (dataset.json) : {ds.get('numTraining', '?')}")
        print(f"   spacing / patch_size       : {cfg.get('spacing', '?')} / {cfg.get('patch_size', '?')}")
        for fd in sorted(td.glob("fold_*")):
            ck = fd / "checkpoint_final.pth"
            if ck.exists():
                mt = datetime.fromtimestamp(ck.stat().st_mtime).strftime("%Y-%m-%d")
                print(f"   {fd.name}: checkpoint_final.pth  {ck.stat().st_size / 1e6:.0f} MB  ({mt})")
            else:
                print(f"   {fd.name}: TIDAK ada checkpoint_final.pth")
        if trainer != "nnUNetTrainer":
            f = find_trainer_file(trainer)
            print(f"   file kelas trainer kustom   : {f if f else 'TIDAK DITEMUKAN (cek folder trainer di atas)'}")
        print()


# ----------------------------------------------------------------------------
def readme_text(models, union, chk, fold):
    L = []
    A = L.append
    A("DESKRIPSI MODEL SEGMENTASI MANDIBULA (CT)")
    A("=" * 60)
    A(f"Dibuat: {datetime.now().strftime('%Y-%m-%d')}")
    A("")
    A("TUJUAN")
    A("  Segmentasi biner 3D mandibula pada CT konvensional (label 1 = mandibula).")
    A("  Ini kode penelitian. BUKAN perangkat medis dan belum divalidasi untuk")
    A("  keputusan klinis. Hasil harus diperiksa visual oleh ahli.")
    A("")
    A("ARSITEKTUR DAN PELATIHAN")
    A("  Semua model memakai nnU-Net v2, konfigurasi 3d_fullres, fold 0.")
    A("  Data latih: PDDCA (40 kasus; 32 latih pada fold 0) dan/atau SegRap2023")
    A("  (120 kasus; 96 latih pada fold 0). Dataset persis tiap model tertera pada")
    A("  tabel 'MODEL DALAM PAKET' di bawah (dari nama folder dan dataset.json).")
    A("  Set eksternal Wallner-Egger TIDAK dipakai untuk pelatihan atau seleksi model.")
    A("")
    A("MODEL DALAM PAKET")
    for label, info in models:
        A(f"  [{label}]")
        A(f"     folder        : {info['ds']}/{info['td']}")
        A(f"     trainer       : {info['trainer']}   (plans: {info['plans']}, konfigurasi: {info['conf']})")
        A(f"     kasus latih   : {info['n_train']}  (angka dari dataset.json)")
        A(f"     spacing/patch : {info['spacing']} / {info['patch']}")
        A(f"     checkpoint    : fold_{fold}/{chk}  {info['size_mb']:.0f} MB  sha256 {info['sha'][:16]}...")
        if info["trainer_file"]:
            A(f"     file trainer  : trainers/{info['trainer_file']}")
    A("")
    A("KETERANGAN MODEL (dari naskah)")
    A("  PDDCA-only          : dilatih hanya pada PDDCA.")
    A("  Domain-randomized   : trainer nnUNetTrainerDomainRandomization; saat pelatihan")
    A("                        jendela tulang CT diacak (WL 350-500, WW 1500-2500),")
    A("                        resolusi rendah disimulasikan (skala 0,3-1; p=0,5), dan")
    A("                        batas mask dierosi acak (tau ~ U(0; 0,75) mm; p=0,6).")
    A("  Generic augmentation (DA5) : augmentasi berat generik.")
    A("  Union               : gabungan biner (OR voxel) prediksi dua model; tanpa")
    A("                        pelatihan tambahan.")
    if union:
        A(f"                        Dalam paket ini: union({union[0]}, {union[1]}).")
    A("")
    A("KINERJA PADA SET EKSTERNAL (Wallner-Egger, 10 pasien, rerata dua rater)")
    A("  Model                      DSC %          HD95 mm        ASD mm         jarak bertanda  vol. pred/ref")
    A("  PDDCA-only                 85.88+-4.97    2.20+-1.12     0.67+-0.21     -0.38 mm        0.80")
    A("  Domain-randomized          84.45+-6.47    4.85+-9.36     1.02+-1.20     -0.42 mm        0.77")
    A("  DA5                        86.09+-5.73    3.74+-6.25     0.82+-0.75     -0.22 mm        0.85")
    A("  Union (PDDCA-only + DR)    87.88+-4.56    1.89+-1.07     0.56+-0.18     -0.24 mm        0.85")
    A("  Learned fusion (3 run)     85.56+-5.92    2.47+-1.95     0.70+-0.30     -0.29 mm        0.81")
    A("  SegRap-only                76.40+-7.66    8.32+-11.15    1.86+-1.43     +0.85 mm        1.19")
    A("  Kesepakatan antar-ahli     94.88+-0.93    0.71+-0.19     0.20+-0.03")
    A("  Jarak bertanda: negatif = prediksi di dalam referensi, positif = di luar.")
    A("  Learned fusion (tiga seed) sangat bervariasi antar-run (DSC 81.48-88.31%)")
    A("  dan bobotnya TIDAK ada di paket ini.")
    A("")
    A("BATASAN")
    A("  - Validasi eksternal hanya 10 pasien dari satu koleksi; peringkat model tidak stabil.")
    A("  - Spasing irisan set eksternal 0,75-2,0 mm; toleransi di bawah itu dibatasi resolusi.")
    A("  - Mandibula tanpa defek besar. TIDAK diuji pada CBCT, kasus tumor, pascabedah, atau fraktur.")
    A("  - Sebagian besar model dilatih satu kali pada satu fold.")
    A("  - Model berbasis PDDCA cenderung lebih kecil dari referensi eksternal (vol. 0,80);")
    A("    union 0,85; SegRap-only cenderung lebih besar (1,19).")
    A("  - Union terbaik pada set eksternal ini; belum terbukti terbaik secara umum.")
    A("")
    A("FORMAT DATA MASUKAN")
    A("  - CT dalam NIfTI. Nama berkas: NAMAKASUS_0000.nii.gz (satu kanal).")
    A("  - Gunakan CT konvensional, bukan CBCT. nnU-Net melakukan resampling sendiri.")
    A("  - Pastikan data klinis sudah di-deidentifikasi dan penggunaannya sesuai")
    A("    persetujuan etik sebelum diproses di perangkat ini.")
    A("")
    A("CARA MENJALANKAN")
    A("  1. Aktifkan lingkungan Python yang memuat nnunetv2 (versi sama dengan pelatihan) dan SimpleITK.")
    A("  2. bash run_inference.sh FOLDER_CT_NIFTI FOLDER_KELUARAN")
    A("     Keluaran: satu subfolder per model" + (" dan folder 'union'." if union else "."))
    A("  3. Periksa hasil secara visual (mis. di 3D Slicer) sebelum dipakai.")
    A("")
    A("PEMERIKSAAN INTEGRITAS")
    A("  sha256sum -c SHA256SUMS.txt   (dijalankan di folder hasil unzip)")
    return "\n".join(L) + "\n"


def cmd_pack(args):
    root = results_root(args.results_dir)
    if not args.model:
        sys.exit("Beri minimal satu --model \"Label=Dataset.../Trainer__Plans__Config\" (lihat hasil 'scan').")
    entries = []
    for item in args.model:
        label, rel = item.split("=", 1)
        td = root / rel
        if not td.is_dir() or td.name.count("__") != 2:
            sys.exit(f"Folder model tidak ditemukan atau namanya tidak lazim: {td}")
        ck = td / f"fold_{args.fold}" / args.chk
        if not ck.exists():
            sys.exit(f"Checkpoint tidak ada: {ck}")
        trainer, plans, conf = td.name.split("__")
        ds = read_json(td / "dataset.json")
        pl = read_json(td / "plans.json")
        cfg = pl.get("configurations", {}).get(conf, {})
        tfile = find_trainer_file(trainer)
        if trainer != "nnUNetTrainer" and tfile is None:
            print(f"PERINGATAN: file kelas '{trainer}' tidak ditemukan; tambahkan dengan --trainer_file.")
        entries.append({"label": label, "td_path": td, "ds": td.parent.name, "td": td.name,
                        "trainer": trainer, "plans": plans, "conf": conf, "ck": ck,
                        "n_train": ds.get("numTraining", "?"), "spacing": cfg.get("spacing", "?"),
                        "patch": cfg.get("patch_size", "?"), "size_mb": ck.stat().st_size / 1e6,
                        "sha": sha256(ck), "trainer_file": tfile.name if tfile else None,
                        "trainer_path": tfile})
    labels = [e["label"] for e in entries]
    if args.union:
        for u in args.union:
            if u not in labels:
                sys.exit(f"--union: label '{u}' tidak ada di --model (label: {labels})")

    out = Path(os.path.expanduser(args.out))
    sums = []

    def add(z, src, arc):
        z.write(src, f"{ROOT}/{arc}")
        sums.append((sha256(src), arc))

    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for e in entries:
            base = f"nnUNet_results/{e['ds']}/{e['td']}"
            for fn in ("dataset.json", "plans.json", "dataset_fingerprint.json"):
                p = e["td_path"] / fn
                if p.exists():
                    add(z, p, f"{base}/{fn}")
            add(z, e["ck"], f"{base}/fold_{args.fold}/{args.chk}")
            if e["trainer_path"]:
                add(z, e["trainer_path"], f"trainers/{e['trainer_path'].name}")
        for tf in args.trainer_file or []:
            p = Path(os.path.expanduser(tf))
            add(z, p, f"trainers/{p.name}")

        sh = ["#!/usr/bin/env bash",
              "# Pemakaian: bash run_inference.sh FOLDER_CT_NIFTI FOLDER_KELUARAN",
              "set -euo pipefail",
              'IN="${1:?beri folder CT NIfTI (NAMAKASUS_0000.nii.gz)}"',
              'OUT="${2:?beri folder keluaran}"',
              'HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"',
              'export nnUNet_results="$HERE/nnUNet_results"',
              'export nnUNet_raw="${nnUNet_raw:-$HERE/_kosong_raw}"',
              'export nnUNet_preprocessed="${nnUNet_preprocessed:-$HERE/_kosong_pre}"',
              'mkdir -p "$nnUNet_raw" "$nnUNet_preprocessed" "$OUT"',
              "# pasang kelas trainer kustom ke paket nnunetv2 bila belum ada",
              "NNDIR=\"$(python -c 'import nnunetv2, os; print(os.path.join(os.path.dirname(nnunetv2.__file__), \"training\", \"nnUNetTrainer\"))')\"",
              'for f in "$HERE"/trainers/*.py; do',
              '  [ -e "$f" ] || continue',
              '  [ -e "$NNDIR/$(basename "$f")" ] || cp "$f" "$NNDIR/"',
              "done"]
        for e in entries:
            safe = re.sub(r"[^A-Za-z0-9_-]", "_", e["label"])
            sh.append(f'echo "== {e["label"]} =="')
            sh.append(f'nnUNetv2_predict -i "$IN" -o "$OUT/{safe}" -d {e["ds"]} -c {e["conf"]} '
                      f'-tr {e["trainer"]} -p {e["plans"]} -f {args.fold} -chk {args.chk}')
        if args.union:
            a, b = (re.sub(r"[^A-Za-z0-9_-]", "_", u) for u in args.union)
            sh.append('echo "== union =="')
            sh.append(f'python "$HERE/union_masks.py" "$OUT/{a}" "$OUT/{b}" "$OUT/union"')
        sh.append('echo "selesai: hasil di $OUT"')
        z.writestr(f"{ROOT}/run_inference.sh", "\n".join(sh) + "\n")
        z.writestr(f"{ROOT}/union_masks.py", UNION_PY)

        readme = readme_text([(e["label"], e) for e in entries], args.union, args.chk, args.fold)
        z.writestr(f"{ROOT}/README_model.txt", readme)
        z.writestr(f"{ROOT}/SHA256SUMS.txt", "\n".join(f"{h}  {a}" for h, a in sums) + "\n")

    readme_copy = out.with_suffix(".README_model.txt")
    readme_copy.write_text(readme, encoding="utf-8")
    print(f"zip tersimpan    : {out}  ({out.stat().st_size / 1e6:.0f} MB)")
    print(f"deskripsi model  : {readme_copy}")
    print("isi README (ringkas): lihat file di atas; periksa baris 'kasus latih' dan 'file trainer'.")


def main():
    ap = argparse.ArgumentParser(description="Kemas model terbaik untuk perangkat lain")
    ap.add_argument("--results_dir", default=None, help="default: variabel nnUNet_results")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("scan")
    p = sub.add_parser("pack")
    p.add_argument("--model", action="append", help='"Label=Dataset.../Trainer__Plans__Config" (boleh berulang)')
    p.add_argument("--union", nargs=2, default=None, help="dua label model untuk union biner")
    p.add_argument("--fold", default="0")
    p.add_argument("--chk", default="checkpoint_final.pth")
    p.add_argument("--trainer_file", action="append", help="file .py trainer tambahan (opsional)")
    p.add_argument("--out", default="~/model_terbaik_mandibula.zip")
    args = ap.parse_args()
    {"scan": cmd_scan, "pack": cmd_pack}[args.cmd](args)


if __name__ == "__main__":
    main()