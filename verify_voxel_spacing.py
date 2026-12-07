"""
verify_voxel_spacing.py
=======================
Membaca header seluruh file NIfTI di bawah satu folder dan merangkum spacing
(x, y, z; mm) per folder: jumlah file, nilai spacing yang muncul (dibulatkan
3 desimal) dan berapa kali tiap nilai muncul. Hanya header yang dibaca.

Dipakai untuk memverifikasi Tabel 1 (in-plane dan through-plane) terhadap data
sumber. Pilih baris dari folder yang berisi CITRA CT dataset yang bersangkutan
(bukan folder keluaran prediksi), lalu tulis nilainya di Tabel 1.

Contoh:
  python verify_voxel_spacing.py --root . --max_depth 3
"""

import os
import argparse
from collections import Counter

import SimpleITK as sitk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--max_depth", type=int, default=3)
    ap.add_argument("--top", type=int, default=4, help="jumlah nilai spacing teratas per folder")
    args = ap.parse_args()

    root = os.path.abspath(args.root)
    base_depth = root.rstrip(os.sep).count(os.sep)
    reader = sitk.ImageFileReader()
    found = {}

    for cur, dirs, files in os.walk(root):
        depth = cur.count(os.sep) - base_depth
        if depth >= args.max_depth:
            dirs[:] = []
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        names = [f for f in files if f.endswith(".nii.gz") or f.endswith(".nii")]
        if not names:
            continue
        cnt = Counter()
        for f in names:
            try:
                reader.SetFileName(os.path.join(cur, f))
                reader.ReadImageInformation()
                cnt[tuple(round(v, 3) for v in reader.GetSpacing())] += 1
            except Exception as e:                      # file rusak / bukan citra 3D
                cnt[("ERROR", type(e).__name__)] += 1
        found[os.path.relpath(cur, root)] = (len(names), cnt)

    for folder, (n, cnt) in sorted(found.items()):
        top = ", ".join(f"{k}: {v}x" for k, v in cnt.most_common(args.top))
        extra = "" if len(cnt) <= args.top else f"  (+{len(cnt) - args.top} nilai lain)"
        print(f"{folder}  [{n} file]  {top}{extra}")


if __name__ == "__main__":
    main()