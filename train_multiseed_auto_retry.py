"""
train_multiseed_auto_retry.py
================================
Melatih modul fusi berulang dengan seed BERURUTAN (0, 1, 2, 3, ...)
sampai berhasil mengumpulkan N_TARGET model yang benar-benar konvergen
(lolos sanity check), sesuai temuan bahwa training modul fusi ini
mengalami kegagalan ~1/3 dari percobaan (bad local minimum), bukan
karena bug pada seed tertentu.

Setiap percobaan (baik sukses maupun gagal) DICATAT -- untuk melaporkan
tingkat kegagalan secara jujur di paper (Limitations).

Cara pakai:
    python train_multiseed_auto_retry.py --n_target 5
"""

import argparse
import subprocess
import json
import os

SANITY_THRESHOLD = 0.5


def latih_satu_seed(seed):
    """Menjalankan train_fusion_module_BERSIH_seed.py untuk satu seed,
    dan mem-parse output-nya untuk mengambil hasil sanity check."""
    print(f"\n{'='*70}\nMencoba seed={seed}...\n{'='*70}")
    result = subprocess.run(
        ["python", "train_fusion_module_BERSIH_seed.py", "--seed", str(seed)],
        capture_output=True, text=True
    )
    output = result.stdout
    print(output)

    sanity_dsc = None
    for line in output.splitlines():
        if "SANITY CHECK" in line:
            # format: "SANITY CHECK (kasus training sendiri, XXX): DSC=93.0%"
            try:
                sanity_dsc = float(line.split("DSC=")[1].replace("%", "").strip())
            except (IndexError, ValueError):
                pass

    konvergen = sanity_dsc is not None and (sanity_dsc / 100.0) >= SANITY_THRESHOLD
    return {"seed": seed, "sanity_dsc": sanity_dsc, "konvergen": konvergen}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_target", type=int, default=5,
                         help="Jumlah model KONVERGEN yang ingin dikumpulkan")
    parser.add_argument("--seed_mulai", type=int, default=0)
    parser.add_argument("--max_percobaan", type=int, default=30,
                         help="Batas keamanan jumlah percobaan total")
    args = parser.parse_args()

    log_semua_percobaan = []
    seed_konvergen = []
    seed = args.seed_mulai

    while len(seed_konvergen) < args.n_target and len(log_semua_percobaan) < args.max_percobaan:
        hasil = latih_satu_seed(seed)
        log_semua_percobaan.append(hasil)

        if hasil["konvergen"]:
            seed_konvergen.append(seed)
            print(f">>> Seed {seed} KONVERGEN ({len(seed_konvergen)}/{args.n_target} tercapai)")
        else:
            print(f">>> Seed {seed} GAGAL (sanity DSC={hasil['sanity_dsc']}) -- checkpoint TETAP disimpan "
                  f"tapi TIDAK dipakai untuk hasil akhir. Lanjut ke seed berikutnya.")

        seed += 1

    print("\n" + "=" * 70)
    print("RINGKASAN SELURUH PERCOBAAN")
    print("=" * 70)
    for log in log_semua_percobaan:
        status = "KONVERGEN" if log["konvergen"] else "GAGAL"
        print(f"  seed={log['seed']:2d}: sanity_DSC={log['sanity_dsc']}%  -> {status}")

    n_gagal = sum(1 for log in log_semua_percobaan if not log["konvergen"])
    n_total = len(log_semua_percobaan)
    print(f"\nTingkat kegagalan: {n_gagal}/{n_total} percobaan ({n_gagal/n_total*100:.1f}%)")
    print(f"Seed yang KONVERGEN dan siap dipakai: {seed_konvergen}")

    with open("log_multiseed_training.json", "w") as f:
        json.dump({
            "log_semua_percobaan": log_semua_percobaan,
            "seed_konvergen": seed_konvergen,
            "tingkat_kegagalan": f"{n_gagal}/{n_total}",
        }, f, indent=2)

    print(f"\nLog lengkap tersimpan di: log_multiseed_training.json")
    print(f"\nLangkah selanjutnya:")
    print(f"  python evaluasi_multiseed.py --seeds {' '.join(map(str, seed_konvergen))}")


if __name__ == "__main__":
    main()