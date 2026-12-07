"""
evaluasi_multiseed.py
========================
Mengevaluasi SEMUA checkpoint multi-seed (fusion_module_BERSIH_seed{N}.pt)
ke Wallner-Egger, lalu mengagregasi hasilnya (mean +/- SD ANTAR-SEED)
untuk menjawab permintaan review promotor C.2.

PENTING: skrip ini melaporkan DUA jenis variansi yang berbeda maknanya:
  1. Variansi ANTAR-KASUS (dalam satu seed) -- sudah kita laporkan sejak awal
  2. Variansi ANTAR-SEED (dari mean tiap seed) -- BARU, ini yang dicari
     promotor untuk menjawab "apakah 86.47% itu kebetulan satu seed saja?"

Cara pakai (jalankan SETELAH semua seed selesai training):
    python evaluasi_multiseed.py --seeds 0 1 2
"""

import os
import argparse
import numpy as np
import torch
import SimpleITK as sitk
from medpy.metric.binary import dc, jc, hd95, assd
import pandas as pd

from train_fusion_module_BERSIH_seed import SpatialFusionModule

PROB_DIR_A = "output_prob_pddca_we"
PROB_DIR_B = "output_prob_domainrand_we"
WALLNER_DIR = "wallner_egger_processed"
PAT_IDS = ["1", "2", "3", "4", "5", "6", "7", "8", "9n", "10n"]

DEVICE = torch.device("cpu")


def evaluasi_satu_seed(seed):
    checkpoint = f"fusion_module_BERSIH_seed{seed}.pt"
    model = SpatialFusionModule(in_channels=2, hidden=16).to(DEVICE)
    model.load_state_dict(torch.load(checkpoint, map_location=DEVICE))
    model.eval()

    results = []
    for pid in PAT_IDS:
        case_id = f"pat{pid}"
        prob_a = np.load(os.path.join(PROB_DIR_A, f"{case_id}.npz"))["probabilities"][1].astype(np.float32)
        prob_b = np.load(os.path.join(PROB_DIR_B, f"{case_id}.npz"))["probabilities"][1].astype(np.float32)

        x_a = torch.from_numpy(prob_a)[None, None].to(DEVICE)
        x_b = torch.from_numpy(prob_b)[None, None].to(DEVICE)
        x = torch.cat([x_a, x_b], dim=1)

        with torch.no_grad():
            pred_prob = model(x)[0, 0].cpu().numpy()
        pred_mask = (pred_prob > 0.5).astype(bool)

        for rater in ["a", "b"]:
            gt_img = sitk.ReadImage(os.path.join(WALLNER_DIR, f"{case_id}_{rater}.nii.gz"))
            gt = sitk.GetArrayFromImage(gt_img).astype(bool)
            spacing = gt_img.GetSpacing()[::-1]

            if pred_mask.sum() == 0 or gt.sum() == 0:
                continue

            results.append({
                "seed": seed, "pat_id": pid, "rater": rater,
                "Dice": dc(pred_mask, gt), "IoU": jc(pred_mask, gt),
                "HD95": hd95(pred_mask, gt, voxelspacing=spacing),
                "ASD": assd(pred_mask, gt, voxelspacing=spacing),
            })

    return pd.DataFrame(results)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", required=True,
                         help="Daftar seed yang akan dievaluasi, mis. --seeds 0 1 2")
    args = parser.parse_args()

    semua_hasil = []
    ringkasan_per_seed = []

    for seed in args.seeds:
        print(f"Mengevaluasi seed={seed}...")
        df_seed = evaluasi_satu_seed(seed)
        df_seed.to_csv(f"eval_wallner_fusion_BERSIH_seed{seed}.csv", index=False)
        semua_hasil.append(df_seed)

        ringkasan_per_seed.append({
            "seed": seed,
            "Dice_mean": df_seed["Dice"].mean(), "Dice_sd_antarkasus": df_seed["Dice"].std(),
            "HD95_mean": df_seed["HD95"].mean(), "HD95_sd_antarkasus": df_seed["HD95"].std(),
            "ASD_mean": df_seed["ASD"].mean(), "ASD_sd_antarkasus": df_seed["ASD"].std(),
        })
        print(f"  seed={seed}: DSC={df_seed['Dice'].mean()*100:.2f}%  "
              f"HD95={df_seed['HD95'].mean():.2f}mm  ASD={df_seed['ASD'].mean():.2f}mm")

    df_ringkasan = pd.DataFrame(ringkasan_per_seed)
    df_ringkasan.to_csv("ringkasan_multiseed.csv", index=False)

    print("\n" + "=" * 70)
    print(f"HASIL PER-SEED (n={len(args.seeds)} seed, tiap seed n=20 pasangan rater-kasus)")
    print("=" * 70)
    print(df_ringkasan.to_string(index=False))

    print("\n" + "=" * 70)
    print("AGREGASI ANTAR-SEED -- mean +/- SD dari rata-rata tiap seed")
    print("(Ini angka yang dicari promotor untuk menjawab 'apakah hasil")
    print(" 86.47% itu kebetulan satu seed, atau konsisten across seeds?')")
    print("=" * 70)
    for metrik in ["Dice", "HD95", "ASD"]:
        col = f"{metrik}_mean"
        m = df_ringkasan[col].mean()
        sd = df_ringkasan[col].std()
        skala = 100 if metrik == "Dice" else 1
        unit = "%" if metrik == "Dice" else "mm"
        print(f"{metrik:6s}: {m*skala:.2f} \u00b1 {sd*skala:.2f}{unit}  (SD ANTAR-SEED, n={len(args.seeds)} seed)")

    print("\nUntuk teks paper, laporkan sebagai:")
    m_dice = df_ringkasan["Dice_mean"].mean() * 100
    sd_dice = df_ringkasan["Dice_mean"].std() * 100
    print(f'  "{m_dice:.2f}\\% $\\pm$ {sd_dice:.2f}\\% DSC (mean $\\pm$ SD across {len(args.seeds)} '
          f'independently trained fusion modules)"')


if __name__ == "__main__":
    main()