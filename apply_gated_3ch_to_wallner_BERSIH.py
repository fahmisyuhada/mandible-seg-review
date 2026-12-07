"""
apply_gated_3ch_to_wallner_BERSIH.py
========================================
Evaluasi varian gated 3-channel (dengan CT intensity) ke Wallner-Egger.
Melaporkan DSC/HD95/ASD DAN statistik bobot w(x) untuk teks paper.

Cara pakai:
    python apply_gated_3ch_to_wallner_BERSIH.py --seed 0
"""

import os
import argparse
import numpy as np
import torch
import SimpleITK as sitk
from medpy.metric.binary import dc, jc, hd95, assd
import pandas as pd

from train_fusion_gated_3ch_BERSIH import GatedFusionModule3ch, normalisasi_ct

PROB_DIR_A = "output_prob_pddca_we"
PROB_DIR_B = "output_prob_domainrand_we"
WALLNER_DIR = "wallner_egger_processed"
PAT_IDS = ["1", "2", "3", "4", "5", "6", "7", "8", "9n", "10n"]

DEVICE = torch.device("cpu")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    seed = args.seed

    checkpoint = f"fusion_gated_3ch_BERSIH_seed{seed}.pt"
    out_csv = f"eval_wallner_gated_3ch_BERSIH_seed{seed}.csv"

    model = GatedFusionModule3ch(in_channels=3, hidden=16).to(DEVICE)
    model.load_state_dict(torch.load(checkpoint, map_location=DEVICE))
    model.eval()
    print(f"Model gated 3-channel dimuat dari {checkpoint}")

    results = []
    w_stats_per_case = []

    for pid in PAT_IDS:
        case_id = f"pat{pid}"
        prob_a = np.load(os.path.join(PROB_DIR_A, f"{case_id}.npz"))["probabilities"][1].astype(np.float32)
        prob_b = np.load(os.path.join(PROB_DIR_B, f"{case_id}.npz"))["probabilities"][1].astype(np.float32)

        ct_img = sitk.ReadImage(os.path.join(WALLNER_DIR, f"{case_id}_0000.nii.gz"))
        ct = normalisasi_ct(sitk.GetArrayFromImage(ct_img))

        x_a = torch.from_numpy(prob_a)[None, None].to(DEVICE)
        x_b = torch.from_numpy(prob_b)[None, None].to(DEVICE)
        x_c = torch.from_numpy(ct)[None, None].to(DEVICE)
        x = torch.cat([x_a, x_b, x_c], dim=1)

        with torch.no_grad():
            w = model(x)
            pred_prob = (w * x_a + (1 - w) * x_b)[0, 0].numpy()
            w_np = w[0, 0].numpy()

        pred_mask = (pred_prob > 0.5).astype(bool)

        w_mean_case = w_np.mean()
        w_sd_case = w_np.std()
        w_stats_per_case.append({"pat_id": pid, "w_mean": w_mean_case, "w_sd_within_case": w_sd_case})

        for rater in ["a", "b"]:
            gt_img = sitk.ReadImage(os.path.join(WALLNER_DIR, f"{case_id}_{rater}.nii.gz"))
            gt = sitk.GetArrayFromImage(gt_img).astype(bool)
            spacing = gt_img.GetSpacing()[::-1]

            if pred_mask.sum() == 0 or gt.sum() == 0:
                print(f"  SKIP {case_id} rater {rater}: kosong")
                continue

            results.append({
                "pat_id": pid, "rater": rater,
                "Dice": dc(pred_mask, gt), "IoU": jc(pred_mask, gt),
                "HD95": hd95(pred_mask, gt, voxelspacing=spacing),
                "ASD": assd(pred_mask, gt, voxelspacing=spacing),
            })

        del prob_a, prob_b, ct, x_a, x_b, x_c, x, w, pred_prob, w_np

    df = pd.DataFrame(results)
    df.to_csv(out_csv, index=False)

    df_w = pd.DataFrame(w_stats_per_case)
    df_w.to_csv(f"w_stats_gated_3ch_BERSIH_seed{seed}.csv", index=False)

    print(f"\n{'='*60}")
    print(f"HASIL GATED 3-CHANNEL BERSIH (seed={seed})")
    print(f"{'='*60}")
    print(f"DSC:  {df['Dice'].mean()*100:.2f} \u00b1 {df['Dice'].std()*100:.2f}%")
    print(f"HD95: {df['HD95'].mean():.2f} \u00b1 {df['HD95'].std():.2f}mm")
    print(f"ASD:  {df['ASD'].mean():.2f} \u00b1 {df['ASD'].std():.2f}mm")

    print(f"\nStatistik bobot w(x):")
    print(f"  Mean w across cases: {df_w['w_mean'].min():.3f} to {df_w['w_mean'].max():.3f}")
    print(f"  Within-case SD range: {df_w['w_sd_within_case'].min():.3f} to {df_w['w_sd_within_case'].max():.3f}")
    print(df_w.to_string(index=False))


if __name__ == "__main__":
    main()