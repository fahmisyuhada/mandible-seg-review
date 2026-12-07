"""
apply_fusion_to_wallner.py
=============================
Menerapkan modul fusi spasial yang sudah dilatih (fusion_module.pt)
ke probabilitas PDDCA-only + Domain-Randomized yang SUDAH TERSIMPAN
dari eksperimen sebelumnya (output_prob_pddca_we, output_prob_domainrand_we)
-- TIDAK ADA inference ulang ke Wallner-Egger, cuma load probabilitas
lama + forward pass modul fusi kecil (murah).

Ini pertama kalinya Wallner-Egger "disentuh" di jalur eksperimen
Tahap 1 ini -- modul fusi dilatih SEPENUHNYA dari data lain (val
fold-0 Combined), sesuai protokol zero-shot yang dijaga sepanjang
riset ini.

Cara pakai:
    python apply_fusion_to_wallner.py
"""

import os
import numpy as np
import torch
import SimpleITK as sitk
from medpy.metric.binary import dc, jc, hd95, assd
import pandas as pd

from train_fusion_module import SpatialFusionModule

PROB_DIR_A = "output_prob_pddca_we"
PROB_DIR_B = "output_prob_domainrand_we"
WALLNER_DIR = "wallner_egger_processed"
PAT_IDS = ["1", "2", "3", "4", "5", "6", "7", "8", "9n", "10n"]

CHECKPOINT = "fusion_module.pt"
OUT_PRED_DIR = "output_wallner_fusion_stage1"
OUT_CSV = "eval_wallner_fusion_stage1.csv"

DEVICE = torch.device("cpu")
# CATATAN: modul fusi ini SANGAT KECIL (3 layer conv, 16 channel) --
# beda jauh dari nnU-Net. Menjalankan whole-volume Wallner-Egger di
# GPU sempat OOM (activation map penuh-resolusi untuk volume besar
# butuh VRAM signifikan tanpa patching). Karena model ini ringan,
# inference di CPU tetap cepat dan menghindari kerumitan tiling.


def main():
    os.makedirs(OUT_PRED_DIR, exist_ok=True)

    model = SpatialFusionModule(in_channels=2, hidden=16).to(DEVICE)
    model.load_state_dict(torch.load(CHECKPOINT, map_location=DEVICE))
    model.eval()
    print(f"Modul fusi dimuat dari {CHECKPOINT}")

    results = []

    for pid in PAT_IDS:
        case_id = f"pat{pid}"

        prob_a = np.load(os.path.join(PROB_DIR_A, f"{case_id}.npz"))["probabilities"][1].astype(np.float32)
        prob_b = np.load(os.path.join(PROB_DIR_B, f"{case_id}.npz"))["probabilities"][1].astype(np.float32)

        x_a = torch.from_numpy(prob_a)[None, None].to(DEVICE)
        x_b = torch.from_numpy(prob_b)[None, None].to(DEVICE)
        x = torch.cat([x_a, x_b], dim=1)

        with torch.no_grad():
            # Fully convolutional -- langsung whole-volume, tidak perlu patch
            pred_prob = model(x)[0, 0].cpu().numpy()

        pred_mask = (pred_prob > 0.5).astype(np.uint8)

        # Simpan prediksi (opsional, untuk inspeksi visual nanti)
        ref_img = sitk.ReadImage(os.path.join(WALLNER_DIR, f"{case_id}_0000.nii.gz"))
        pred_img = sitk.GetImageFromArray(pred_mask)
        pred_img.CopyInformation(ref_img)
        sitk.WriteImage(pred_img, os.path.join(OUT_PRED_DIR, f"{case_id}.nii.gz"))

        for rater in ["a", "b"]:
            gt_path = os.path.join(WALLNER_DIR, f"{case_id}_{rater}.nii.gz")
            gt_img = sitk.ReadImage(gt_path)
            gt = sitk.GetArrayFromImage(gt_img).astype(bool)
            spacing = gt_img.GetSpacing()[::-1]

            pred_bool = pred_mask.astype(bool)
            if pred_bool.sum() == 0 or gt.sum() == 0:
                print(f"  SKIP {case_id} rater {rater}: prediksi atau GT kosong")
                continue

            results.append({
                "pat_id": pid, "rater": rater,
                "Dice": dc(pred_bool, gt), "IoU": jc(pred_bool, gt),
                "HD95": hd95(pred_bool, gt, voxelspacing=spacing),
                "ASD": assd(pred_bool, gt, voxelspacing=spacing),
            })
            print(f"  {case_id} rater {rater}: Dice={results[-1]['Dice']*100:.2f}%")

    df = pd.DataFrame(results)
    df.to_csv(OUT_CSV, index=False)

    print(f"\nRata-rata +/- SD (gabungan kedua rater, n={len(df)}):")
    print(df[["Dice", "IoU", "HD95", "ASD"]].agg(["mean", "std"]))
    print(f"\nHasil tersimpan di: {OUT_CSV}")
    print(f"Prediksi tersimpan di: {OUT_PRED_DIR}/")


if __name__ == "__main__":
    main()