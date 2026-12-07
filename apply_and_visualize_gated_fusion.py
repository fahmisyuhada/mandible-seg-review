"""
apply_and_visualize_gated_fusion.py
=======================================
1. Terapkan modul fusi gated (fusion_module_gated.pt) ke probabilitas
   Wallner-Egger yang SUDAH ADA (tidak ada inference ulang ke nnU-Net).
2. Evaluasi DSC/IoU/HD95/ASD seperti biasa.
3. Simpan peta bobot w(x) untuk SEMUA kasus (untuk analisis lanjutan).
4. Buat figure explainability: overlay peta bobot w di atas CT
   (axial/coronal/sagittal) untuk kasus TERBURUK (pat10n) dan
   TERBAIK (pat9n) -- menunjukkan SECARA VISUAL kapan model
   "memilih" PDDCA vs Domain-Randomized di tiap lokasi anatomis.

Cara pakai:
    python apply_and_visualize_gated_fusion.py
"""

import os
import numpy as np
import torch
import SimpleITK as sitk
from medpy.metric.binary import dc, jc, hd95, assd
import pandas as pd
import matplotlib.pyplot as plt

from train_fusion_module_gated import GatedSpatialFusionModule

PROB_DIR_A = "output_prob_pddca_we"
PROB_DIR_B = "output_prob_domainrand_we"
WALLNER_DIR = "wallner_egger_processed"
PAT_IDS = ["1", "2", "3", "4", "5", "6", "7", "8", "9n", "10n"]

CHECKPOINT = "fusion_module_gated_ct.pt"
OUT_PRED_DIR = "output_wallner_fusion_gated_ct"
OUT_WEIGHT_DIR = "output_wallner_fusion_weights_ct"
OUT_CSV = "eval_wallner_fusion_gated_ct.csv"
OUT_FIG_DIR = "figs"

DEVICE = torch.device("cpu")  # model kecil, hindari OOM VRAM seperti sebelumnya

# Kasus yang akan divisualisasikan sebagai figure explainability
CASES_TO_VISUALIZE = ["10n", "9n"]  # terburuk, terbaik (berdasarkan hasil Tahap 1 black-box)


def best_slice(mask_arr, axis):
    areas = mask_arr.sum(axis=tuple(a for a in range(3) if a != axis))
    if areas.max() == 0:
        return mask_arr.shape[axis] // 2
    return int(np.argmax(areas))


def get_view_slice(arr, axis, idx):
    if axis == 0:
        return arr[idx, :, :]
    elif axis == 1:
        return arr[:, idx, :]
    else:
        return arr[:, :, idx]


def window_ct(slice_arr, lo=-200, hi=1500):
    windowed = np.clip(slice_arr, lo, hi)
    return (windowed - lo) / (hi - lo)


def aspect_for_view(spacing_zyx, axis):
    sz, sy, sx = spacing_zyx
    if axis == 0:
        return sy / sx
    elif axis == 1:
        return sz / sx
    else:
        return sz / sy


def main():
    os.makedirs(OUT_PRED_DIR, exist_ok=True)
    os.makedirs(OUT_WEIGHT_DIR, exist_ok=True)
    os.makedirs(OUT_FIG_DIR, exist_ok=True)

    model = GatedSpatialFusionModule(hidden=16).to(DEVICE)
    model.load_state_dict(torch.load(CHECKPOINT, map_location=DEVICE))
    model.eval()
    print(f"Modul fusi gated dimuat dari {CHECKPOINT}")

    results = []
    weight_maps = {}  # simpan di memori untuk kasus yang mau divisualisasikan saja

    for pid in PAT_IDS:
        case_id = f"pat{pid}"

        prob_a = np.load(os.path.join(PROB_DIR_A, f"{case_id}.npz"))["probabilities"][1].astype(np.float32)
        prob_b = np.load(os.path.join(PROB_DIR_B, f"{case_id}.npz"))["probabilities"][1].astype(np.float32)

        ref_img = sitk.ReadImage(os.path.join(WALLNER_DIR, f"{case_id}_0000.nii.gz"))
        ct_arr_raw = sitk.GetArrayFromImage(ref_img).astype(np.float32)
        # Normalisasi SAMA PERSIS dengan training (bone window -200..1500 HU -> 0..1)
        ct_norm = np.clip(ct_arr_raw, -200, 1500)
        ct_norm = (ct_norm - (-200)) / (1500 - (-200))

        if prob_a.shape != ct_norm.shape or prob_b.shape != ct_norm.shape:
            raise ValueError(
                f"MISMATCH SHAPE untuk {case_id}: prob_a={prob_a.shape}, "
                f"prob_b={prob_b.shape}, ct={ct_norm.shape} -- cek grid/space."
            )

        x_a = torch.from_numpy(prob_a)[None, None].to(DEVICE)
        x_b = torch.from_numpy(prob_b)[None, None].to(DEVICE)
        x_ct = torch.from_numpy(ct_norm)[None, None].to(DEVICE)

        with torch.no_grad():
            pred_prob, w = model(x_a, x_b, x_ct)

        pred_prob = pred_prob[0, 0].numpy()
        w_map = w[0, 0].numpy()
        pred_mask = (pred_prob > 0.5).astype(np.uint8)

        # Statistik bobot HANYA di area prediksi mandibula -- statistik di
        # seluruh volume (mayoritas background) tidak informatif untuk
        # menilai variasi spasial yang relevan secara anatomis.
        w_in_mandible = w_map[pred_mask > 0]

        pred_img = sitk.GetImageFromArray(pred_mask)
        pred_img.CopyInformation(ref_img)
        sitk.WriteImage(pred_img, os.path.join(OUT_PRED_DIR, f"{case_id}.nii.gz"))

        w_img = sitk.GetImageFromArray(w_map)
        w_img.CopyInformation(ref_img)
        sitk.WriteImage(w_img, os.path.join(OUT_WEIGHT_DIR, f"{case_id}_weight.nii.gz"))

        if pid in CASES_TO_VISUALIZE:
            weight_maps[pid] = (ct_arr_raw, w_map, pred_mask, ref_img.GetSpacing())

        for rater in ["a", "b"]:
            gt_path = os.path.join(WALLNER_DIR, f"{case_id}_{rater}.nii.gz")
            gt_img = sitk.ReadImage(gt_path)
            gt = sitk.GetArrayFromImage(gt_img).astype(bool)
            spacing = gt_img.GetSpacing()[::-1]

            pred_bool = pred_mask.astype(bool)
            if pred_bool.sum() == 0 or gt.sum() == 0:
                continue

            results.append({
                "pat_id": pid, "rater": rater,
                "Dice": dc(pred_bool, gt), "IoU": jc(pred_bool, gt),
                "HD95": hd95(pred_bool, gt, voxelspacing=spacing),
                "ASD": assd(pred_bool, gt, voxelspacing=spacing),
                "mean_weight_to_PDDCA": float(w_in_mandible.mean()) if len(w_in_mandible) > 0 else float("nan"),
                "std_weight_to_PDDCA": float(w_in_mandible.std()) if len(w_in_mandible) > 0 else float("nan"),
            })
            print(f"  {case_id} rater {rater}: Dice={results[-1]['Dice']*100:.2f}%  "
                  f"mean_w(mandibula)={results[-1]['mean_weight_to_PDDCA']:.3f}  "
                  f"std_w(mandibula)={results[-1]['std_weight_to_PDDCA']:.3f}")

    df = pd.DataFrame(results)
    df.to_csv(OUT_CSV, index=False)

    print(f"\nRata-rata +/- SD (gabungan kedua rater, n={len(df)}):")
    print(df[["Dice", "IoU", "HD95", "ASD"]].agg(["mean", "std"]))

    # ----------------------------------------------------------------------
    # FIGURE EXPLAINABILITY: overlay peta bobot di atas CT, axial/coronal/sagittal
    # ----------------------------------------------------------------------
    VIEWS = [("Axial", 0), ("Coronal", 1), ("Sagittal", 2)]

    for pid, (ct_arr, w_map, pred_mask, spacing_xyz) in weight_maps.items():
        spacing_zyx = (spacing_xyz[2], spacing_xyz[1], spacing_xyz[0])

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        for col, (view_name, axis) in enumerate(VIEWS):
            idx = best_slice(pred_mask, axis)
            ct_slice = window_ct(get_view_slice(ct_arr, axis, idx))
            w_slice = get_view_slice(w_map, axis, idx)
            mask_slice = get_view_slice(pred_mask, axis, idx)
            aspect = aspect_for_view(spacing_zyx, axis)

            ax = axes[col]
            ax.imshow(ct_slice, cmap="gray", aspect=aspect, origin="lower")

            # Overlay peta bobot HANYA di area prediksi mandibula (biar tidak
            # menutupi seluruh gambar dengan warna di area background)
            w_masked = np.ma.masked_where(mask_slice == 0, w_slice)
            im = ax.imshow(w_masked, cmap="RdBu", aspect=aspect, origin="lower",
                          vmin=0, vmax=1, alpha=0.75)

            ax.set_title(view_name, fontsize=12, fontweight="bold")
            ax.axis("off")

        cbar = fig.colorbar(im, ax=axes, orientation="horizontal", fraction=0.05, pad=0.08)
        cbar.set_label("Bobot fusi w(x)  <-- Domain-Randomized  |  PDDCA -->", fontsize=10)

        fig.suptitle(f"pat{pid} -- Peta Bobot Fusi (Explainability)", fontsize=14, fontweight="bold")

        out_path = os.path.join(OUT_FIG_DIR, f"fusion_weight_map_pat{pid}.png")
        plt.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"  Figure tersimpan: {out_path}")

    print(f"\nSELESAI. Hasil evaluasi: {OUT_CSV}")
    print(f"Peta bobot (.nii.gz) untuk SEMUA kasus: {OUT_WEIGHT_DIR}/")
    print(f"Figure explainability: {OUT_FIG_DIR}/")


if __name__ == "__main__":
    main()