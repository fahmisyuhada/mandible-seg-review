"""
setup_combined_corrected_dataset.py
======================================
Menggabungkan Dataset001 (PDDCA, original) + Dataset005 (SegRap,
corrected tau=0.5mm) menjadi satu dataset nnU-Net baru untuk
eksperimen annotation-quality-aware combined training.

PENTING: tau=0.5mm untuk koreksi SegRap dikalibrasi murni dari analisis
erosi PDDCA-SegRap (Section 3.3-3.4 paper Anda) -- TIDAK ada informasi
dari Wallner-Egger yang dipakai di sini. Wallner-Egger hanya dipakai
SEKALI di akhir untuk evaluasi, sesuai protokol yang sudah Anda jaga
sepanjang riset ini.

Cara pakai:
    python setup_combined_corrected_dataset.py
"""

import os
import shutil
import json

# ----------------------------------------------------------------------
# KONFIGURASI -- SESUAIKAN PATH INI
# ----------------------------------------------------------------------

NNUNET_RAW = os.environ.get(
    "nnUNet_raw",
    os.path.expanduser("~/DISERTASI_FAHMI/DATASET/MANDIBULA/nnUNet_raw")
)

SRC_PDDCA = os.path.join(NNUNET_RAW, "Dataset001_MandibleHealthy")
SRC_SEGRAP_CORRECTED = os.path.join(NNUNET_RAW, "Dataset005_MandibleSegRapCorrected")

DST = os.path.join(NNUNET_RAW, "Dataset010_MandibleCombinedCorrected")


def copy_all(src_dir, dst_dir):
    os.makedirs(dst_dir, exist_ok=True)
    n = 0
    for f in os.listdir(src_dir):
        if f.endswith(".nii.gz"):
            shutil.copy(os.path.join(src_dir, f), os.path.join(dst_dir, f))
            n += 1
    return n


def main():
    dst_images = os.path.join(DST, "imagesTr")
    dst_labels = os.path.join(DST, "labelsTr")

    print("Menyalin PDDCA (original)...")
    n_pddca_img = copy_all(os.path.join(SRC_PDDCA, "imagesTr"), dst_images)
    n_pddca_lbl = copy_all(os.path.join(SRC_PDDCA, "labelsTr"), dst_labels)
    print(f"  images: {n_pddca_img}, labels: {n_pddca_lbl}")

    print("Menyalin SegRap (corrected tau=0.5mm)...")
    n_segrap_img = copy_all(os.path.join(SRC_SEGRAP_CORRECTED, "imagesTr"), dst_images)
    n_segrap_lbl = copy_all(os.path.join(SRC_SEGRAP_CORRECTED, "labelsTr"), dst_labels)
    print(f"  images: {n_segrap_img}, labels: {n_segrap_lbl}")

    n_labels_total = len([f for f in os.listdir(dst_labels) if f.endswith(".nii.gz")])

    dataset_json = {
        "channel_names": {"0": "CT"},
        "labels": {"background": 0, "mandible": 1},
        "numTraining": n_labels_total,
        "file_ending": ".nii.gz",
    }
    with open(os.path.join(DST, "dataset.json"), "w") as f:
        json.dump(dataset_json, f, indent=2)

    print(f"\nSELESAI. Dataset010_MandibleCombinedCorrected siap di:\n  {DST}")
    print(f"numTraining total = {n_labels_total} (harus = 40 PDDCA + 120 SegRap-corrected = 160)")


if __name__ == "__main__":
    main()