import SimpleITK as sitk
import numpy as np
import os

raw_segrap = "raw_segrap"
gt_merged_dir = "gt_segrap_merged"
os.makedirs(gt_merged_dir, exist_ok=True)

cases = sorted([d for d in os.listdir(raw_segrap) if d.startswith("segrap_")])

for case in cases:
    left_path = os.path.join(raw_segrap, case, "Mandible_L.nii.gz")
    right_path = os.path.join(raw_segrap, case, "Mandible_R.nii.gz")

    if not (os.path.exists(left_path) and os.path.exists(right_path)):
        continue

    left = sitk.ReadImage(left_path)
    right = sitk.ReadImage(right_path)

    left_arr = sitk.GetArrayFromImage(left)
    right_arr = sitk.GetArrayFromImage(right)

    merged_arr = np.logical_or(left_arr > 0, right_arr > 0).astype(np.uint8)

    merged_img = sitk.GetImageFromArray(merged_arr)
    merged_img.CopyInformation(left)  # copy spacing, origin, direction dari referensi

    sitk.WriteImage(merged_img, os.path.join(gt_merged_dir, f"{case}.nii.gz"))

print("Selesai menggabungkan ground truth.")