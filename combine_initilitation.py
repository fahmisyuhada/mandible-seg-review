import os
import shutil
import SimpleITK as sitk
import numpy as np
import json

nnunet_base = f"{os.environ['nnUNet_raw']}/Dataset003_MandibleCombined"
images_out = f"{nnunet_base}/imagesTr"
labels_out = f"{nnunet_base}/labelsTr"
os.makedirs(images_out, exist_ok=True)
os.makedirs(labels_out, exist_ok=True)

converted = 0
skipped = []

# --- Bagian 1: PDDCA (dari NRRD) ---
raw_pddca = "raw_pddca"
pddca_cases = sorted([d for d in os.listdir(raw_pddca) if d.startswith("0522c")])

for case_id in pddca_cases:
    img_path = os.path.join(raw_pddca, case_id, "img.nrrd")
    mask_path = os.path.join(raw_pddca, case_id, "structures", "Mandible.nrrd")

    if not (os.path.exists(img_path) and os.path.exists(mask_path)):
        skipped.append(case_id)
        continue

    img = sitk.ReadImage(img_path)
    sitk.WriteImage(img, f"{images_out}/pddca_{case_id}_0000.nii.gz")

    mask = sitk.Cast(sitk.ReadImage(mask_path), sitk.sitkUInt8)
    sitk.WriteImage(mask, f"{labels_out}/pddca_{case_id}.nii.gz")

    converted += 1

# --- Bagian 2: SegRap (sudah NIfTI, gabung Mandible_L + Mandible_R) ---
raw_segrap = "raw_segrap"
segrap_cases = sorted([d for d in os.listdir(raw_segrap) if d.startswith("segrap_")])

for case_id in segrap_cases:
    img_path = os.path.join(raw_segrap, case_id, "image.nii.gz")
    left_path = os.path.join(raw_segrap, case_id, "Mandible_L.nii.gz")
    right_path = os.path.join(raw_segrap, case_id, "Mandible_R.nii.gz")

    if not (os.path.exists(img_path) and os.path.exists(left_path) and os.path.exists(right_path)):
        skipped.append(case_id)
        continue

    shutil.copy(img_path, f"{images_out}/{case_id}_0000.nii.gz")

    left = sitk.ReadImage(left_path)
    right = sitk.ReadImage(right_path)
    merged_arr = np.logical_or(
        sitk.GetArrayFromImage(left) > 0,
        sitk.GetArrayFromImage(right) > 0
    ).astype(np.uint8)
    merged_img = sitk.GetImageFromArray(merged_arr)
    merged_img.CopyInformation(left)
    sitk.WriteImage(merged_img, f"{labels_out}/{case_id}.nii.gz")

    converted += 1

print(f"Total kasus gabungan: {converted}")
print(f"Dilewati: {len(skipped)} -> {skipped}")