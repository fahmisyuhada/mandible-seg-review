import os
import SimpleITK as sitk
import numpy as np
from scipy.ndimage import distance_transform_edt

def resample_to_isotropic(image, target_spacing=0.5, is_label=True):
    original_spacing = image.GetSpacing()
    original_size = image.GetSize()
    new_size = [
        int(round(osz * ospc / target_spacing))
        for osz, ospc in zip(original_size, original_spacing)
    ]
    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing((target_spacing, target_spacing, target_spacing))
    resampler.SetSize(new_size)
    resampler.SetInterpolator(sitk.sitkNearestNeighbor if is_label else sitk.sitkBSpline)
    resampler.SetOutputDirection(image.GetDirection())
    resampler.SetOutputOrigin(image.GetOrigin())
    return resampler.Execute(image)

def analyze_case_resampled(path, label="", distances_mm=(0.5, 1.0, 1.5, 2.0), target_spacing=0.5):
    img = sitk.ReadImage(path)
    img_resampled = resample_to_isotropic(img, target_spacing=target_spacing, is_label=True)
    mask = sitk.GetArrayFromImage(img_resampled).astype(bool)
    spacing_zyx = (target_spacing, target_spacing, target_spacing)

    volume_original = mask.sum()
    print(f"--- {label} (resampled ke {target_spacing}mm isotropik) ---", flush=True)
    for d in distances_mm:
        dist_inside = distance_transform_edt(mask, sampling=spacing_zyx)
        eroded = dist_inside > d
        volume_eroded = eroded.sum()
        pct_shrink = 100 * (volume_original - volume_eroded) / volume_original
        print(f"  Erosi {d}mm | menyusut {pct_shrink:.1f}%", flush=True)

segrap_dir = "nnUNet_raw/Dataset002_MandibleSegRap/labelsTr"
pddca_dir = "nnUNet_raw/Dataset001_MandibleHealthy/labelsTr"

for case in sorted(os.listdir(segrap_dir))[:5]:
    analyze_case_resampled(os.path.join(segrap_dir, case), label=f"SegRap {case}")

print("", flush=True)
for case in sorted(os.listdir(pddca_dir))[:5]:
    analyze_case_resampled(os.path.join(pddca_dir, case), label=f"PDDCA {case}")

print("SELESAI", flush=True)
