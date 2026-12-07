import os
import SimpleITK as sitk
import numpy as np
from scipy.ndimage import distance_transform_edt

def resample_inplane_only(image, target_inplane_spacing=0.75, is_label=True):
    original_spacing = image.GetSpacing()  # (x, y, z)
    original_size = image.GetSize()

    new_spacing = (target_inplane_spacing, target_inplane_spacing, original_spacing[2])
    new_size = [
        int(round(original_size[0] * original_spacing[0] / target_inplane_spacing)),
        int(round(original_size[1] * original_spacing[1] / target_inplane_spacing)),
        original_size[2]  # Z tidak diubah -- sudah sama (3.0mm) di kedua dataset
    ]

    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing(new_spacing)
    resampler.SetSize(new_size)
    resampler.SetInterpolator(sitk.sitkNearestNeighbor if is_label else sitk.sitkBSpline)
    resampler.SetOutputDirection(image.GetDirection())
    resampler.SetOutputOrigin(image.GetOrigin())
    return resampler.Execute(image)

def analyze_case_resampled(path, label="", distances_mm=(0.5, 1.0, 1.5, 2.0), target_inplane_spacing=0.75):
    img = sitk.ReadImage(path)
    img_resampled = resample_inplane_only(img, target_inplane_spacing=target_inplane_spacing, is_label=True)
    mask = sitk.GetArrayFromImage(img_resampled).astype(bool)

    # spacing untuk distance_transform_edt: urutan (z,y,x) sesuai axis numpy array
    spacing_zyx = (img_resampled.GetSpacing()[2], target_inplane_spacing, target_inplane_spacing)

    volume_original = mask.sum()
    print(f"--- {label} (in-plane resampled ke {target_inplane_spacing}mm, Z tetap {spacing_zyx[0]}mm) ---", flush=True)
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
