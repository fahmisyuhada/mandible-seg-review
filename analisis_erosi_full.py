import os
import SimpleITK as sitk
import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt
from scipy import stats

def resample_inplane_only(image, target_inplane_spacing=0.75, is_label=True):
    original_spacing = image.GetSpacing()
    original_size = image.GetSize()
    new_spacing = (target_inplane_spacing, target_inplane_spacing, original_spacing[2])
    new_size = [
        int(round(original_size[0] * original_spacing[0] / target_inplane_spacing)),
        int(round(original_size[1] * original_spacing[1] / target_inplane_spacing)),
        original_size[2]
    ]
    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing(new_spacing)
    resampler.SetSize(new_size)
    resampler.SetInterpolator(sitk.sitkNearestNeighbor if is_label else sitk.sitkBSpline)
    resampler.SetOutputDirection(image.GetDirection())
    resampler.SetOutputOrigin(image.GetOrigin())
    return resampler.Execute(image)

def analyze_case(path, distances_mm=(0.5, 1.0, 1.5, 2.0), target_inplane_spacing=0.75):
    img = sitk.ReadImage(path)
    img_resampled = resample_inplane_only(img, target_inplane_spacing=target_inplane_spacing, is_label=True)
    mask = sitk.GetArrayFromImage(img_resampled).astype(bool)
    spacing_zyx = (img_resampled.GetSpacing()[2], target_inplane_spacing, target_inplane_spacing)

    volume_original = mask.sum()
    if volume_original == 0:
        return None

    result = {}
    dist_inside = distance_transform_edt(mask, sampling=spacing_zyx)
    for d in distances_mm:
        eroded = dist_inside > d
        volume_eroded = eroded.sum()
        pct_shrink = 100 * (volume_original - volume_eroded) / volume_original
        result[f"shrink_{d}mm"] = pct_shrink
    return result

segrap_dir = "nnUNet_raw/Dataset002_MandibleSegRap/labelsTr"
pddca_dir = "nnUNet_raw/Dataset001_MandibleHealthy/labelsTr"

print("=== Memproses seluruh kasus SegRap (120 kasus) ===", flush=True)
segrap_results = []
segrap_cases = sorted([f for f in os.listdir(segrap_dir) if f.endswith(".nii.gz")])
for i, case in enumerate(segrap_cases):
    r = analyze_case(os.path.join(segrap_dir, case))
    if r is not None:
        r["case_id"] = case
        r["dataset"] = "SegRap"
        segrap_results.append(r)
    print(f"  [{i+1}/{len(segrap_cases)}] {case} selesai", flush=True)

print("\n=== Memproses seluruh kasus PDDCA (40 kasus) ===", flush=True)
pddca_results = []
pddca_cases = sorted([f for f in os.listdir(pddca_dir) if f.endswith(".nii.gz")])
for i, case in enumerate(pddca_cases):
    r = analyze_case(os.path.join(pddca_dir, case))
    if r is not None:
        r["case_id"] = case
        r["dataset"] = "PDDCA"
        pddca_results.append(r)
    print(f"  [{i+1}/{len(pddca_cases)}] {case} selesai", flush=True)

df_segrap = pd.DataFrame(segrap_results)
df_pddca = pd.DataFrame(pddca_results)
df_all = pd.concat([df_segrap, df_pddca], ignore_index=True)
df_all.to_csv("erosion_analysis_full.csv", index=False)

print("\n=== RINGKASAN (mean ± std) ===", flush=True)
for d in [0.5, 1.0, 1.5, 2.0]:
    col = f"shrink_{d}mm"
    seg_vals = df_segrap[col]
    pdd_vals = df_pddca[col]
    stat, pval = stats.mannwhitneyu(pdd_vals, seg_vals, alternative='two-sided')
    print(f"Erosi {d}mm | PDDCA: {pdd_vals.mean():.1f}±{pdd_vals.std():.1f}% (n={len(pdd_vals)}) | "
          f"SegRap: {seg_vals.mean():.1f}±{seg_vals.std():.1f}% (n={len(seg_vals)}) | "
          f"Mann-Whitney p={pval:.2e}", flush=True)

print("\nSELESAI - hasil tersimpan di erosion_analysis_full.csv", flush=True)
