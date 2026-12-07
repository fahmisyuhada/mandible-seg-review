import os
import SimpleITK as sitk
from medpy.metric.binary import dc, jc, hd95, assd
import pandas as pd

val_dir = "nnUNet_results/Dataset002_MandibleSegRap/nnUNetTrainer__nnUNetPlans_9GB__3d_fullres/fold_0/validation"
gt_dir = "nnUNet_raw/Dataset002_MandibleSegRap/labelsTr"

results = []

for pred_file in sorted(os.listdir(val_dir)):
    if not pred_file.endswith(".nii.gz"):
        continue

    pred_path = os.path.join(val_dir, pred_file)
    gt_path = os.path.join(gt_dir, pred_file)

    if not os.path.exists(gt_path):
        continue

    pred = sitk.GetArrayFromImage(sitk.ReadImage(pred_path)).astype(bool)
    gt = sitk.GetArrayFromImage(sitk.ReadImage(gt_path)).astype(bool)

    if pred.sum() == 0 or gt.sum() == 0:
        print(f"Skip {pred_file}: mask kosong")
        continue

    spacing = sitk.ReadImage(gt_path).GetSpacing()[::-1]

    results.append({
        "case_id": pred_file.replace(".nii.gz", ""),
        "Dice": dc(pred, gt),
        "IoU": jc(pred, gt),
        "HD95": hd95(pred, gt, voxelspacing=spacing),
        "ASD": assd(pred, gt, voxelspacing=spacing)
    })

df = pd.DataFrame(results)
print(df)
print("\nRata-rata ± SD:")
print(df[["Dice", "IoU", "HD95", "ASD"]].agg(['mean', 'std']))

df.to_csv("evaluasi_stage1_segrap_fold0.csv", index=False)