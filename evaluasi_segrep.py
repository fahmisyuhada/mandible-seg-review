import SimpleITK as sitk
from medpy.metric.binary import dc, jc, hd95, assd
import pandas as pd
import os
pred_dir = "output_segrap"
gt_dir = "gt_segrap_merged"

results = []

for pred_file in sorted(os.listdir(pred_dir)):
    if not pred_file.endswith(".nii.gz"):
        continue

    case_id = pred_file.replace(".nii.gz", "")
    pred_path = os.path.join(pred_dir, pred_file)
    gt_path = os.path.join(gt_dir, pred_file)

    if not os.path.exists(gt_path):
        continue

    pred = sitk.GetArrayFromImage(sitk.ReadImage(pred_path)).astype(bool)
    gt = sitk.GetArrayFromImage(sitk.ReadImage(gt_path)).astype(bool)

    if pred.sum() == 0 or gt.sum() == 0:
        print(f"Skip {case_id}: mask kosong")
        continue

    spacing = sitk.ReadImage(gt_path).GetSpacing()[::-1]

    results.append({
        "case_id": case_id,
        "Dice": dc(pred, gt),
        "IoU": jc(pred, gt),
        "HD95": hd95(pred, gt, voxelspacing=spacing),
        "ASD": assd(pred, gt, voxelspacing=spacing)
    })

df = pd.DataFrame(results)
print(df.describe())
df.to_csv("evaluasi_segrap_external.csv", index=False)