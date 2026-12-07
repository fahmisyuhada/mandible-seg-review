import os
import shutil

raw_segrap = "raw_segrap"
input_dir = "input_segrap"
os.makedirs(input_dir, exist_ok=True)

cases = sorted([d for d in os.listdir(raw_segrap) if d.startswith("segrap_")])

for case in cases:
    src = os.path.join(raw_segrap, case, "image.nii.gz")
    dst = os.path.join(input_dir, f"{case}_0000.nii.gz")
    if os.path.exists(src):
        shutil.copy(src, dst)

print(f"Total kasus disiapkan: {len(os.listdir(input_dir))}")