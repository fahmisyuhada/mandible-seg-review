import os
import shutil
import json

src_base = "nnUNet_raw/Dataset002_MandibleSegRap"
dst_base = "nnUNet_raw/Dataset005_MandibleSegRapCorrected"

os.makedirs(f"{dst_base}/imagesTr", exist_ok=True)
# labelsTr sudah ada isinya dari langkah koreksi sebelumnya

# Copy images apa adanya dari Dataset002 (cuma label yang dikoreksi)
src_images = f"{src_base}/imagesTr"
dst_images = f"{dst_base}/imagesTr"

copied = 0
for f in os.listdir(src_images):
    if f.endswith(".nii.gz"):
        shutil.copy(os.path.join(src_images, f), os.path.join(dst_images, f))
        copied += 1

print(f"Images disalin: {copied}")

# Verifikasi jumlah label hasil koreksi
n_labels = len([f for f in os.listdir(f"{dst_base}/labelsTr") if f.endswith(".nii.gz")])
print(f"Labels (hasil koreksi): {n_labels}")

# Buat dataset.json
dataset_json = {
    "channel_names": {"0": "CT"},
    "labels": {
        "background": 0,
        "mandible": 1
    },
    "numTraining": n_labels,
    "file_ending": ".nii.gz"
}

with open(f"{dst_base}/dataset.json", "w") as f:
    json.dump(dataset_json, f, indent=2)

print("dataset.json dibuat, numTraining =", n_labels)