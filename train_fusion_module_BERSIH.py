"""
train_fusion_module_BERSIH.py
=================================
Versi PERBAIKAN dari train_fusion_module.py, mengatasi temuan review
promotor (B.2): 5 dari 8 kasus PDDCA di data training modul fusi
ternyata BOCOR (sudah dilihat model PDDCA-only saat training-nya).

Perbedaan dari versi asli:
  - VAL_CASES_FILE sekarang "val_fold0_cases_BERSIH.txt" (27 kasus:
    3 PDDCA + 24 SegRap yang benar-benar never-seen oleh KEDUA model
    dasar), bukan 32 kasus asli.
  - Checkpoint disimpan dengan nama baru (fusion_module_BERSIH.pt),
    TIDAK menimpa fusion_module.pt lama -- supaya bisa dibandingkan.

Cara pakai:
    python train_fusion_module_BERSIH.py
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import SimpleITK as sitk

VAL_CASES_FILE = "val_fold0_cases_BERSIH.txt"   # <-- BERUBAH dari versi asli
PROB_DIR_PDDCA = "output_prob_pddca_valfold0"
PROB_DIR_DOMAINRAND = "output_prob_domainrand_valfold0"
GT_DIR = "nnUNet_raw/Dataset003_MandibleCombined/labelsTr"

PATCH_SIZE = (32, 128, 128)
NUM_ITERATIONS = 3000
BATCH_SIZE = 4
LR = 1e-3
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CHECKPOINT_OUT = "fusion_module_BERSIH.pt"   # <-- BERUBAH, tidak menimpa versi lama


class SpatialFusionModule(nn.Module):
    def __init__(self, in_channels=2, hidden=16):
        super().__init__()
        self.conv1 = nn.Conv3d(in_channels, hidden, kernel_size=3, padding=1)
        self.conv2 = nn.Conv3d(hidden, hidden, kernel_size=3, padding=1)
        self.conv3 = nn.Conv3d(hidden, 1, kernel_size=1)
        self.norm1 = nn.InstanceNorm3d(hidden)
        self.norm2 = nn.InstanceNorm3d(hidden)

    def forward(self, x):
        x = F.relu(self.norm1(self.conv1(x)))
        x = F.relu(self.norm2(self.conv2(x)))
        x = self.conv3(x)
        return torch.sigmoid(x)


def load_case_data(case_id):
    prob_a = np.load(os.path.join(PROB_DIR_PDDCA, f"{case_id}.npz"))["probabilities"][1]
    prob_b = np.load(os.path.join(PROB_DIR_DOMAINRAND, f"{case_id}.npz"))["probabilities"][1]
    gt_img = sitk.ReadImage(os.path.join(GT_DIR, f"{case_id}.nii.gz"))
    gt = sitk.GetArrayFromImage(gt_img).astype(np.float32)

    if prob_a.shape != gt.shape or prob_b.shape != gt.shape:
        raise ValueError(
            f"MISMATCH SHAPE untuk case {case_id}: prob_a={prob_a.shape}, "
            f"prob_b={prob_b.shape}, gt={gt.shape}"
        )

    return prob_a.astype(np.float32), prob_b.astype(np.float32), gt


class SmallLRUCache:
    def __init__(self, max_size=4):
        self.max_size = max_size
        self._cache = {}
        self._order = []

    def get(self, case_id):
        if case_id in self._cache:
            self._order.remove(case_id)
            self._order.append(case_id)
            return self._cache[case_id]

        data = load_case_data(case_id)

        if len(self._cache) >= self.max_size:
            oldest = self._order.pop(0)
            del self._cache[oldest]

        self._cache[case_id] = data
        self._order.append(case_id)
        return data


def random_patch(prob_a, prob_b, gt, patch_size):
    shape = gt.shape
    pd, ph, pw = patch_size

    if np.random.rand() < 0.7 and gt.sum() > 0:
        coords = np.array(np.where(gt > 0))
        idx = np.random.randint(coords.shape[1])
        cz, cy, cx = coords[:, idx]
    else:
        cz = np.random.randint(0, shape[0])
        cy = np.random.randint(0, shape[1])
        cx = np.random.randint(0, shape[2])

    def clamp_start(c, size, dim_size):
        start = c - size // 2
        start = max(0, min(start, dim_size - size))
        return start

    z0 = clamp_start(cz, pd, shape[0]) if shape[0] >= pd else 0
    y0 = clamp_start(cy, ph, shape[1]) if shape[1] >= ph else 0
    x0 = clamp_start(cx, pw, shape[2]) if shape[2] >= pw else 0

    def crop_pad(arr):
        z1, y1, x1 = min(z0 + pd, shape[0]), min(y0 + ph, shape[1]), min(x0 + pw, shape[2])
        patch = arr[z0:z1, y0:y1, x0:x1]
        pad_z, pad_y, pad_x = pd - patch.shape[0], ph - patch.shape[1], pw - patch.shape[2]
        if pad_z > 0 or pad_y > 0 or pad_x > 0:
            patch = np.pad(patch, ((0, pad_z), (0, pad_y), (0, pad_x)), mode="constant")
        return patch

    return crop_pad(prob_a), crop_pad(prob_b), crop_pad(gt)


def dice_bce_loss(pred, target, eps=1e-6):
    pred_flat = pred.view(pred.shape[0], -1)
    target_flat = target.view(target.shape[0], -1)

    intersection = (pred_flat * target_flat).sum(dim=1)
    dice = 1 - (2 * intersection + eps) / (pred_flat.sum(dim=1) + target_flat.sum(dim=1) + eps)

    bce = F.binary_cross_entropy(pred_flat.clamp(1e-6, 1 - 1e-6), target_flat)

    return dice.mean() + bce


def main():
    with open(VAL_CASES_FILE) as f:
        case_ids = [line.strip() for line in f if line.strip()]

    print(f"Verifikasi {len(case_ids)} kasus BERSIH (tanpa leakage)...")
    valid_case_ids = []
    for cid in case_ids:
        try:
            prob_a, prob_b, gt = load_case_data(cid)
            print(f"  OK: {cid}  shape={gt.shape}  GT voxel count={int(gt.sum())}")
            valid_case_ids.append(cid)
            del prob_a, prob_b, gt
        except FileNotFoundError as e:
            print(f"  SKIP {cid}: {e}")

    if len(valid_case_ids) == 0:
        raise RuntimeError("Tidak ada data yang berhasil dimuat -- cek path PROB_DIR_* dan GT_DIR.")

    print(f"\n{len(valid_case_ids)} kasus BERSIH akan dipakai untuk training (lazy-loaded per iterasi).")
    if len(valid_case_ids) != 27:
        print(f"PERINGATAN: jumlah kasus ({len(valid_case_ids)}) tidak sama dengan 27 yang diharapkan -- "
              f"cek val_fold0_cases_BERSIH.txt dan pastikan tidak ada yang salah.")

    cache = SmallLRUCache(max_size=4)

    model = SpatialFusionModule(in_channels=2, hidden=16).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    print(f"\nMulai training modul fusi BERSIH ({NUM_ITERATIONS} iterasi, device={DEVICE})...")
    model.train()

    for it in range(NUM_ITERATIONS):
        batch_a, batch_b, batch_gt = [], [], []
        for _ in range(BATCH_SIZE):
            cid = valid_case_ids[np.random.randint(len(valid_case_ids))]
            prob_a, prob_b, gt = cache.get(cid)
            pa, pb, pg = random_patch(prob_a, prob_b, gt, PATCH_SIZE)
            batch_a.append(pa)
            batch_b.append(pb)
            batch_gt.append(pg)

        x_a = torch.from_numpy(np.stack(batch_a))[:, None].to(DEVICE)
        x_b = torch.from_numpy(np.stack(batch_b))[:, None].to(DEVICE)
        x = torch.cat([x_a, x_b], dim=1)
        y = torch.from_numpy(np.stack(batch_gt))[:, None].to(DEVICE)

        pred = model(x)
        loss = dice_bce_loss(pred, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if (it + 1) % 100 == 0:
            print(f"  Iter {it+1}/{NUM_ITERATIONS}  loss={loss.item():.4f}")

    torch.save(model.state_dict(), CHECKPOINT_OUT)
    print(f"\nSELESAI. Model fusi BERSIH tersimpan di: {CHECKPOINT_OUT}")


if __name__ == "__main__":
    main()