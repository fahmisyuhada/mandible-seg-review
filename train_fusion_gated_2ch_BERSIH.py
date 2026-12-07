"""
train_fusion_gated_2ch_BERSIH.py
====================================
Retrain varian INTERPRETABLE (gated) 2-channel dari modul fusi --
final layer memprediksi bobot w(x), fused output = konveks
kombinasi w*p_A + (1-w)*p_B -- dengan 27 kasus BERSIH (tanpa leakage
B.2), plus pengamanan yang sudah terbukti perlu dari eksperimen
modul fusi utama (gradient clipping + sanity check + kontrol seed).

Cara pakai:
    python train_fusion_gated_2ch_BERSIH.py --seed 0
"""

import os
import argparse
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import SimpleITK as sitk

VAL_CASES_FILE = "val_fold0_cases_BERSIH.txt"
PROB_DIR_PDDCA = "output_prob_pddca_valfold0"
PROB_DIR_DOMAINRAND = "output_prob_domainrand_valfold0"
GT_DIR = "nnUNet_raw/Dataset003_MandibleCombined/labelsTr"

PATCH_SIZE = (32, 128, 128)
NUM_ITERATIONS = 3000
BATCH_SIZE = 4
LR = 1e-3
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SANITY_THRESHOLD = 0.5


class GatedFusionModule2ch(nn.Module):
    """Varian interpretable 2-channel: input HANYA [p_A, p_B], output w(x) in [0,1].
    Fused probability dihitung TERPISAH di luar forward(): w*p_A + (1-w)*p_B."""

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
        w = torch.sigmoid(self.conv3(x))
        return w


def load_case_data(case_id):
    prob_a = np.load(os.path.join(PROB_DIR_PDDCA, f"{case_id}.npz"))["probabilities"][1]
    prob_b = np.load(os.path.join(PROB_DIR_DOMAINRAND, f"{case_id}.npz"))["probabilities"][1]
    gt_img = sitk.ReadImage(os.path.join(GT_DIR, f"{case_id}.nii.gz"))
    gt = sitk.GetArrayFromImage(gt_img).astype(np.float32)
    if prob_a.shape != gt.shape or prob_b.shape != gt.shape:
        raise ValueError(f"MISMATCH SHAPE untuk case {case_id}")
    return prob_a.astype(np.float32), prob_b.astype(np.float32), gt


class SmallLRUCache:
    def __init__(self, max_size=2):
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


def random_patch(prob_a, prob_b, gt, patch_size, rng):
    shape = gt.shape
    pd, ph, pw = patch_size
    if rng.random() < 0.7 and gt.sum() > 0:
        coords = np.array(np.where(gt > 0))
        idx = rng.integers(coords.shape[1])
        cz, cy, cx = coords[:, idx]
    else:
        cz, cy, cx = rng.integers(0, shape[0]), rng.integers(0, shape[1]), rng.integers(0, shape[2])

    def clamp_start(c, size, dim_size):
        return max(0, min(c - size // 2, dim_size - size))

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
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    seed = args.seed

    print(f"=== Training GATED 2-channel (BERSIH) dengan seed={seed} ===")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)

    checkpoint_out = f"fusion_gated_2ch_BERSIH_seed{seed}.pt"

    with open(VAL_CASES_FILE) as f:
        case_ids = [line.strip() for line in f if line.strip()]

    valid_case_ids = []
    for cid in case_ids:
        try:
            load_case_data(cid)
            valid_case_ids.append(cid)
        except FileNotFoundError:
            print(f"  SKIP {cid}: file tidak ditemukan")
    print(f"{len(valid_case_ids)} kasus akan dipakai untuk training.")

    cache = SmallLRUCache(max_size=2)
    model = GatedFusionModule2ch(in_channels=2, hidden=16).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    model.train()
    for it in range(NUM_ITERATIONS):
        batch_a, batch_b, batch_gt = [], [], []
        for _ in range(BATCH_SIZE):
            cid = valid_case_ids[rng.integers(len(valid_case_ids))]
            prob_a, prob_b, gt = cache.get(cid)
            pa, pb, pg = random_patch(prob_a, prob_b, gt, PATCH_SIZE, rng)
            batch_a.append(pa)
            batch_b.append(pb)
            batch_gt.append(pg)

        x_a = torch.from_numpy(np.stack(batch_a))[:, None].to(DEVICE)
        x_b = torch.from_numpy(np.stack(batch_b))[:, None].to(DEVICE)
        x = torch.cat([x_a, x_b], dim=1)
        y = torch.from_numpy(np.stack(batch_gt))[:, None].to(DEVICE)

        w = model(x)
        pred = w * x_a + (1 - w) * x_b  # konveks kombinasi -- INTI perbedaan dari modul fusi unconstrained
        loss = dice_bce_loss(pred, y)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        if (it + 1) % 500 == 0:
            print(f"  [seed={seed}] Iter {it+1}/{NUM_ITERATIONS}  loss={loss.item():.4f}")

    torch.save(model.state_dict(), checkpoint_out)
    print(f"SELESAI seed={seed}. Tersimpan di: {checkpoint_out}")

    # Sanity check, sama seperti modul fusi utama -- WAJIB setelah temuan instabilitas sebelumnya
    model.eval()
    with torch.no_grad():
        cid_cek = valid_case_ids[0]
        prob_a, prob_b, gt = load_case_data(cid_cek)
        pa, pb, pg = random_patch(prob_a, prob_b, gt, PATCH_SIZE, rng)
        x_a = torch.from_numpy(pa)[None, None].to(DEVICE)
        x_b = torch.from_numpy(pb)[None, None].to(DEVICE)
        x_cek = torch.cat([x_a, x_b], dim=1)
        w_cek = model(x_cek)
        pred_cek = (w_cek * x_a + (1 - w_cek) * x_b)[0, 0].cpu().numpy()
        pred_mask_cek = (pred_cek > 0.5).astype(np.float32)
        intersection = (pred_mask_cek * pg).sum()
        dice_cek = (2 * intersection) / (pred_mask_cek.sum() + pg.sum() + 1e-6)
        print(f"SANITY CHECK ({cid_cek}): DSC={dice_cek*100:.1f}%")
        if dice_cek < SANITY_THRESHOLD:
            print(f"  !!! PERINGATAN: training GAGAL/COLLAPSE -- pertimbangkan seed lain.")


if __name__ == "__main__":
    main()