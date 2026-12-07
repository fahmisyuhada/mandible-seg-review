"""
train_fusion_gated_3ch_BERSIH.py
====================================
Retrain varian INTERPRETABLE (gated) 3-channel -- input [p_A, p_B, CT]
-- dengan 27 kasus bersih.

PENTING: skrip ini butuh akses ke citra CT asli untuk 27 kasus training.
Sesuaikan CT_DIR di bawah kalau lokasinya berbeda dari asumsi.

Cara pakai:
    python train_fusion_gated_3ch_BERSIH.py --seed 0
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
CT_DIR = "nnUNet_raw/Dataset003_MandibleCombined/imagesTr"  # SESUAIKAN -- file: {case_id}_0000.nii.gz

PATCH_SIZE = (32, 128, 128)
NUM_ITERATIONS = 3000
BATCH_SIZE = 4
LR = 1e-3
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CT_WINDOW_LEVEL = 500
CT_WINDOW_WIDTH = 1800


class GatedFusionModule3ch(nn.Module):
    def __init__(self, in_channels=3, hidden=16):
        super().__init__()
        self.conv1 = nn.Conv3d(in_channels, hidden, kernel_size=3, padding=1)
        self.conv2 = nn.Conv3d(hidden, hidden, kernel_size=3, padding=1)
        self.conv3 = nn.Conv3d(hidden, 1, kernel_size=1)
        self.norm1 = nn.InstanceNorm3d(hidden)
        self.norm2 = nn.InstanceNorm3d(hidden)

    def forward(self, x):
        x = F.relu(self.norm1(self.conv1(x)))
        x = F.relu(self.norm2(self.conv2(x)))
        return torch.sigmoid(self.conv3(x))


def normalisasi_ct(ct_array):
    lo = CT_WINDOW_LEVEL - CT_WINDOW_WIDTH / 2
    hi = CT_WINDOW_LEVEL + CT_WINDOW_WIDTH / 2
    ct_clipped = np.clip(ct_array, lo, hi)
    return ((ct_clipped - lo) / (hi - lo)).astype(np.float32)


def load_case_data(case_id):
    prob_a = np.load(os.path.join(PROB_DIR_PDDCA, f"{case_id}.npz"))["probabilities"][1]
    prob_b = np.load(os.path.join(PROB_DIR_DOMAINRAND, f"{case_id}.npz"))["probabilities"][1]
    gt_img = sitk.ReadImage(os.path.join(GT_DIR, f"{case_id}.nii.gz"))
    gt = sitk.GetArrayFromImage(gt_img).astype(np.float32)

    ct_img = sitk.ReadImage(os.path.join(CT_DIR, f"{case_id}_0000.nii.gz"))
    ct = normalisasi_ct(sitk.GetArrayFromImage(ct_img))

    if prob_a.shape != gt.shape or prob_b.shape != gt.shape or ct.shape != gt.shape:
        raise ValueError(f"MISMATCH SHAPE untuk case {case_id}")
    return prob_a.astype(np.float32), prob_b.astype(np.float32), ct, gt


class SmallLRUCache:
    def __init__(self, max_size=2):
        self.max_size = max_size
        self._cache, self._order = {}, []

    def get(self, case_id):
        if case_id in self._cache:
            self._order.remove(case_id)
            self._order.append(case_id)
            return self._cache[case_id]
        data = load_case_data(case_id)
        if len(self._cache) >= self.max_size:
            del self._cache[self._order.pop(0)]
        self._cache[case_id] = data
        self._order.append(case_id)
        return data


def random_patch(prob_a, prob_b, ct, gt, patch_size, rng):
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
        pad = (pd - patch.shape[0], ph - patch.shape[1], pw - patch.shape[2])
        if any(p > 0 for p in pad):
            patch = np.pad(patch, ((0, pad[0]), (0, pad[1]), (0, pad[2])), mode="constant")
        return patch

    return crop_pad(prob_a), crop_pad(prob_b), crop_pad(ct), crop_pad(gt)


def dice_bce_loss(pred, target, eps=1e-6):
    pred_flat, target_flat = pred.view(pred.shape[0], -1), target.view(target.shape[0], -1)
    intersection = (pred_flat * target_flat).sum(dim=1)
    dice = 1 - (2 * intersection + eps) / (pred_flat.sum(dim=1) + target_flat.sum(dim=1) + eps)
    bce = F.binary_cross_entropy(pred_flat.clamp(1e-6, 1 - 1e-6), target_flat)
    return dice.mean() + bce


def evaluasi_full_volume_dsc(model, case_id, device_asli):
    prob_a, prob_b, ct, gt = load_case_data(case_id)
    model_cpu = model.to("cpu")
    model_cpu.eval()
    with torch.no_grad():
        x_a = torch.from_numpy(prob_a)[None, None].to("cpu")
        x_b = torch.from_numpy(prob_b)[None, None].to("cpu")
        x_c = torch.from_numpy(ct)[None, None].to("cpu")
        x = torch.cat([x_a, x_b, x_c], dim=1)
        w = model_cpu(x)
        pred = (w * x_a + (1 - w) * x_b)[0, 0].numpy()
    pred_mask = (pred > 0.5).astype(np.float32)
    intersection = (pred_mask * gt).sum()
    dice = (2 * intersection) / (pred_mask.sum() + gt.sum() + 1e-6)
    model.to(device_asli)
    model.train()
    return dice


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    seed = args.seed

    print(f"=== Training GATED 3-channel (BERSIH) dengan seed={seed} ===")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)

    checkpoint_out = f"fusion_gated_3ch_BERSIH_seed{seed}.pt"

    with open(VAL_CASES_FILE) as f:
        all_cases = [line.strip() for line in f if line.strip()]

    valid_cases = []
    for cid in all_cases:
        try:
            load_case_data(cid)
            valid_cases.append(cid)
        except FileNotFoundError as e:
            print(f"  SKIP {cid}: {e}")

    rng_split = np.random.default_rng(999)
    shuffled = valid_cases.copy()
    rng_split.shuffle(shuffled)
    internal_val_cases = shuffled[:4]
    train_cases = shuffled[4:]

    print(f"Kasus TRAINING ({len(train_cases)})")
    print(f"Kasus VALIDASI INTERNAL ({len(internal_val_cases)}): {internal_val_cases}")

    cache = SmallLRUCache(max_size=2)
    model = GatedFusionModule3ch(in_channels=3, hidden=16).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    model.train()
    for it in range(NUM_ITERATIONS):
        batch_a, batch_b, batch_c, batch_gt = [], [], [], []
        for _ in range(BATCH_SIZE):
            cid = train_cases[rng.integers(len(train_cases))]
            prob_a, prob_b, ct, gt = cache.get(cid)
            pa, pb, pc, pg = random_patch(prob_a, prob_b, ct, gt, PATCH_SIZE, rng)
            batch_a.append(pa); batch_b.append(pb); batch_c.append(pc); batch_gt.append(pg)

        x_a = torch.from_numpy(np.stack(batch_a))[:, None].to(DEVICE)
        x_b = torch.from_numpy(np.stack(batch_b))[:, None].to(DEVICE)
        x_c = torch.from_numpy(np.stack(batch_c))[:, None].to(DEVICE)
        x = torch.cat([x_a, x_b, x_c], dim=1)
        y = torch.from_numpy(np.stack(batch_gt))[:, None].to(DEVICE)

        w = model(x)
        pred = w * x_a + (1 - w) * x_b
        loss = dice_bce_loss(pred, y)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        if (it + 1) % 500 == 0:
            print(f"  [seed={seed}] Iter {it+1}/{NUM_ITERATIONS}  loss={loss.item():.4f}")

    torch.save(model.state_dict(), checkpoint_out)
    print(f"SELESAI seed={seed}. Tersimpan di: {checkpoint_out}")

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"\nVALIDASI INTERNAL (full-volume DSC):")
    dsc_scores = []
    for cid in internal_val_cases:
        dsc = evaluasi_full_volume_dsc(model, cid, DEVICE)
        dsc_scores.append(dsc)
        print(f"  {cid}: DSC={dsc*100:.1f}%")

    mean_val_dsc = np.mean(dsc_scores)
    print(f"\nRata-rata validasi internal: {mean_val_dsc*100:.1f}%  (ambang: 70%)")
    if mean_val_dsc < 0.70:
        print(f"  !!! GAGAL VALIDASI INTERNAL -- coba seed lain.")
    else:
        print(f"  >>> LOLOS validasi internal.")


if __name__ == "__main__":
    main()