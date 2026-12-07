"""
train_fusion_module_BERSIH_v2.py
====================================
VERSI DIPERBAIKI -- mengatasi temuan bahwa sanity check 1-patch
sebelumnya TIDAK CUKUP (seed bisa lolos sanity check tapi tetap gagal
generalisasi, seperti terjadi pada seed=1: sanity 93% tapi Wallner
cuma 22.67%).

Perbaikan: dari 27 kasus bersih, SISIHKAN 4 kasus sebagai validasi
INTERNAL (tidak pernah dipakai untuk update gradient), evaluasi
FULL-VOLUME DSC pada keempatnya setelah training, dan syaratkan
rata-rata >= 70% pada whole-volume (bukan cuma 1 patch) sebelum model
diterima sebagai "konvergen".

Cara pakai:
    python train_fusion_module_BERSIH_v2.py --seed 0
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

N_INTERNAL_VAL = 4          # jumlah kasus disisihkan untuk validasi internal
INTERNAL_VAL_THRESHOLD = 0.70  # ambang FULL-VOLUME DSC, jauh lebih ketat dari sanity check lama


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
        return torch.sigmoid(self.conv3(x))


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
        pad = (pd - patch.shape[0], ph - patch.shape[1], pw - patch.shape[2])
        if any(p > 0 for p in pad):
            patch = np.pad(patch, ((0, pad[0]), (0, pad[1]), (0, pad[2])), mode="constant")
        return patch

    return crop_pad(prob_a), crop_pad(prob_b), crop_pad(gt)


def dice_bce_loss(pred, target, eps=1e-6):
    pred_flat, target_flat = pred.view(pred.shape[0], -1), target.view(target.shape[0], -1)
    intersection = (pred_flat * target_flat).sum(dim=1)
    dice = 1 - (2 * intersection + eps) / (pred_flat.sum(dim=1) + target_flat.sum(dim=1) + eps)
    bce = F.binary_cross_entropy(pred_flat.clamp(1e-6, 1 - 1e-6), target_flat)
    return dice.mean() + bce


def evaluasi_full_volume_dsc(model, case_id, device_asli):
    """Evaluasi DSC pada SELURUH volume (bukan cuma 1 patch) -- jauh lebih
    representatif untuk mendeteksi generalisasi buruk.

    PENTING: dijalankan di CPU, BUKAN GPU -- volume penuh (terutama kasus
    SegRap 1024x1024) jauh lebih besar dari patch training (32x128x128) dan
    menyebabkan CUDA OOM kalau tetap di GPU, apalagi memori GPU dari proses
    training belum sempat dibersihkan sepenuhnya."""
    prob_a, prob_b, gt = load_case_data(case_id)

    model_cpu = model.to("cpu")
    model_cpu.eval()
    with torch.no_grad():
        x_a = torch.from_numpy(prob_a)[None, None].to("cpu")
        x_b = torch.from_numpy(prob_b)[None, None].to("cpu")
        x = torch.cat([x_a, x_b], dim=1)
        pred = model_cpu(x)[0, 0].numpy()
    pred_mask = (pred > 0.5).astype(np.float32)
    intersection = (pred_mask * gt).sum()
    dice = (2 * intersection) / (pred_mask.sum() + gt.sum() + 1e-6)

    model.to(device_asli)  # kembalikan model ke device semula (jaga-jaga kalau dipakai lagi)
    model.train()
    return dice


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    seed = args.seed

    print(f"=== Training modul fusi V2 (validasi internal proper) seed={seed} ===")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)

    checkpoint_out = f"fusion_module_V2_seed{seed}.pt"

    with open(VAL_CASES_FILE) as f:
        all_cases = [line.strip() for line in f if line.strip()]

    valid_cases = []
    for cid in all_cases:
        try:
            load_case_data(cid)
            valid_cases.append(cid)
        except FileNotFoundError:
            print(f"  SKIP {cid}: tidak ditemukan")

    # PENTING: split TETAP (bukan acak per-seed) supaya semua seed dinilai
    # dengan kasus validasi internal yang SAMA -- adil untuk dibandingkan
    rng_split = np.random.default_rng(999)  # seed TETAP, terpisah dari seed training
    shuffled = valid_cases.copy()
    rng_split.shuffle(shuffled)
    internal_val_cases = shuffled[:N_INTERNAL_VAL]
    train_cases = shuffled[N_INTERNAL_VAL:]

    print(f"Kasus TRAINING ({len(train_cases)}): {train_cases}")
    print(f"Kasus VALIDASI INTERNAL ({len(internal_val_cases)}, TIDAK dipakai training): {internal_val_cases}")

    cache = SmallLRUCache(max_size=2)
    model = SpatialFusionModule(in_channels=2, hidden=16).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    model.train()
    for it in range(NUM_ITERATIONS):
        batch_a, batch_b, batch_gt = [], [], []
        for _ in range(BATCH_SIZE):
            cid = train_cases[rng.integers(len(train_cases))]
            prob_a, prob_b, gt = cache.get(cid)
            pa, pb, pg = random_patch(prob_a, prob_b, gt, PATCH_SIZE, rng)
            batch_a.append(pa); batch_b.append(pb); batch_gt.append(pg)

        x_a = torch.from_numpy(np.stack(batch_a))[:, None].to(DEVICE)
        x_b = torch.from_numpy(np.stack(batch_b))[:, None].to(DEVICE)
        x = torch.cat([x_a, x_b], dim=1)
        y = torch.from_numpy(np.stack(batch_gt))[:, None].to(DEVICE)

        pred = model(x)
        loss = dice_bce_loss(pred, y)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        if (it + 1) % 500 == 0:
            print(f"  [seed={seed}] Iter {it+1}/{NUM_ITERATIONS}  loss={loss.item():.4f}")

    torch.save(model.state_dict(), checkpoint_out)
    print(f"SELESAI seed={seed}. Tersimpan di: {checkpoint_out}")

    # Bersihkan cache GPU dari training sebelum evaluasi full-volume
    del x_a, x_b, x, y, pred
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"\nVALIDASI INTERNAL (full-volume DSC, kasus TIDAK PERNAH dilihat training):")
    dsc_scores = []
    for cid in internal_val_cases:
        dsc = evaluasi_full_volume_dsc(model, cid, DEVICE)
        dsc_scores.append(dsc)
        print(f"  {cid}: DSC={dsc*100:.1f}%")

    mean_val_dsc = np.mean(dsc_scores)
    print(f"\nRata-rata validasi internal: {mean_val_dsc*100:.1f}%  (ambang: {INTERNAL_VAL_THRESHOLD*100:.0f}%)")
    if mean_val_dsc < INTERNAL_VAL_THRESHOLD:
        print(f"  !!! GAGAL VALIDASI INTERNAL -- model ini TIDAK KONVERGEN dengan baik, JANGAN dipakai.")
        print(f"  !!! Coba seed lain.")
    else:
        print(f"  >>> LOLOS validasi internal -- model ini layak dievaluasi ke Wallner-Egger.")


if __name__ == "__main__":
    main()