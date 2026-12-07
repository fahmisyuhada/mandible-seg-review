"""
train_fusion_module_gated.py
================================
Versi INTERPRETABLE dari modul fusi Tahap 1 -- alih-alih CNN
mengeluarkan probabilitas akhir langsung (black box), CNN ini
mengeluarkan SATU PETA BOBOT w(x) per voxel, lalu kombinasi akhir
dihitung eksplisit sebagai convex combination:

    prob_final(x) = w(x) * prob_PDDCA(x) + (1 - w(x)) * prob_DomainRand(x)

w(x) = 1  -> voxel itu sepenuhnya mengandalkan model PDDCA
w(x) = 0  -> voxel itu sepenuhnya mengandalkan model Domain-Randomized
w(x) = 0.5 -> rata-rata sama seperti weighted ensemble w=0.5 sebelumnya

KEUNTUNGAN dibanding versi black-box (train_fusion_module.py):
    1. w(x) itu SENDIRI adalah peta explainability -- tidak perlu
       teknik interpretasi tambahan.
    2. Output selalu convex combination dari kedua model dasar --
       tidak bisa menghasilkan nilai di luar rentang prediksi
       keduanya, lebih aman/mudah dipertanggungjawabkan.

Data training, protokol lazy-loading, dan sumber data (32 kasus
validation fold-0 Combined) SAMA PERSIS dengan train_fusion_module.py
-- Wallner-Egger tetap tidak disentuh sampai evaluasi akhir.

Cara pakai:
    python train_fusion_module_gated.py
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import SimpleITK as sitk

VAL_CASES_FILE = "val_fold0_cases.txt"
PROB_DIR_PDDCA = "output_prob_pddca_valfold0"
PROB_DIR_DOMAINRAND = "output_prob_domainrand_valfold0"
GT_DIR = "nnUNet_raw/Dataset003_MandibleCombined/labelsTr"

PATCH_SIZE = (32, 128, 128)
NUM_ITERATIONS = 3000
BATCH_SIZE = 4
LR = 1e-3
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CHECKPOINT_OUT = "fusion_module_gated_ct.pt"


class GatedSpatialFusionModule(nn.Module):
    """
    Input: concat(prob_pddca, prob_domainrand, CT_intensity) -> 3 channel
    Output layer terakhir: SATU channel bobot w(x) in [0,1] (sigmoid)

    PERUBAHAN PENTING dari versi sebelumnya: CT intensity ditambahkan
    sebagai kanal input ketiga. Versi sebelumnya (hanya 2 kanal
    probabilitas) terbukti KOLAPS jadi bobot nyaris konstan (mean_w
    range cuma 0.468-0.470 di 10 pasien sangat berbeda) -- diduga
    karena jaringan tidak punya cukup sinyal spasial/anatomis untuk
    membedakan lokasi. CT intensity memberi konteks tekstur/densitas
    tulang asli yang jauh lebih informatif untuk keputusan spasial ini.
    """
    def __init__(self, hidden=16):
        super().__init__()
        self.conv1 = nn.Conv3d(3, hidden, kernel_size=3, padding=1)
        self.conv2 = nn.Conv3d(hidden, hidden, kernel_size=3, padding=1)
        self.conv3 = nn.Conv3d(hidden, 1, kernel_size=1)
        self.norm1 = nn.InstanceNorm3d(hidden)
        self.norm2 = nn.InstanceNorm3d(hidden)

    def forward(self, prob_a, prob_b, ct):
        x = torch.cat([prob_a, prob_b, ct], dim=1)
        x = F.relu(self.norm1(self.conv1(x)))
        x = F.relu(self.norm2(self.conv2(x)))
        w = torch.sigmoid(self.conv3(x))          # (B,1,D,H,W), bobot ke model A (PDDCA)

        prob_final = w * prob_a + (1 - w) * prob_b
        return prob_final, w


IMAGES_DIR = "nnUNet_raw/Dataset003_MandibleCombined/imagesTr"


def load_case_data(case_id):
    prob_a = np.load(os.path.join(PROB_DIR_PDDCA, f"{case_id}.npz"))["probabilities"][1]
    prob_b = np.load(os.path.join(PROB_DIR_DOMAINRAND, f"{case_id}.npz"))["probabilities"][1]
    gt_img = sitk.ReadImage(os.path.join(GT_DIR, f"{case_id}.nii.gz"))
    gt = sitk.GetArrayFromImage(gt_img).astype(np.float32)

    ct_img = sitk.ReadImage(os.path.join(IMAGES_DIR, f"{case_id}_0000.nii.gz"))
    ct = sitk.GetArrayFromImage(ct_img).astype(np.float32)
    # Normalisasi CT sederhana (bone window, konsisten dengan skrip visualisasi
    # sebelumnya) supaya rentang nilainya sebanding dengan probabilitas [0,1]
    ct = np.clip(ct, -200, 1500)
    ct = (ct - (-200)) / (1500 - (-200))

    if prob_a.shape != gt.shape or prob_b.shape != gt.shape or ct.shape != gt.shape:
        raise ValueError(
            f"MISMATCH SHAPE untuk case {case_id}: prob_a={prob_a.shape}, "
            f"prob_b={prob_b.shape}, ct={ct.shape}, gt={gt.shape}"
        )

    return prob_a.astype(np.float32), prob_b.astype(np.float32), ct.astype(np.float32), gt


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


def random_patch(prob_a, prob_b, ct, gt, patch_size):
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
        return max(0, min(start, dim_size - size)) if dim_size >= size else 0

    z0 = clamp_start(cz, pd, shape[0])
    y0 = clamp_start(cy, ph, shape[1])
    x0 = clamp_start(cx, pw, shape[2])

    def crop_pad(arr):
        z1, y1, x1 = min(z0 + pd, shape[0]), min(y0 + ph, shape[1]), min(x0 + pw, shape[2])
        patch = arr[z0:z1, y0:y1, x0:x1]
        pad_z, pad_y, pad_x = pd - patch.shape[0], ph - patch.shape[1], pw - patch.shape[2]
        if pad_z > 0 or pad_y > 0 or pad_x > 0:
            patch = np.pad(patch, ((0, pad_z), (0, pad_y), (0, pad_x)), mode="constant")
        return patch

    return crop_pad(prob_a), crop_pad(prob_b), crop_pad(ct), crop_pad(gt)


def dice_bce_loss(pred, target, eps=1e-6):
    pred_flat = pred.reshape(pred.shape[0], -1)
    target_flat = target.reshape(target.shape[0], -1)
    intersection = (pred_flat * target_flat).sum(dim=1)
    dice = 1 - (2 * intersection + eps) / (pred_flat.sum(dim=1) + target_flat.sum(dim=1) + eps)
    bce = F.binary_cross_entropy(pred_flat.clamp(1e-6, 1 - 1e-6), target_flat)
    return dice.mean() + bce


def main():
    with open(VAL_CASES_FILE) as f:
        case_ids = [line.strip() for line in f if line.strip()]

    print(f"Verifikasi {len(case_ids)} kasus...")
    valid_case_ids = []
    for cid in case_ids:
        try:
            pa, pb, ct, gt = load_case_data(cid)
            valid_case_ids.append(cid)
            del pa, pb, ct, gt
        except FileNotFoundError as e:
            print(f"  SKIP {cid}: {e}")
    print(f"{len(valid_case_ids)} kasus valid.")

    cache = SmallLRUCache(max_size=4)
    model = GatedSpatialFusionModule(hidden=16).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    print(f"\nMulai training modul fusi gated+CT ({NUM_ITERATIONS} iterasi, device={DEVICE})...")
    model.train()

    for it in range(NUM_ITERATIONS):
        batch_a, batch_b, batch_ct, batch_gt = [], [], [], []
        for _ in range(BATCH_SIZE):
            cid = valid_case_ids[np.random.randint(len(valid_case_ids))]
            prob_a, prob_b, ct, gt = cache.get(cid)
            pa, pb, pc, pg = random_patch(prob_a, prob_b, ct, gt, PATCH_SIZE)
            batch_a.append(pa)
            batch_b.append(pb)
            batch_ct.append(pc)
            batch_gt.append(pg)

        x_a = torch.from_numpy(np.stack(batch_a))[:, None].to(DEVICE)
        x_b = torch.from_numpy(np.stack(batch_b))[:, None].to(DEVICE)
        x_ct = torch.from_numpy(np.stack(batch_ct))[:, None].to(DEVICE)
        y = torch.from_numpy(np.stack(batch_gt))[:, None].to(DEVICE)

        pred, w = model(x_a, x_b, x_ct)
        loss = dice_bce_loss(pred, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if (it + 1) % 100 == 0:
            print(f"  Iter {it+1}/{NUM_ITERATIONS}  loss={loss.item():.4f}  "
                  f"mean_w={w.mean().item():.3f}  std_w={w.std().item():.3f}")

    torch.save(model.state_dict(), CHECKPOINT_OUT)
    print(f"\nSELESAI. Model fusi gated+CT tersimpan di: {CHECKPOINT_OUT}")


if __name__ == "__main__":
    main()