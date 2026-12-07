"""
MSA-Loss-3D (versi sederhana) untuk eksplorasi cepat.
Grup yang diaktifkan: Dice-Imbalance + Boundary-HD95 + Hard Example Mining
Grup yang di-nonaktifkan sementara: Surface Loss (SDF), Shape Prior (atlas)
-> akan ditambahkan di iterasi berikutnya setelah baseline hasil terkumpul.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MSALoss3DSimple(nn.Module):
    def __init__(
        self,
        alpha: float = 0.30,
        beta: float = 0.70,
        gamma: float = 0.75,
        max_pos_weight: float = 6.0,
        far_radius: int = 5,
        hem_ratio: float = 0.10,
        w1: float = 0.35,   # Focal Tversky
        w2: float = 0.20,   # Weighted BCE
        w3: float = 0.15,   # Boundary Dice
        w4: float = 0.10,   # Far FP Penalty
        w6: float = 0.05,   # Hard Example Mining
        eps: float = 1e-7,
    ):
        super().__init__()
        self.alpha, self.beta, self.gamma = alpha, beta, gamma
        self.max_pos_weight = max_pos_weight
        self.far_radius = far_radius
        self.hem_ratio = hem_ratio
        self.w1, self.w2, self.w3, self.w4, self.w6 = w1, w2, w3, w4, w6
        self.eps = eps

    def _dilate3d(self, mask, radius):
        ksize = 2 * radius + 1
        return F.max_pool3d(mask, kernel_size=ksize, stride=1, padding=radius)

    def _erode3d(self, mask, radius):
        ksize = 2 * radius + 1
        return -F.max_pool3d(-mask, kernel_size=ksize, stride=1, padding=radius)

    def _get_boundary3d(self, mask):
        mask = (mask > 0.5).float()
        return torch.clamp(self._dilate3d(mask, 1) - self._erode3d(mask, 1), 0.0, 1.0)

    def _gradient_magnitude_3d(self, x):
        gx = F.pad(x[:, :, :, :, 2:] - x[:, :, :, :, :-2], (1, 1, 0, 0, 0, 0))
        gy = F.pad(x[:, :, :, 2:, :] - x[:, :, :, :-2, :], (0, 0, 1, 1, 0, 0))
        gz = F.pad(x[:, :, 2:, :, :] - x[:, :, :-2, :, :], (0, 0, 0, 0, 1, 1))
        return torch.sqrt(gx ** 2 + gy ** 2 + gz ** 2 + self.eps)

    def _focal_tversky_loss(self, y_true, y_pred):
        axes = (2, 3, 4)
        tp = torch.sum(y_true * y_pred, dim=axes)
        fp = torch.sum((1.0 - y_true) * y_pred, dim=axes)
        fn = torch.sum(y_true * (1.0 - y_pred), dim=axes)
        tversky = (tp + self.eps) / (tp + self.alpha * fp + self.beta * fn + self.eps)
        return torch.pow(1.0 - tversky, 1.0 / self.gamma).mean()

    def _weighted_bce_loss(self, y_true, y_pred):
        fg = torch.sum(y_true) + self.eps
        bg = torch.sum(1.0 - y_true) + self.eps
        w_pos = torch.clamp(bg / fg, max=self.max_pos_weight)
        bce = -(w_pos * y_true * torch.log(y_pred + self.eps)
                + (1.0 - y_true) * torch.log(1.0 - y_pred + self.eps))
        return bce.mean()

    def _boundary_dice_loss(self, y_true, y_pred):
        b_true = self._get_boundary3d(y_true)
        b_pred = self._gradient_magnitude_3d(y_pred)
        b_pred = b_pred / (b_pred.amax() + self.eps)
        num = 2.0 * torch.sum(b_true * b_pred) + self.eps
        den = torch.sum(b_true) + torch.sum(b_pred) + self.eps
        return 1.0 - num / den

    def _far_fp_penalty(self, y_true, y_pred):
        d_true = self._dilate3d(y_true, self.far_radius)
        outside = y_pred * (1.0 - d_true)
        return torch.sum(outside) / (torch.sum(y_pred) + self.eps)

    def _hard_example_mining_loss(self, y_true, y_pred):
        pixel_loss = -(y_true * torch.log(y_pred + self.eps)
                        + (1.0 - y_true) * torch.log(1.0 - y_pred + self.eps))
        flat = pixel_loss.flatten()
        n_hard = max(int(flat.numel() * self.hem_ratio), 1)
        hard_losses, _ = torch.topk(flat, k=n_hard)
        return hard_losses.mean()

    def forward(self, net_output: torch.Tensor, target: torch.Tensor):
        y_pred = torch.sigmoid(net_output)
        y_pred = torch.clamp(y_pred, self.eps, 1.0 - self.eps)

        if target.dim() == net_output.dim() - 1:
            target = target.unsqueeze(1)
        y_true = target.float()
        # nnU-Net kadang mengirim label dengan nilai ignore (-1) -- amankan
        y_true = torch.clamp(y_true, 0.0, 1.0)

        l_ft = self._focal_tversky_loss(y_true, y_pred)
        l_wbce = self._weighted_bce_loss(y_true, y_pred)
        l_bd = self._boundary_dice_loss(y_true, y_pred)
        l_fp = self._far_fp_penalty(y_true, y_pred)
        l_hem = self._hard_example_mining_loss(y_true, y_pred)

        total = (
            self.w1 * l_ft + self.w2 * l_wbce
            + self.w3 * l_bd + self.w4 * l_fp
            + self.w6 * l_hem
        )
        return total