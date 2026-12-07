"""
nnUNetTrainerMSALossFast: trainer eksplorasi cepat, 150 epoch (bukan 1000),
memakai MSALoss3DSimple.

Berdasarkan pola konvergensi 3 model sebelumnya (semua plateau di epoch 30-100),
150 epoch cukup untuk melihat tren performa sebelum commit ke training penuh.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))  # supaya bisa import msa_loss_3d_simple

import numpy as np
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper

from DATASET.MANDIBULA.msa_trainer.msa_loss_3d_simple import MSALoss3DSimple


class nnUNetTrainerMSALossFast(nnUNetTrainer):
    def __init__(self, plans, configuration, fold, dataset_json, unpack_dataset=True, device=None):
        super().__init__(plans, configuration, fold, dataset_json, unpack_dataset, device)
        self.num_epochs = 150  # dipangkas dari 1000 untuk eksplorasi cepat

    def _build_loss(self):
        loss = MSALoss3DSimple(
            alpha=0.30, beta=0.70, gamma=0.75,
            max_pos_weight=6.0, far_radius=5, hem_ratio=0.10,
            w1=0.35, w2=0.20, w3=0.15, w4=0.10, w6=0.05,
        )

        if self.enable_deep_supervision:
            deep_supervision_scales = self._get_deep_supervision_scales()
            weights = np.array([1 / (2 ** i) for i in range(len(deep_supervision_scales))])
            weights[-1] = 0
            weights = weights / weights.sum()
            loss = DeepSupervisionWrapper(loss, weights)

        return loss


class nnUNetTrainerMSALossFull(nnUNetTrainer):
    """Versi training penuh (1000 epoch) untuk hasil final yang dilaporkan di paper."""

    def _build_loss(self):
        loss = MSALoss3DSimple(
            alpha=0.30, beta=0.70, gamma=0.75,
            max_pos_weight=6.0, far_radius=5, hem_ratio=0.10,
            w1=0.35, w2=0.20, w3=0.15, w4=0.10, w6=0.05,
        )

        if self.enable_deep_supervision:
            deep_supervision_scales = self._get_deep_supervision_scales()
            weights = np.array([1 / (2 ** i) for i in range(len(deep_supervision_scales))])
            weights[-1] = 0
            weights = weights / weights.sum()
            loss = DeepSupervisionWrapper(loss, weights)

        return loss