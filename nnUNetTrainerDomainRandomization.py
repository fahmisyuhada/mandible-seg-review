"""
nnUNetTrainerDomainRandomization.py
======================================
MULTI-AXIS DOMAIN RANDOMIZATION untuk cross-dataset mandible
segmentation.

IDE INTI: setiap dataset publik (PDDCA, SegRap) adalah hasil dari
SATU konfigurasi perangkat/protokol tertentu (kalibrasi HU tertentu,
resolusi tertentu, konvensi anotasi tertentu). Model yang dilatih
hanya di konfigurasi-konfigurasi itu cenderung overfit ke
kombinasi spesifik itu, bukan belajar invarian terhadap SUMBER
VARIASI-nya sendiri.

Trainer ini mensimulasikan variasi acak di TIGA sumbu sekaligus per
sample training, membentuk semacam "banyak konfigurasi perangkat
virtual" dari data yang tersedia -- bukan cuma menambah data mentah
(yang sudah terbukti tidak selalu membantu, lihat hasil eksperimen
Combined/Combined-corrected sebelumnya), tapi memperluas RUANG VARIASI
yang model lihat selama training:

    1. Intensitas/kalibrasi HU  -> BoneWindowingTransform (sudah ada)
    2. Resolusi spasial          -> SimulateLowResolutionTransform
                                     (bawaan nnU-Net, diperkuat)
    3. Margin/konvensi anotasi   -> RandomBoundaryErosionTransform (baru)

Ketiganya diterapkan INDEPENDEN per sample per iterasi (bukan satu
kombinasi tetap), sehingga efektif model "melihat" kombinasi
konfigurasi yang jauh lebih beragam daripada jumlah dataset asli yang
tersedia.

PENTING -- perbedaan filosofis dari eksperimen sebelumnya:
    - GT correction (Dataset005 dst)      -> UBAH label secara permanen
                                              ke SATU target tetap.
    - Image-level augmentation (BoneWindow)-> sudah dicoba TERPISAH,
                                              tidak cukup untuk arah
                                              over-segmentation.
    - Trainer ini                          -> GABUNGKAN semua sumber
                                              variasi, SEMUA acak per
                                              iterasi, TIDAK ada target
                                              tetap manapun yang
                                              "dituju". Tujuannya
                                              adalah keluasan sebaran,
                                              bukan menggeser ke titik
                                              tertentu.

Cara pakai:
    1. Salin file ini SAJA (nnUNetTrainerDomainRandomization.py) ke folder
       custom trainer nnU-Net Anda -- semua transform (termasuk
       RandomBoundaryErosionTransform) sudah didefinisikan langsung di
       dalam file ini, TIDAK perlu file terpisah:
         $(python -c "import nnunetv2, os; print(os.path.join(
             os.path.dirname(nnunetv2.__file__), 'training',
             'nnUNetTrainer', 'variants', 'loss'))")
    2. Training:
         nnUNet_compile=false nohup nnUNetv2_train 010 3d_fullres 0 \\
             -p nnUNetPlans_9GB -tr nnUNetTrainerDomainRandomization \\
             > training_domain_randomization.txt 2>&1 &
"""

from typing import List
import torch
import numpy as np
from scipy.ndimage import distance_transform_edt

from batchgeneratorsv2.transforms.base.basic_transform import BasicTransform, SegOnlyTransform
from batchgeneratorsv2.transforms.utils.compose import ComposeTransforms
from batchgeneratorsv2.transforms.utils.random import RandomTransform
from batchgeneratorsv2.transforms.spatial.spatial import SpatialTransform
from batchgeneratorsv2.transforms.spatial.mirroring import MirrorTransform
from batchgeneratorsv2.transforms.intensity.gaussian_noise import GaussianNoiseTransform
from batchgeneratorsv2.transforms.noise.gaussian_blur import GaussianBlurTransform
from batchgeneratorsv2.transforms.intensity.brightness import MultiplicativeBrightnessTransform
from batchgeneratorsv2.transforms.intensity.contrast import ContrastTransform, BGContrast
from batchgeneratorsv2.transforms.spatial.low_resolution import SimulateLowResolutionTransform
from batchgeneratorsv2.transforms.intensity.gamma import GammaTransform
from batchgeneratorsv2.transforms.utils.remove_label import RemoveLabelTransform
from batchgeneratorsv2.transforms.utils.deep_supervision_downsampling import DownsampleSegForDSTransform
from batchgeneratorsv2.transforms.utils.pseudo2d import Convert3DTo2DTransform, Convert2DTo3DTransform
from batchgeneratorsv2.transforms.utils.nnunet_masking import MaskImageTransform
from batchgeneratorsv2.transforms.utils.seg_to_regions import ConvertSegmentationToRegionsTransform

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.training.nnUNetTrainer.variants.loss.bone_windowing_transform import BoneWindowingTransform


# ----------------------------------------------------------------------
# Transform 3: variasi margin/konvensi anotasi acak (sumbu ketiga)
# ----------------------------------------------------------------------

class RandomBoundaryErosionTransform(SegOnlyTransform):
    """Erosi fisik acak pada segmentation, tau ~ Uniform(0, tau_max_mm)
    per sample per iterasi. spacing_zyx WAJIB di-set sebelum dipakai
    (lihat nnUNetTrainerDomainRandomization._build_loss / setup)."""

    def __init__(self, tau_max_mm: float = 0.75, p_per_sample: float = 0.6,
                 spacing_zyx=(1.0, 1.0, 1.0)):
        super().__init__()
        self.tau_max_mm = tau_max_mm
        self.p_per_sample = p_per_sample
        self.spacing_zyx = spacing_zyx

    def get_parameters(self, **data_dict) -> dict:
        # Transform ini dipanggil PER-SAMPLE (sebelum batching), sehingga
        # segmentation berbentuk (C, Z, Y, X) -- dimensi 0 adalah CHANNEL,
        # BUKAN batch. Untuk mandible (1 kelas foreground), C biasanya 1.
        seg = data_dict["segmentation"]
        n_channels = seg.shape[0]
        apply = torch.rand(n_channels) < self.p_per_sample
        tau = torch.empty(n_channels).uniform_(0, self.tau_max_mm)
        return {"apply": apply, "tau": tau}

    def _apply_to_segmentation(self, segmentation: torch.Tensor, **params) -> torch.Tensor:
        apply = params["apply"]
        tau = params["tau"]
        seg_np = segmentation.numpy()
        out = seg_np.copy()

        for c in range(seg_np.shape[0]):
            if not apply[c]:
                continue
            t = float(tau[c])
            if t <= 1e-6:
                continue
            mask = (seg_np[c] > 0)  # (Z, Y, X) -- rank 3, sesuai spacing_zyx
            if mask.sum() == 0:
                continue
            dist_inside = distance_transform_edt(mask, sampling=self.spacing_zyx)
            out[c] = (dist_inside > t).astype(seg_np.dtype)

        return torch.from_numpy(out)


# ----------------------------------------------------------------------
# Trainer utama: gabungkan ketiga sumbu randomisasi
# ----------------------------------------------------------------------

class nnUNetTrainerDomainRandomization(nnUNetTrainer):

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 1000  # samakan dengan protokol Combined utama

    def get_training_transforms(
        self,
        patch_size, rotation_for_DA, deep_supervision_scales, mirror_axes,
        do_dummy_2d_data_aug: bool, use_mask_for_norm: List[bool] = None,
        is_cascaded: bool = False, foreground_labels=None, regions=None,
        ignore_label: int = None,
    ) -> BasicTransform:
        transforms = []

        if do_dummy_2d_data_aug:
            ignore_axes = (0,)
            transforms.append(Convert3DTo2DTransform())
            patch_size_spatial = patch_size[1:]
        else:
            patch_size_spatial = patch_size
            ignore_axes = None

        transforms.append(SpatialTransform(
            patch_size_spatial, patch_center_dist_from_border=0, random_crop=False,
            p_elastic_deform=0, p_rotation=0.2, rotation=rotation_for_DA,
            p_scaling=0.2, scaling=(0.7, 1.4), p_synchronize_scaling_across_axes=1,
            bg_style_seg_sampling=False, border_mode_seg='constant', padding_value_seg=-1,
        ))

        if do_dummy_2d_data_aug:
            transforms.append(Convert2DTo3DTransform())

        # --- SUMBU 1: intensitas/kalibrasi HU (sudah ada) ---
        transforms.append(RandomTransform(
            BoneWindowingTransform(wl_range=(350, 500), ww_range=(1500, 2500), p_per_channel=1.0),
            apply_probability=0.3
        ))
        transforms.append(RandomTransform(
            GaussianNoiseTransform(noise_variance=(0, 0.1), p_per_channel=1, synchronize_channels=True),
            apply_probability=0.1
        ))
        transforms.append(RandomTransform(
            GaussianBlurTransform(blur_sigma=(0.5, 1.), synchronize_channels=False,
                                   synchronize_axes=False, p_per_channel=0.5, benchmark=True),
            apply_probability=0.2
        ))
        transforms.append(RandomTransform(
            MultiplicativeBrightnessTransform(multiplier_range=BGContrast((0.75, 1.25)),
                                               synchronize_channels=False, p_per_channel=1),
            apply_probability=0.15
        ))
        transforms.append(RandomTransform(
            ContrastTransform(contrast_range=BGContrast((0.75, 1.25)), preserve_range=True,
                               synchronize_channels=False, p_per_channel=1),
            apply_probability=0.15
        ))

        # --- SUMBU 2: resolusi spasial, DIPERKUAT dari default nnU-Net ---
        # (default nnU-Net: scale=(0.5,1), p=0.25 -- di sini diperluas
        #  supaya rentang simulasi degradasi resolusi lebih lebar,
        #  merepresentasikan variasi protokol akuisisi lebih luas)
        transforms.append(RandomTransform(
            SimulateLowResolutionTransform(scale=(0.3, 1), synchronize_channels=False,
                                            synchronize_axes=True, ignore_axes=ignore_axes,
                                            allowed_channels=None, p_per_channel=0.5),
            apply_probability=0.35
        ))

        transforms.append(RandomTransform(
            GammaTransform(gamma=BGContrast((0.7, 1.5)), p_invert_image=1, synchronize_channels=False,
                            p_per_channel=1, p_retain_stats=1),
            apply_probability=0.1
        ))
        transforms.append(RandomTransform(
            GammaTransform(gamma=BGContrast((0.7, 1.5)), p_invert_image=0, synchronize_channels=False,
                            p_per_channel=1, p_retain_stats=1),
            apply_probability=0.3
        ))

        if mirror_axes is not None and len(mirror_axes) > 0:
            transforms.append(MirrorTransform(allowed_axes=mirror_axes))

        if use_mask_for_norm is not None and any(use_mask_for_norm):
            transforms.append(MaskImageTransform(
                apply_to_channels=[i for i in range(len(use_mask_for_norm)) if use_mask_for_norm[i]],
                channel_idx_in_seg=0, set_outside_to=0,
            ))

        # --- SUMBU 3: margin/konvensi anotasi -- SETELAH semua transform
        #     spasial, SEBELUM RemoveLabelTransform & DS downsampling ---
        target_spacing = self.configuration_manager.spacing  # (z, y, x) fisik
        transforms.append(RandomTransform(
            RandomBoundaryErosionTransform(
                tau_max_mm=0.75, p_per_sample=0.6, spacing_zyx=tuple(target_spacing)
            ),
            apply_probability=1.0  # probabilitas per-sample sudah diatur di dalam transform
        ))

        transforms.append(RemoveLabelTransform(-1, 0))

        if regions is not None:
            transforms.append(ConvertSegmentationToRegionsTransform(
                regions=list(regions) + [ignore_label] if ignore_label is not None else regions,
                channel_in_seg=0
            ))

        if deep_supervision_scales is not None:
            transforms.append(DownsampleSegForDSTransform(ds_scales=deep_supervision_scales))

        return ComposeTransforms(transforms)