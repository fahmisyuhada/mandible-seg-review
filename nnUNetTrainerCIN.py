"""
nnUNetTrainerCIN.py
======================
Conditional Instance Normalization (CIN) untuk kombinasi PDDCA +
SegRap, diadaptasi dari Nichyporuk et al. (2022, MELBA).

RINGKASAN DESAIN:
  - Semua conv weight di jaringan tetap DIBAGI/shared antara PDDCA
    dan SegRap (representasi anatomis belajar dari kedua sumber).
  - Setiap layer normalisasi (InstanceNorm3d) diganti dengan
    ConditionalInstanceNorm3d -- parameter affine (gamma/beta)
    TERPISAH per dataset asal (index 0=PDDCA, 1=SegRap).
  - Identitas dataset asal tiap sample diketahui dari prefix nama
    case ('pddca_...' vs 'segrap_...'), diambil dari batch['keys']
    yang dikembalikan nnUNetDataLoader.generate_train_batch()
    (SUDAH DIVERIFIKASI dari source code terinstall).
  - Saat INFERENCE ke Wallner-Egger, context TIDAK di-set secara
    eksplisit (nnUNetv2_predict tidak lewat train_step/validation_step
    kita) -- sehingga otomatis JATUH ke fallback default di
    ConditionalInstanceNorm3d: domain 0 (PDDCA). Ini DISENGAJA,
    sesuai temuan diagnosis erosi fisik bahwa PDDCA paling dekat
    konvensi anotasi Wallner-Egger.

Cara pakai:
    1. Salin conditional_instance_norm.py DAN file ini ke folder
       custom trainer nnU-Net:
         $(python -c "import nnunetv2, os; print(os.path.join(
             os.path.dirname(nnunetv2.__file__), 'training',
             'nnUNetTrainer', 'variants', 'loss'))")
    2. WAJIB jalankan dulu sanity_check_cin.py (terpisah) sebelum
       commit ke training 1000 epoch penuh -- lihat file itu.
    3. Training:
         nnUNet_compile=false nohup nnUNetv2_train 003 3d_fullres 0 \\
             -p nnUNetPlans_9GB -tr nnUNetTrainerCIN \\
             > training_cin.txt 2>&1 &
    4. Inference ke Wallner-Egger (context otomatis fallback ke
       PDDCA/domain 0, TIDAK perlu flag tambahan apa pun):
         nnUNetv2_predict -i input_wallner_egger -o output_wallner_by_cin \\
             -d 003 -c 3d_fullres -f 0 -p nnUNetPlans_9GB \\
             -tr nnUNetTrainerCIN -chk checkpoint_best.pth -npp 1 -nps 1
"""

import pydoc
import warnings
import functools

import torch
import torch.nn as nn
from batchgenerators.utilities.file_and_folder_operations import join

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.utilities.find_class_by_name import recursive_find_python_class
from nnunetv2.training.nnUNetTrainer.variants.loss.conditional_instance_norm import (
    ConditionalInstanceNorm3d, CINContext
)


def _keys_to_domain_ids(keys, batch_size):
    """
    Konversi batch['keys'] (list nama case, mis. 'pddca_0522c0003',
    'segrap_0000') menjadi LongTensor domain id: 0=PDDCA, 1=SegRap.
    Fallback ke domain 0 kalau prefix tidak dikenali (seharusnya
    tidak terjadi untuk Dataset003, tapi dijaga untuk keamanan).
    """
    if keys is None:
        return torch.zeros(batch_size, dtype=torch.long)

    ids = []
    for k in keys:
        k_lower = str(k).lower()
        if k_lower.startswith("pddca"):
            ids.append(0)
        elif k_lower.startswith("segrap"):
            ids.append(1)
        else:
            warnings.warn(f"[nnUNetTrainerCIN] Prefix case '{k}' tidak dikenali "
                          f"(bukan pddca_/segrap_) -- fallback ke domain 0 (PDDCA).")
            ids.append(0)
    return torch.tensor(ids, dtype=torch.long)


class nnUNetTrainerCIN(nnUNetTrainer):

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 1000  # samakan dengan protokol Combined utama

    @staticmethod
    def build_network_architecture(plans_manager, configuration_manager,
                                    num_input_channels: int, num_output_channels: int,
                                    enable_deep_supervision: bool = True) -> nn.Module:
        """
        Rekonstruksi manual dari get_network_from_plans() (nnunetv2/
        utilities/get_network_from_plans.py), TAPI norm_op disubstitusi
        dengan ConditionalInstanceNorm3d (via functools.partial) alih-alih
        di-resolve dari string plans.json seperti biasa.
        """
        arch_class_name = configuration_manager.network_arch_class_name
        architecture_kwargs = dict(configuration_manager.network_arch_init_kwargs)
        arch_kwargs_req_import = configuration_manager.network_arch_init_kwargs_req_import

        # Context CIN yang akan DIBAGI oleh semua layer normalisasi di
        # jaringan ini. Disimpan sebagai atribut network di akhir fungsi
        # supaya trainer bisa mengaksesnya (self.network.cin_context).
        cin_context = CINContext()

        for ri in arch_kwargs_req_import:
            if ri == 'norm_op':
                # JANGAN resolve dari string seperti biasa -- substitusi
                # dengan ConditionalInstanceNorm3d, num_domains=2
                # (PDDCA, SegRap), terikat ke context yang sama.
                architecture_kwargs[ri] = functools.partial(
                    ConditionalInstanceNorm3d, num_domains=2, context=cin_context
                )
                continue
            if architecture_kwargs[ri] is not None:
                architecture_kwargs[ri] = pydoc.locate(architecture_kwargs[ri])

        nw_class = pydoc.locate(arch_class_name)
        if nw_class is None:
            warnings.warn(f'Network class {arch_class_name} not found. Attempting to locate it within '
                          f'dynamic_network_architectures.architectures...')
            import dynamic_network_architectures
            nw_class = recursive_find_python_class(
                join(dynamic_network_architectures.__path__[0], "architectures"),
                arch_class_name.split(".")[-1],
                'dynamic_network_architectures.architectures'
            )
            if nw_class is None:
                raise ImportError('Network class could not be found, please check/correct your plans file')

        if enable_deep_supervision is not None:
            architecture_kwargs['deep_supervision'] = enable_deep_supervision

        network = nw_class(
            input_channels=num_input_channels,
            num_classes=num_output_channels,
            **architecture_kwargs
        )

        if hasattr(network, 'initialize'):
            network.apply(network.initialize)

        # Simpan context di network supaya trainer bisa men-set
        # dataset_ids sebelum tiap forward pass (lihat train_step/
        # validation_step di bawah).
        network.cin_context = cin_context

        return network

    def train_step(self, batch: dict) -> dict:
        keys = batch.get('keys', None)
        batch_size = batch['data'].shape[0]
        domain_ids = _keys_to_domain_ids(keys, batch_size)
        self.network.cin_context.dataset_ids = domain_ids.to(self.device)
        return super().train_step(batch)

    def validation_step(self, batch: dict) -> dict:
        keys = batch.get('keys', None)
        batch_size = batch['data'].shape[0]
        domain_ids = _keys_to_domain_ids(keys, batch_size)
        self.network.cin_context.dataset_ids = domain_ids.to(self.device)
        return super().validation_step(batch)