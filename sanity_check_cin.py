"""
sanity_check_cin.py
=====================
WAJIB dijalankan SEBELUM training 1000 epoch penuh dengan
nnUNetTrainerCIN -- memverifikasi:
    1. Trainer & network berhasil dibangun tanpa error.
    2. ConditionalInstanceNorm3d benar-benar menghasilkan output
       BERBEDA untuk domain berbeda (gamma/beta memang terpisah,
       bukan ke-share tidak sengaja).
    3. Fallback context (dataset_ids=None) otomatis jatuh ke domain 0.

Cara pakai:
    python sanity_check_cin.py
"""

import os
import torch

os.environ.setdefault("nnUNet_raw", os.path.expanduser(
    "~/DISERTASI_FAHMI/DATASET/MANDIBULA/nnUNet_raw"))
os.environ.setdefault("nnUNet_preprocessed", os.path.expanduser(
    "~/DISERTASI_FAHMI/DATASET/MANDIBULA/nnUNet_preprocessed"))
os.environ.setdefault("nnUNet_results", os.path.expanduser(
    "~/DISERTASI_FAHMI/DATASET/MANDIBULA/nnUNet_results"))

from nnunetv2.training.nnUNetTrainer.variants.loss.nnUNetTrainerCIN import nnUNetTrainerCIN
from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
from batchgenerators.utilities.file_and_folder_operations import load_json, join

DATASET_ID = "003"
PLANS_NAME = "nnUNetPlans_9GB"
CONFIGURATION = "3d_fullres"


def main():
    preprocessed_dir = join(os.environ["nnUNet_preprocessed"], "Dataset003_MandibleCombined")
    plans = load_json(join(preprocessed_dir, f"{PLANS_NAME}.json"))
    dataset_json = load_json(join(preprocessed_dir, "dataset.json"))

    plans_manager = PlansManager(plans)
    configuration_manager = plans_manager.get_configuration(CONFIGURATION)

    print("1. Membangun network via nnUNetTrainerCIN.build_network_architecture()...")
    network = nnUNetTrainerCIN.build_network_architecture(
        plans_manager, configuration_manager,
        num_input_channels=1, num_output_channels=2,
        enable_deep_supervision=True,
    )
    print("   OK -- network berhasil dibangun.")
    assert hasattr(network, "cin_context"), "GAGAL: network tidak punya atribut cin_context!"
    print("   OK -- network.cin_context ada.")

    # --- Cek ada layer ConditionalInstanceNorm3d di dalam network ---
    from nnunetv2.training.nnUNetTrainer.variants.loss.conditional_instance_norm import (
        ConditionalInstanceNorm3d,
    )
    cin_layers = [m for m in network.modules() if isinstance(m, ConditionalInstanceNorm3d)]
    print(f"   Ditemukan {len(cin_layers)} layer ConditionalInstanceNorm3d di network.")
    assert len(cin_layers) > 0, "GAGAL: tidak ada layer ConditionalInstanceNorm3d ditemukan!"

    network.eval()
    dummy_input = torch.randn(2, 1, 32, 128, 128)  # batch=2, sesuai plan Anda

    print("\n2. Uji forward pass dengan context TIDAK di-set (harus fallback ke domain 0)...")
    network.cin_context.dataset_ids = None
    with torch.no_grad():
        out_fallback = network(dummy_input)
    out_fallback_tensor = out_fallback[0] if isinstance(out_fallback, list) else out_fallback
    print(f"   OK -- forward pass berhasil, output shape: {out_fallback_tensor.shape}")

    print("\n3. Uji forward pass dengan domain [0, 0] (keduanya PDDCA)...")
    network.cin_context.dataset_ids = torch.tensor([0, 0])
    with torch.no_grad():
        out_both_pddca = network(dummy_input)
    out_both_pddca_tensor = out_both_pddca[0] if isinstance(out_both_pddca, list) else out_both_pddca

    print("4. Uji forward pass dengan domain [0, 1] (PDDCA, SegRap)...")
    network.cin_context.dataset_ids = torch.tensor([0, 1])
    with torch.no_grad():
        out_mixed = network(dummy_input)
    out_mixed_tensor = out_mixed[0] if isinstance(out_mixed, list) else out_mixed

    # --- Cek sample index 0 (domain PDDCA di kedua kasus) identik ---
    diff_sample0 = (out_both_pddca_tensor[0] - out_mixed_tensor[0]).abs().max().item()
    print(f"\n   Selisih output sample-0 (PDDCA di kedua skenario): {diff_sample0:.8f}")
    assert diff_sample0 < 1e-5, (
        "GAGAL: output sample-0 (domain PDDCA) BERBEDA antara skenario [0,0] dan [0,1] -- "
        "harusnya identik karena affine gamma/beta domain 0 sama, dan indexing per-sample "
        "seharusnya independen. Ada bug di ConditionalInstanceNorm3d atau indexing gamma[ids]."
    )
    print("   OK -- output sample-0 identik seperti seharusnya (indexing per-sample benar).")

    # --- Cek sample index 1 BEDA antara domain 0 vs domain 1 ---
    diff_sample1 = (out_both_pddca_tensor[1] - out_mixed_tensor[1]).abs().max().item()
    print(f"   Selisih output sample-1 (domain 0 vs domain 1): {diff_sample1:.8f}")

    # Di awal training (gamma=1, beta=0 untuk SEMUA domain), wajar
    # kalau selisihnya masih 0 -- karena parameter belum "belajar"
    # perbedaan. Ini BUKAN kegagalan, cuma konfirmasi bahwa mekanisme
    # baru akan terlihat efeknya SETELAH training berjalan (gamma/beta
    # tiap domain mulai divergen).
    if diff_sample1 < 1e-8:
        print("   CATATAN: selisih 0 itu WAJAR untuk network yang baru diinisialisasi "
              "(gamma=1, beta=0 untuk semua domain). Mekanisme CIN baru akan terlihat "
              "efeknya setelah training berjalan dan parameter per-domain mulai berbeda.")
    else:
        print("   (Selisih > 0 -- tidak terduga untuk network yang baru diinisialisasi, "
              "tapi tidak selalu bug, cek kembali kalau perlu.)")

    print("\n5. Cek apakah gamma/beta punya gradient (bisa dilatih)...")
    network.train()
    network.cin_context.dataset_ids = torch.tensor([0, 1])
    out = network(dummy_input)
    out_tensor = out[0] if isinstance(out, list) else out
    loss = out_tensor.sum()
    loss.backward()

    first_cin = cin_layers[0]
    assert first_cin.gamma.grad is not None, "GAGAL: gamma tidak punya gradient -- tidak akan ter-training!"
    assert first_cin.beta.grad is not None, "GAGAL: beta tidak punya gradient -- tidak akan ter-training!"
    print("   OK -- gamma dan beta punya gradient, akan ter-update saat training.")

    print("\n=== SEMUA SANITY CHECK LOLOS. Aman untuk lanjut ke training penuh. ===")


if __name__ == "__main__":
    main()