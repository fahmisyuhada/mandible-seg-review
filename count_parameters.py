"""
count_parameters.py
======================
Menghitung jumlah parameter:
  1. Satu model nnU-Net tunggal (PDDCA-only)
  2. Pipeline lengkap yang diusulkan (2x nnU-Net + modul fusi)

Dipakai untuk melengkapi angka computational cost di bagian
Limitations paper (jumlah XX parameter).

Cara pakai:
    python count_parameters.py
"""

import os
import torch

os.environ.setdefault("nnUNet_raw", os.path.expanduser(
    "~/DISERTASI_FAHMI/DATASET/MANDIBULA/nnUNet_raw"))
os.environ.setdefault("nnUNet_preprocessed", os.path.expanduser(
    "~/DISERTASI_FAHMI/DATASET/MANDIBULA/nnUNet_preprocessed"))
os.environ.setdefault("nnUNet_results", os.path.expanduser(
    "~/DISERTASI_FAHMI/DATASET/MANDIBULA/nnUNet_results"))


def count_nnunet_params(checkpoint_path):
    """Load checkpoint nnU-Net dan hitung total parameter dari state_dict.
    nnU-Net menyimpan bobot di bawah key 'network_weights' pada checkpoint
    standar -- kalau struktur checkpoint Anda beda, skrip akan mencetak
    key yang tersedia supaya bisa disesuaikan."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    if isinstance(ckpt, dict) and "network_weights" in ckpt:
        state_dict = ckpt["network_weights"]
    elif isinstance(ckpt, dict) and "state_dict" in ckpt:
        state_dict = ckpt["state_dict"]
    else:
        print(f"  Key checkpoint tersedia: {list(ckpt.keys()) if isinstance(ckpt, dict) else type(ckpt)}")
        raise KeyError(
            "Tidak menemukan 'network_weights' atau 'state_dict' -- "
            "cek key yang tercetak di atas, sesuaikan manual."
        )

    total_params = sum(v.numel() for v in state_dict.values() if hasattr(v, "numel"))
    return total_params


def count_fusion_module_params(checkpoint_path):
    """Modul fusi -- state_dict langsung (bukan nnU-Net), dari
    train_fusion_module.py."""
    state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    total_params = sum(v.numel() for v in state_dict.values() if hasattr(v, "numel"))
    return total_params


def main():
    # --- SESUAIKAN path checkpoint ini dengan lokasi asli Anda ---
    PDDCA_CHECKPOINT = os.path.expanduser(
        "~/DISERTASI_FAHMI/DATASET/MANDIBULA/nnUNet_results/"
        "Dataset001_MandibleHealthy/nnUNetTrainer__nnUNetPlans__3d_fullres/"
        "fold_0/checkpoint_best.pth"
    )
    DOMAINRAND_CHECKPOINT = os.path.expanduser(
        "~/DISERTASI_FAHMI/DATASET/MANDIBULA/nnUNet_results/"
        "Dataset003_MandibleCombined/nnUNetTrainerDomainRandomization__nnUNetPlans_9GB__3d_fullres/"
        "fold_0/checkpoint_best.pth"
    )
    FUSION_CHECKPOINT = os.path.expanduser(
        "~/DISERTASI_FAHMI/DATASET/MANDIBULA/fusion_module.pt"
    )

    print("Menghitung parameter model PDDCA-only...")
    try:
        n_pddca = count_nnunet_params(PDDCA_CHECKPOINT)
        print(f"  Total parameter: {n_pddca:,} ({n_pddca/1e6:.2f} M)")
    except FileNotFoundError:
        print(f"  [TIDAK DITEMUKAN] {PDDCA_CHECKPOINT}")
        print(f"  -> Sesuaikan path PDDCA_CHECKPOINT di skrip ini.")
        n_pddca = None

    print("\nMenghitung parameter model Domain-Randomized...")
    try:
        n_domainrand = count_nnunet_params(DOMAINRAND_CHECKPOINT)
        print(f"  Total parameter: {n_domainrand:,} ({n_domainrand/1e6:.2f} M)")
    except FileNotFoundError:
        print(f"  [TIDAK DITEMUKAN] {DOMAINRAND_CHECKPOINT}")
        print(f"  -> Sesuaikan path DOMAINRAND_CHECKPOINT di skrip ini.")
        n_domainrand = None

    print("\nMenghitung parameter modul fusi...")
    try:
        n_fusion = count_fusion_module_params(FUSION_CHECKPOINT)
        print(f"  Total parameter: {n_fusion:,} ({n_fusion/1e3:.2f} K)")
    except FileNotFoundError:
        print(f"  [TIDAK DITEMUKAN] {FUSION_CHECKPOINT}")
        n_fusion = None

    if n_pddca is not None and n_domainrand is not None and n_fusion is not None:
        total = n_pddca + n_domainrand + n_fusion
        print(f"\n{'='*60}")
        print(f"RINGKASAN untuk bagian Limitations:")
        print(f"  Model tunggal (PDDCA-only)      : {n_pddca:,} ({n_pddca/1e6:.2f} M) parameter")
        print(f"  Pipeline lengkap (2 model+fusi)  : {total:,} ({total/1e6:.2f} M) parameter")
        print(f"  Rasio                            : {total/n_pddca:.2f}x")
        print(f"{'='*60}")


if __name__ == "__main__":
    main()