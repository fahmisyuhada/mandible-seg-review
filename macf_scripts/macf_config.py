"""
macf_config.py - konfigurasi terpusat untuk pipeline MACF.

Semua nilai bisa diubah lewat environment variable (tanpa mengedit skrip lain).
Nilai default mengikuti struktur proyek Anda:
  ~/DISERTASI_FAHMI/DATASET/MANDIBULA/{nnUNet_raw,nnUNet_preprocessed,nnUNet_results}
"""
import os
from pathlib import Path

# ----------------------------------------------------------------------------- jalur
BASE = Path(os.environ.get("MACF_BASE", "/path/to/project"))
RAW = Path(os.environ.get("nnUNet_raw", str(BASE / "nnUNet_raw")))
PRE = Path(os.environ.get("nnUNet_preprocessed", str(BASE / "nnUNet_preprocessed")))
RES = Path(os.environ.get("nnUNet_results", str(BASE / "nnUNet_results")))
WORK = Path(os.environ.get("MACF_WORK", str(BASE / "macf_work")))

# Wallner-Egger (set eksternal): citra pat{id}_0000.nii.gz, label pat{id}_{a|b}.nii.gz
EXT_IMAGES = Path(os.environ.get("MACF_EXT_IMAGES", str(BASE / "input_wallner_egger")))
_label_candidates = [BASE / "wallner_egger_processed", BASE.parent / "wallner_egger_processed"]
if "MACF_EXT_LABELS" in os.environ:
    EXT_LABELS = Path(os.environ["MACF_EXT_LABELS"])
else:
    EXT_LABELS = next((p for p in _label_candidates if p.is_dir()), _label_candidates[0])
EXT_PAT_IDS = [s.strip() for s in os.environ.get(
    "MACF_EXT_PATS", "1,2,3,4,5,6,7,8,9n,10n").split(",") if s.strip()]
EXT_RATERS = ["a", "b"]

# ----------------------------------------------------------------------------- pelatihan
N_FOLDS = 5
SPLIT_SEED = int(os.environ.get("MACF_SPLIT_SEED", "20261007"))
# Doc Anda: Pseudo Dice plateau sejak epoch ~30-50. 250 epoch ~ 4-5 jam/run di RTX 3080 Ti.
# Set MACF_EPOCHS=1000 untuk replikasi penuh (~17-19 jam/run).
EPOCHS = int(os.environ.get("MACF_EPOCHS", "250"))
CONFIGURATION = "3d_fullres"
# checkpoint_final (bukan checkpoint_best): checkpoint_best dipilih berdasarkan pseudo-Dice
# pada fold validasi yang sama, sehingga prediksi OOF menjadi sedikit optimistik.
CHECKPOINT = os.environ.get("MACF_CHECKPOINT", "checkpoint_final.pth")

# Dataset yang mendefinisikan semesta kasus stacking (159 kasus = 39 PDDCA + 120 SegRap)
UNIVERSE_DATASET_ID = "003"

# Anggota fusi. "dr" opsional (domain randomization lama), tidak aktif secara default.
MEMBER_DEFS = {
    "pddca": dict(dataset_id="001",
                  plans=os.environ.get("MACF_PLANS_PDDCA", "nnUNetPlans"),
                  trainer="nnUNetTrainerMACF"),
    "da5": dict(dataset_id="003",
                plans=os.environ.get("MACF_PLANS_DA5", "nnUNetPlans_9GB"),
                trainer="nnUNetTrainerDA5MACF"),
    "segrap": dict(dataset_id="002",
                   plans=os.environ.get("MACF_PLANS_SEGRAP", "nnUNetPlans_9GB"),
                   trainer="nnUNetTrainerMACF"),
    "dr": dict(dataset_id="003",
               plans=os.environ.get("MACF_PLANS_DR", "nnUNetPlans_9GB"),
               trainer="nnUNetTrainerDomainRandomizationMACF"),
}
MEMBERS = [m.strip() for m in os.environ.get("MACF_MEMBERS", "pddca,da5,segrap").split(",") if m.strip()]

# ----------------------------------------------------------------------------- grid fusi
# phi_s = softmin_tau(phi_1..phi_K; w), masker = {phi_s <= delta}
#   tau = 0   -> min keras atas anggota berbobot > 0  (union)
#   tau = inf -> rata-rata berbobot dari jarak bertanda (interpolasi bentuk)
TAUS_MM = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0, float("inf")]
DELTA_MIN, DELTA_MAX, DELTA_STEP = -1.5, 2.0, 0.25   # sama dengan analisis offset post hoc di naskah
_default_step = {1: 1.0, 2: 0.1, 3: 0.25, 4: 0.25}
SIMPLEX_STEP = float(os.environ["MACF_SIMPLEX_STEP"]) if "MACF_SIMPLEX_STEP" in os.environ else None
FEWSHOT_K = [1, 2, 3, 5, 9]
THRESH = 0.5   # ambang probabilitas foreground -> masker biner anggota


def simplex_step_for(k):
    return SIMPLEX_STEP if SIMPLEX_STEP else _default_step.get(k, 0.25)
