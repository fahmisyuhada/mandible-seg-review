# Code for review: cross-dataset reliability of deep learning-based mandibular CT segmentation

This repository contains the analysis and training code used in the accompanying manuscript. It is provided for peer review.

**Not included:** patient data, trained model weights, predictions, and result files (CSV/figures). All CT datasets are public and must be obtained from their original providers (see *Data*).

## 1. Overview

The study evaluates how well 3D nnU-Net models for mandible segmentation on CT generalize across datasets with different annotation conventions. It covers:

1. Cross-dataset transfer between two public training datasets (PDDCA and SegRap2023).
2. Resolution-controlled morphological erosion to characterize differences in reference-mask extent between datasets.
3. Training strategies: single-source, naive pooling, pooling with eroded labels, domain randomization, a generic heavy-augmentation trainer (DA5), conditional instance normalization (CIN), probability ensembles, binary union/intersection, and learned spatial fusion.
4. Independent external evaluation on ten double-annotated CT scans (Wallner–Egger), using overlap metrics and three-dimensional surface-distance, signed-distance and volume analyses.

## 2. Environment

Experiments were run with Python and the following main packages (full list in `requirements.txt`):

| Package | Version |
|---|---|
| nnunetv2 | 2.8.1 |
| torch | 2.13.0 |
| numpy | 2.1.3 |
| scipy | 1.15.3 |
| SimpleITK | 2.5.2 |
| nibabel | 5.3.2 |

Set the standard nnU-Net environment variables to your own folders:

```
export nnUNet_raw=/path/to/nnUNet_raw
export nnUNet_preprocessed=/path/to/nnUNet_preprocessed
export nnUNet_results=/path/to/nnUNet_results
```

The custom trainer classes (`nnUNetTrainer*.py`) must be copied into `nnunetv2/training/nnUNetTrainer/` (any subfolder) before training or inference.

## 3. Data

All datasets are public. Download them from their original providers and cite the originals.

| nnU-Net dataset | Content | Cases |
|---|---|---|
| Dataset001 | PDDCA (healthy mandible) | 40 |
| Dataset002 | SegRap2023 | 120 |
| Dataset003 | PDDCA + SegRap2023 (pooled) | 159 |
| Dataset005 / 007 / 008 | SegRap2023 with labels eroded by 0.50 / 0.25 / 0.75 mm | 120 |
| Dataset006 | PDDCA with eroded labels | 40 |
| Dataset010 | Pooled dataset with eroded labels (corrected) | 160 |

The external set (Wallner–Egger, ten patients, two raters) is used only for evaluation and is never used for training or model selection.

Inputs follow the nnU-Net convention: `CASE_0000.nii.gz` for the CT image (single channel). Conventional CT only; CBCT is not covered.

## 4. Repository structure

Scripts are grouped by purpose. Names are descriptive; most scripts are command-line programs with paths set at the top of the file.

### 4.1 Dataset preparation
`setup_Dataset005.py`, `setup_combined_corrected_dataset.py`, `merge_segrep_mandible.py`, `segrep_input.py`, `convert_fname.py`, `combine_initilitation.py`, `fix_combined_table_leakage.py`, `buat_daftar_kasus_bersih.py`

Convert the public datasets to nnU-Net format, merge labels, build the pooled and eroded-label datasets, and create leakage-free case lists for fold 0.

### 4.2 Custom nnU-Net trainers
- `nnUNetTrainerDomainRandomization.py`: domain-randomized training. Randomized CT window (window level 350–500, window width 1500–2500), simulated low resolution (scale 0.3–1, p = 0.5) and random boundary erosion (tau ~ U(0, 0.75) mm, p = 0.6).
- `nnUNetTrainerCIN.py`, `conditional_instance_norm.py`, `sanity_check_cin.py`: conditional instance normalization variant and a sanity check.
- `nnUNetTrainerMSALoss.py`, `msa_loss_3d_simple.py`, `msa_trainer/`: a multi-slice atlas-aware loss variant used in preliminary experiments.
- Other trainers used in training logs (generic heavy augmentation "DA5", bone-window and hybrid variants) come from nnU-Net or from the files above.

### 4.3 Fusion and ensemble models
`train_fusion_module*.py`, `train_fusion_gated_2ch_BERSIH.py`, `train_fusion_gated_3ch_BERSIH.py`, `train_multiseed_auto_retry.py`, `apply_fusion_*_to_wallner*.py`, `apply_gated_*_to_wallner_BERSIH.py`, `apply_and_visualize_gated_fusion.py`, `weighted_ensemble_search.py`, `baseline_staple_majorityvote.py`, `gabung_hasil_3seed_final.py`

Learned spatial fusion (with and without gating), multi-seed training with automatic retry, application to the external set, weighted probability-ensemble search, and STAPLE/majority-vote baselines. Note: STAPLE with two inputs is voxel-identical to their intersection.

### 4.4 Evaluation
`evaluasi_result.py`, `evaluasi_segrep.py`, `evaluasi_segrep_segrep.py`, `evaluasi_da5_wallner.py`, `evaluasi_multiseed.py`, `summarize_eval_csvs.py`

Per-case evaluation (Dice, precision, recall, HD95, ASD) of predictions against references, for the training datasets and the external set.

### 4.5 Statistics
`uji_signifikansi_lengkap_BERSIH.py`, `uji_statistik_per_pasien.py`, `statistical_test_lsf_vs_pddca.py`, `paired_ci_table.py`, `verifikasi_winloss_percase.py`

Patient-level analysis. The two raters' scores are averaged per patient, then summarized over patients. Paired Wilcoxon signed-rank tests, equivalence testing (TOST, margin of two Dice points) and bootstrap confidence intervals.

### 4.6 Reference-mask extent and boundary analysis
`analisis_erosi_full.py`, `analisis_erosi_resampled.py`, `analisis_erosi_resampled2.py`, `boundary_offset_analysis.py`, `figure_reference_mask_extent.py`

Resolution-controlled morphological erosion of the reference masks to quantify how much foreground volume is lost at a given erosion distance in each dataset, and boundary-offset analysis.

### 4.7 Three-dimensional surface and volume analysis
`surface_analysis.py`, `summarize_surface_patient_level.py`, `external_overextension_analysis.py`, `asd_definition_check.py`, `verify_voxel_spacing.py`, `count_parameters.py`

Surface metrics on the 6-connected erosion surface: pooled HD95, average surface distance (mean of the two directed means), signed surface distance (negative = prediction inside the reference), and the fraction of predicted surface within 0.5, 1 and 2 mm. Volume ratios and false-positive/false-negative analysis on the external set. Header-based voxel-spacing summary per dataset.

### 4.8 Figures
`figure_ct_annotation_matrix.py`, `figure_cross_dataset_reliability.py`, `figure_external_comparison.py`, `figure_3d_comparison.py`, `figure_reference_mask_extent.py`

### 4.9 Diagnostics and utilities
`diagnosa_kegagalan_seed1.py`, `diagnosa_outlier_fusi_bersih.py`, `kemas_model_terbaik.py`, `test.py`, and the notebooks (`*.ipynb`, outputs cleared).

`kemas_model_terbaik.py` packages selected models (weights, plans, trainers and an inference script) for use on another machine.

## 5. Typical workflow

```
# 1. Prepare data in nnU-Net format (Section 4.1), then:
nnUNetv2_plan_and_preprocess -d 1 -c 3d_fullres --verify_dataset_integrity

# 2. Train (fold 0), e.g. PDDCA-only:
nnUNetv2_train 1 3d_fullres 0

#    Domain-randomized model on the pooled dataset:
nnUNetv2_train 3 3d_fullres 0 -tr nnUNetTrainerDomainRandomization -p nnUNetPlans_9GB

# 3. Predict on the external set:
nnUNetv2_predict -i INPUT_FOLDER -o OUTPUT_FOLDER -d 3 -c 3d_fullres \
    -tr nnUNetTrainerDomainRandomization -p nnUNetPlans_9GB -f 0 -chk checkpoint_final.pth

# 4. Combine predictions (binary union of two models) and evaluate (Sections 4.3, 4.4)
# 5. Statistics and surface analysis (Sections 4.5, 4.7)
```

The union of two models is the voxel-wise binary OR of their predictions. No additional training is needed.

## 6. Notes and limitations

- Models are trained on one fold (fold 0) with the data split described in the manuscript. Learned-fusion results vary between runs.
- The external evaluation uses ten patients from one collection; model rankings should be interpreted accordingly.
- Slice spacing of the external set ranges from 0.75 to 2.0 mm, which limits the resolution at which boundary differences can be assessed.
- The code is research code and was not designed as a clinical tool. It must not be used for clinical decisions.
- Several script and column names are in Indonesian (for example `evaluasi_` = evaluation, `uji_` = test, `BERSIH` = clean). They do not change the logic.
