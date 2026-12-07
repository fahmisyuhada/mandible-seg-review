Code for review: mandibular CT segmentation (nnU-Net v2).
Data, trained weights and model outputs are NOT included.
Datasets: PDDCA, SegRap2023, Wallner-Egger (public; see manuscript).
Environment: Python with nnunetv2 2.8.1, torch 2.13.0, numpy 2.1.3, scipy 1.15.3, SimpleITK 2.5.2, nibabel 5.3.2 (full list in requirements.txt).
Set the nnUNet_raw, nnUNet_preprocessed and nnUNet_results environment variables to your own folders.
Custom nnU-Net trainers (nnUNetTrainer*.py) must be copied into nnunetv2/training/nnUNetTrainer/ before training or inference.
