import SimpleITK as sitk

img = sitk.ReadImage("input_test/test_1.nrrd")
sitk.WriteImage(img, "input_test/case_uji_0000.nii.gz")