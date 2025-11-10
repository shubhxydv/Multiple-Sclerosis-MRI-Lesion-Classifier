MS SEG challenge training and testing datasets

This folder contains the unprocessed and preprocessed images of the MSSEG challenge held at MICCAI in 2016. It contains 15 patients used for the training dataset and 38 used for the testing dataset. These patients are coming from three different MRI scanners located in three different centers (see https://portal.fli-iam.irisa.fr/msseg-challenge/data for more details on the centers and scanners). Patients starting with 01 come from a Siemens 3T Verio scanner in Rennes, those starting with 03 from a GE Discovery 3T scanner in Bordeaux, those starting with 07 from a Siemens Aera 1.5T scanner in Lyon, and finally those starting with 08 from a Philips Ingenia 3T scanner in Lyon.

The provided images include, for each patient:

- 3D FLAIR image
- 3D T1 image
- T2 image
- DP image
- 3D T1 Gd image (post-contrast agent image)
- seven manual segmentations from clinical experts: binary maps in the referential of the 3D FLAIR image.

Unprocessed and preprocessed images are included. The following pre-processing was applied for each patient:

- denoising with the NL-means algorithm [1] of each image
- rigid registration [2] of each image towards the FLAIR image 
- Brain extraction using the volBrain platform [3] from the T1 image and applied on the other modalities with sinc interpolation
- Bias correction using the N4 algorithm [4]

The Brain_Mask.nii.gz file for each patient corresponds to the brain mask, computed on the T1 image and brought back to the FLAIR space. 

Finally, manual segmentations from each of the seven experts are provided as well as a consensus computed from LOP STAPLE. The correspondance between experts and affiliation is the following:

- expert 1 - Lyon
- expert 2 - Lyon
- expert 3 - Rennes
- expert 4 - Lyon
- expert 5 - Lyon
- expert 6 - Rennes
- expert 7 - Bordeaux

For each patient, the unprocessed data are located in the Raw_Data folder, the preprocessed data in Preprocessed_Data, the ground truth, brain mask and individual manual segmentations are located in Masks.

If you use this data, please cite at least [5] in your paper to acknowledge the dataset. In addition, in particular if you compare yourself to the challenges results, please cite [6].

For any question or remark on the images provided, please contact challenges-iam@inria.fr.

References:

[1] Pierrick Coupé, Pierre Yger, Sylvain Prima, Pierre Hellier, Charles Kervrann, Christian Barillot. "An optimized blockwise nonlocal means denoising filter for 3-D magnetic resonance images." IEEE Transactions on Medical Imaging, 2008, 27 (4), pp.425-41.
[2] Olivier Commowick, Nicolas Wiest-Daesslé, Sylvain Prima. "Block-Matching Strategies for Rigid Registration of Multimodal Medical Images." 9th IEEE International Symposium on Biomedical Imaging (ISBI'2012), May 2012. pp.700-703, 2012.
[3] J. V. Manjón, P. Coupé. "volBrain: An online MRI brain volumetry system", Organization for Human Brain Mapping 15, 2015.
[4] Nicholas J. Tustison, Brian B. Avants, Philip A. Cook, Yuanjie Zheng, Alexander Egan, Paul A. Yushkevich, and James C. Gee. "N4ITK: Improved N3 Bias Correction." IEEE Transactions on Medical Imaging, 2010, 29 (6), pp.1310-1320.
[5]
[6] O. Commowick et al. "Objective Evaluation of Multiple Sclerosis Lesion Segmentation using a Data Management and Processing Infrastructure." Scientific Reports, 2018, 8 (1), pp.13650.

For any question or remark on the images provided, please contact challenges-iam@inria.fr.
