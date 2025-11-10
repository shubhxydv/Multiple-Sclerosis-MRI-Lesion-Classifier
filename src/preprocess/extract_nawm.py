import os
import nibabel as nib
import numpy as np

def load_nifti(path):
    nii = nib.load(path)
    return nii.get_fdata(), nii.affine, nii.header

def save_nifti(data, affine, header, out_path):
    nib.save(nib.Nifti1Image(data.astype(np.float32), affine, header), out_path)

def extract_nawm(flair, brain_mask, lesion_mask):
    # NAWM = Brain Mask − Lesion Mask
    nawm_mask = (brain_mask > 0) & (lesion_mask == 0)

    # Return voxels that are brain but not lesions
    nawm = flair * nawm_mask
    return nawm, nawm_mask

def process_patient(patient_path, out_dir):
    flair_path = os.path.join(patient_path, "Preprocessed_Data", "FLAIR_preprocessed.nii.gz")
    brain_path = os.path.join(patient_path, "Masks", "Brain_Mask.nii.gz")
    lesion_path = os.path.join(patient_path, "Masks", "Consensus.nii.gz")

    if not (os.path.exists(flair_path) and os.path.exists(brain_path) and os.path.exists(lesion_path)):
        print("Missing files, skipping:", patient_path)
        return

    flair, aff, hdr = load_nifti(flair_path)
    brain, _, _ = load_nifti(brain_path)
    lesion, _, _ = load_nifti(lesion_path)

    nawm, nawm_mask = extract_nawm(flair, brain, lesion)

    out_nawm = os.path.join(out_dir, "NAWM.nii.gz")
    out_mask = os.path.join(out_dir, "NAWM_mask.nii.gz")

    os.makedirs(out_dir, exist_ok=True)
    save_nifti(nawm, aff, hdr, out_nawm)
    save_nifti(nawm_mask.astype(np.uint8), aff, hdr, out_mask)

    print("✅ NAWM extracted:", out_nawm)

def run(data_root="Training"):
    centers = [d for d in os.listdir(data_root) if d.startswith("Center_")]
    
    for center in centers:
        center_path = os.path.join(data_root, center)
        for patient in os.listdir(center_path):
            patient_path = os.path.join(center_path, patient)
            out_dir = os.path.join(patient_path, "NAWM")
            process_patient(patient_path, out_dir)

if __name__ == "__main__":
    run()
