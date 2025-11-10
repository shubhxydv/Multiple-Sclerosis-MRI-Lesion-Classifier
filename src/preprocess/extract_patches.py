import os, nibabel as nib, numpy as np
from pathlib import Path
from tqdm import tqdm

PATCH = 64
STRIDE = 32

def extract_nawm_patches(vol, brain_mask, lesion_mask, max_per_patient=6000):
    H, W, D = vol.shape
    ph = pw = PATCH
    xs = range(0, H - ph + 1, STRIDE)
    ys = range(0, W - pw + 1, STRIDE)
    patches = []
    for z in range(D):
        bm = brain_mask[..., z] > 0.5
        lm = lesion_mask[..., z] > 0.5
        valid = bm & (~lm)
        if valid.sum() == 0: 
            continue
        for i in xs:
            for j in ys:
                region = valid[i:i+ph, j:j+pw]
                if region.size != ph*pw: 
                    continue
                # NAWM heuristic: ≥95% valid
                if region.mean() >= 0.95:
                    patches.append(vol[i:i+ph, j:j+pw, z])
        if len(patches) >= max_per_patient:
            break
    if len(patches) > max_per_patient:
        patches = patches[:max_per_patient]
    return np.array(patches, dtype=np.float32)

def load_nifti(p): 
    import nibabel as nib
    return nib.load(str(p)).get_fdata().astype(np.float32)

root = Path("Training")
out_dir = Path("data/patches")
out_dir.mkdir(parents=True, exist_ok=True)

centers = [d for d in root.iterdir() if d.is_dir() and not d.name.startswith(".")]

for c in centers:
    patients = [p for p in c.iterdir() if p.is_dir() and not p.name.startswith(".")]
    desc = f"Center {c.name}"
    for p in tqdm(patients, desc=desc):
        flair = p / "Preprocessed_Data" / "FLAIR_preprocessed.nii.gz"
        brain = p / "Masks" / "Brain_Mask.nii.gz"
        lesion = p / "Masks" / "Consensus.nii.gz"
        if not flair.exists() or not brain.exists() or not lesion.exists():
            continue
        vol = load_nifti(flair)
        bm  = load_nifti(brain)
        lm  = load_nifti(lesion)

        # normalize to [0,1]
        v = (vol - vol.mean()) / (vol.std() + 1e-6)
        v = (v - v.min()) / (v.max() - v.min() + 1e-6)

        patches = extract_nawm_patches(v, bm, lm)
        if len(patches) == 0:
            continue
        np.save(out_dir / f"{c.name}_{p.name}.npy", patches)
