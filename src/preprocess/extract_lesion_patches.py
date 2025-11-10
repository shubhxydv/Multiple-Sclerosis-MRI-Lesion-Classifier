import os, nibabel as nib, numpy as np
from pathlib import Path
from tqdm import tqdm

PATCH = 64  # ← bigger, clearer CAMs
STRIDE = 32

def extract_patches(vol, mask, patch=PATCH, stride=STRIDE):
    H, W, D = vol.shape
    ph = pw = patch
    xs = range(0, H - ph + 1, stride)
    ys = range(0, W - pw + 1, stride)
    patches = []
    for z in range(D):
        m = mask[..., z]
        if m.sum() == 0: 
            continue
        for i in xs:
            for j in ys:
                # keep only patches with lesion pixels
                if m[i:i+ph, j:j+pw].sum() > 0:
                    patches.append(vol[i:i+ph, j:j+pw, z])
    return np.array(patches, dtype=np.float32)

def load_nifti(p):
    return nib.load(str(p)).get_fdata().astype(np.float32)

root = Path("Training")
out_dir = Path("data/lesion_patches")
out_dir.mkdir(parents=True, exist_ok=True)

centers = [d for d in root.iterdir() if d.is_dir() and not d.name.startswith(".")]

for c in centers:
    patients = [p for p in c.iterdir() if p.is_dir() and not p.name.startswith(".")]
    desc = f"Center {c.name}"
    for p in tqdm(patients, desc=desc):
        flair = p / "Preprocessed_Data" / "FLAIR_preprocessed.nii.gz"
        consensus = p / "Masks" / "Consensus.nii.gz"
        if not flair.exists() or not consensus.exists():
            continue
        vol = load_nifti(flair)
        msk = load_nifti(consensus) > 0.5

        # z-score per volume, then min-max to [0,1]
        v = vol
        v = (v - v.mean()) / (v.std() + 1e-6)
        v = (v - v.min()) / (v.max() - v.min() + 1e-6)

        patches = extract_patches(v, msk)
        if len(patches) == 0:
            continue
        np.save(out_dir / f"lesion_{c.name}_{p.name}.npy", patches)
