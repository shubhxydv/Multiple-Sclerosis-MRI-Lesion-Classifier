import io, os, cv2, torch, nibabel as nib
import numpy as np
from fastapi import FastAPI, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from app.model_loader import model
from skimage.util import view_as_windows
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import BinaryClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image

app = FastAPI()
app.mount("/static", StaticFiles(directory="app/static"), name="static")

def extract_patches(slice_img, patch=64, stride=32):
    slices = view_as_windows(slice_img, (patch, patch), step=stride)
    patches = slices.reshape(-1, patch, patch)
    patches = np.clip((patches - patches.min()) / (patches.max() - patches.min() + 1e-8), 0, 1)
    return patches

def infer_volume(flair):
    probs = []
    cam_slices = []

    for i in range(flair.shape[2]):  # each axial slice
        sl = flair[:, :, i]
        if sl.max() < 0.1: 
            continue

        patches = extract_patches(sl)
        tensor = torch.tensor(patches).unsqueeze(1).float()

        with torch.no_grad():
            logits = model(tensor)
            slice_probs = torch.sigmoid(logits).cpu().numpy().flatten()
            probs.extend(slice_probs)

        # build GradCAM for most suspicious patch
        best_idx = np.argmax(slice_probs)
        best_patch = patches[best_idx]
        cam_tensor = torch.tensor(best_patch).unsqueeze(0).unsqueeze(0).float()

        cam = GradCAM(model, target_layers=[model.layer4[-1]])
        grayscale_cam = cam(cam_tensor, targets=[BinaryClassifierOutputTarget(1)])[0]
        grayscale_cam = cv2.resize(grayscale_cam, (64,64))
        heatmap = show_cam_on_image(np.dstack([best_patch]*3), grayscale_cam, use_rgb=True)
        cam_slices.append(heatmap)

    return np.array(probs), cam_slices


@app.post("/predict")
async def predict(file: UploadFile):
    file_bytes = await file.read()

    # Save temp nifti file
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".nii.gz", delete=False) as tmp:
        tmp.write(file_bytes)
        path = tmp.name

    nii = nib.load(path)
    vol = nii.get_fdata()
    vol = (vol - vol.min()) / (vol.max() - vol.min() + 1e-8)

    probs, cams = infer_volume(vol)
    score = float(np.mean(probs))

    # risk stratification
    if score >= 0.85:
        risk = "High"
        diagnosis = "Strong evidence of demyelinating lesions."
        recommendation = "Neurology referral, contrast MRI, CSF analysis."
    elif score >= 0.65:
        risk = "Moderate"
        diagnosis = "Lesion-like signals present; possible MS."
        recommendation = "Need clinical correlation & follow-up MRI."
    elif score >= 0.45:
        risk = "Low"
        diagnosis = "No strong demyelinating signs."
        recommendation = "Monitor; repeat imaging if symptoms persist."
    else:
        risk = "Minimal"
        diagnosis = "Normal white matter appearance."
        recommendation = "No MS-related abnormalities detected."

    # send top heatmap
    top_cam = cams[len(cams)//2] if cams else np.zeros((64,64,3))
    _, buf = cv2.imencode(".png", top_cam)
    heat_hex = buf.tobytes().hex()

    return JSONResponse({
        "score": score,
        "risk_level": risk,
        "diagnosis": diagnosis,
        "recommendation": recommendation,
        "heatmap": heat_hex
    })
