import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import cv2, torch, numpy as np
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import BinaryClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image

from src.models.resnet18 import get_resnet18
from src.dataio.patch_dataset import PatchDataset

def to_uint8(img01):
    img01 = np.clip(img01, 0.0, 1.0)
    return (img01 * 255).astype(np.uint8)

def clahe_01(img01):
    u8 = to_uint8(img01)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4,4))
    eq = clahe.apply(u8)
    return eq.astype(np.float32) / 255.0

model = get_resnet18()
model.load_state_dict(torch.load("outputs/resnet18_final.pth", map_location="cpu"))
model.eval()

ds = PatchDataset(max_patches=200, balance=True)
nawm_idx = np.where(ds.Y == 0)[0]
idx = int(nawm_idx[len(nawm_idx)//2])
patch, _ = ds[idx]
img01 = patch.squeeze().numpy()
disp01 = clahe_01(img01)

input_tensor = torch.from_numpy(img01).unsqueeze(0).unsqueeze(0).float()
cam = GradCAM(model, target_layers=[model.layer4[-1]])
grayscale = cam(input_tensor, targets=[BinaryClassifierOutputTarget(0)])[0]

grayscale = cv2.GaussianBlur(grayscale, (7,7), 0)
mn, mx = np.percentile(grayscale, 2), np.percentile(grayscale, 98)
grayscale = np.clip((grayscale - mn) / (mx - mn + 1e-6), 0, 1)

disp_rgb = np.dstack([disp01]*3).astype(np.float32)
overlay = show_cam_on_image(disp_rgb, grayscale, use_rgb=True)
heatmap = cv2.applyColorMap(to_uint8(grayscale), cv2.COLORMAP_JET)

os.makedirs("reports/results", exist_ok=True)
cv2.imwrite("reports/results/nawm_slice.png", to_uint8(disp01))
cv2.imwrite("reports/results/nawm_heatmap.png", heatmap)
cv2.imwrite("reports/results/nawm_overlay.png", to_uint8(overlay))
print("✅ NAWM CAM saved at reports/results/")
