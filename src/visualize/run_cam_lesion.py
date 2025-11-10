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
    eq01 = eq.astype(np.float32) / 255.0
    return eq01

# --- model ---
model = get_resnet18()
model.load_state_dict(torch.load("outputs/resnet18_final.pth", map_location="cpu"))
model.eval()

# --- data (balanced small set just for CAM demo) ---
ds = PatchDataset(max_patches=200, balance=True)
lesion_idx = np.where(ds.Y == 1)[0]
if len(lesion_idx) == 0:
    raise RuntimeError("❌ No lesion patches found!")

idx = int(lesion_idx[len(lesion_idx)//2])
patch, _ = ds[idx]  # (1,64,64)
img01 = patch.squeeze().numpy()            # [0,1]

# enhance only for display
disp01 = clahe_01(img01)

# grad-cam
input_tensor = torch.from_numpy(img01).unsqueeze(0).unsqueeze(0).float()  # (1,1,64,64)
cam = GradCAM(model, target_layers=[model.layer4[-1]])
grayscale = cam(input_tensor, targets=[BinaryClassifierOutputTarget(1)])[0]  # (64,64_
