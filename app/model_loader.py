import torch
from src.models.resnet18 import get_resnet18

model_path = "outputs/resnet18_final.pth"

model = get_resnet18()
model.load_state_dict(torch.load(model_path, map_location="cpu"))
model.eval()
