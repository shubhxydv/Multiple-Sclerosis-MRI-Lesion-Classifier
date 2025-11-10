import torch.nn as nn
from torchvision.models import swin_t

def get_swin_tiny():
    model = swin_t(weights=None)
    model.features[0][0] = nn.Conv2d(1, 96, kernel_size=4, stride=4, padding=0)
    model.head = nn.Linear(768, 1)
    return model
