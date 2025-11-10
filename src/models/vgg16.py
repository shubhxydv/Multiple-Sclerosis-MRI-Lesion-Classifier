import torch.nn as nn
from torchvision.models import vgg16

def get_vgg16():
    model = vgg16(weights=None)
    model.features[0] = nn.Conv2d(1, 64, kernel_size=3, padding=1)
    model.classifier[-1] = nn.Linear(4096, 1)
    return model
