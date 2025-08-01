from PIL import Image
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

from torchvision import transforms

from ResNet50 import ResNet50

from params import *

model = ResNet50(1)
model.load_state_dict(torch.load(f"./model/{model_name}.pt")["model_state_dict"])

T = transforms.Compose([
    transforms.ToTensor(),
    transforms.Resize((112, 112)),
    transforms.Grayscale(num_output_channels=1),
    transforms.Normalize(mean=(0.5), std=(0.5)),
])

img = Image.open("./data/test/test.jpg").convert("RGB")
img = [T(img)]
img = torch.stack(img)
outputs = model(img)
print(outputs.shape)
outputs = F.softmax(outputs, 2)
for i in outputs[0]:
    print(CHARSET[np.argmax(i.detach().numpy(),0)], end="")
print()