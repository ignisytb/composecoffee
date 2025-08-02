from PIL import Image
import numpy as np
import cv2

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

img = Image.open("./data/test/1af4K.jpg").convert("RGB")

img_np = T(img).numpy()
img_np = np.transpose(img_np, (1, 2, 0))
img_np = ((img_np + 1) * 127.5).astype(np.uint8)
if img_np.shape[2] == 1:
    img_np = img_np[:, :, 0]
cv2.imshow("hello", img_np)
cv2.waitKey(0)
cv2.destroyAllWindows()

img = [T(img)]
img = torch.stack(img)
outputs = model(img)
print(outputs.shape)
outputs = F.softmax(outputs, 2)
for i in outputs[0]:
    print(CHARSET[np.argmax(i.detach().numpy(),0)], end="")
print()