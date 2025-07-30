import os, tqdm

from PIL import Image
import numpy as np

import torch
from torch.utils.data import DataLoader, Dataset

import torchvision
from torchvision import transforms

from params import *


class CaptchaDataset(Dataset):
    def __init__(self, path, transform):
        super(CaptchaDataset, self).__init__()
        self.x = []
        self.y = []
        for filename in tqdm.tqdm(os.listdir(path)):
            label = filename.split(".")[0]
            self.y.append(label)
            im = Image.open(os.path.join(path, filename))
            self.x.append(transform(im))
        self.x = torch.stack(self.x)

    def text_to_tensor(self, text):
        return torch.tensor([float(CHARSET.index(c)) for c in text])
    
    def __getitem__(self, index):
        return self.x[index], self.text_to_tensor(self.y[index])
    
    def __len__(self):
        return len(self.y)


T = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
])

trainset = CaptchaDataset("./data/CAPTCHA", T)
train_data = DataLoader(trainset, batch_size=batchsize, shuffle=True)

if __name__=="__main__":
    for x, y in train_data:
        print(x.size())
        print(y.size())
        break