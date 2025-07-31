import os, tqdm

from PIL import Image
import numpy as np

import torch
from torch.utils.data import DataLoader, Dataset, random_split, ConcatDataset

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
    transforms.Resize((112, 112)),
    transforms.Grayscale(num_output_channels=1),
    transforms.Normalize(mean=(0.5), std=(0.5)),
])

dataset1 = CaptchaDataset("C:\\Users\\ksaya\\Documents\\DGIST\\UGRP\\fine-tuning\\LoRA\\LinearLoRA\\data\\CAPTCHA\\1", T)
dataset2 = CaptchaDataset("C:\\Users\\ksaya\\Documents\\DGIST\\UGRP\\fine-tuning\\LoRA\\LinearLoRA\\data\\CAPTCHA\\2", T)
dataset = ConcatDataset([dataset1, dataset2])

dataset_size = len(dataset)
train_size = int(dataset_size * 0.8)
validation_size = int(dataset_size * 0.1)
test_size = dataset_size - train_size - validation_size

train_dataset, validation_dataset, test_dataset = random_split(dataset, [train_size, validation_size, test_size])

train_data = DataLoader(train_dataset, batch_size=batchsize, shuffle=True)
validation_data = DataLoader(validation_dataset, batch_size=batchsize, shuffle=True)
test_data = DataLoader(test_dataset, batch_size=batchsize, shuffle=True)

if __name__=="__main__":
    for x, y in train_data:
        print(x.size())
        print(y.size())
        break