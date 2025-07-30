import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

import torchvision
import torchvision.transforms as transforms

from params import *


class MyDataset(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset
    
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, index):
        image, label = self.dataset[index]
        label_one_hot = F.one_hot(torch.tensor(label), num_classes=10).float()
        return image, label_one_hot

T = transforms.Compose([
    transforms.Resize((300, 300)),
    transforms.CenterCrop(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.2),
    transforms.RandomHorizontalFlip(p = 1),
    transforms.PILToTensor(),
    transforms.ConvertImageDtype(torch.float),
])

train_data = MyDataset(torchvision.datasets.MNIST("./data", train=True, download=True, transform=T))
train_loader = DataLoader(dataset=train_data, batch_size=batchsize, shuffle=True)

test_data = MyDataset(torchvision.datasets.MNIST("./data", train=False, download=True, transform=T))
test_loader = DataLoader(dataset=test_data, batch_size=batchsize, shuffle=True)

if __name__=="__main__":
    for x, y in train_loader:
        print(x.size())
        print(y.size())
        break