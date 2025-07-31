import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from params import *

from captcha_dataset import train_data

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 1, stride)
        self.bn1 = nn.BatchNorm2d(out_channels)

        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1)
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.conv3 = nn.Conv2d(out_channels, out_channels*4, 1, 1)
        self.bn3 = nn.BatchNorm2d(out_channels*4)

        self.downsample = downsample
    
    def forward(self, x):
        identity = x

        if self.downsample != None:
            identity = self.downsample(x)

        x = self.bn1(self.conv1(x))
        x = F.relu(x)
        
        x = self.bn2(self.conv2(x))
        x = F.relu(x)

        x = self.bn3(self.conv3(x))
        x += identity

        return F.relu(x)

class ResNet50(nn.Module):
    def __init__(
        self,
        in_channel,
    ):
        super().__init__()
        
        self.conv1 = nn.Conv2d(in_channel, 64, 7, 2, 3)
        self.bn1 = nn.BatchNorm2d(64)
        self.pool1 = nn.MaxPool2d(3, 2, 1)
        
        self.in_channel = 64

        self.layer1 = self._layer(64, 3)
        self.layer2 = self._layer(128, 4, 2)
        self.layer3 = self._layer(256, 6, 2)
        self.layer4 = self._layer(512, 3, 2)

        self.avgpool = nn.AdaptiveMaxPool2d((1,1))
        self.fc = nn.Linear(2048, 5*62)
    
    def _layer(self, out_channel, block, stride=1):
        downsample = None
        if stride!=1 or self.in_channel != out_channel*4:
            downsample = nn.Sequential(
                nn.Conv2d(self.in_channel, out_channel*4, 1, stride),
                nn.BatchNorm2d(out_channel*4)
            )
        
        layers = [Block(self.in_channel, out_channel, stride, downsample)]
        self.in_channel = out_channel * 4

        for _ in range(1, block):
            layers.append(Block(self.in_channel, out_channel))
            self.in_channel = out_channel * 4
        
        return nn.Sequential(*layers)
        
    
    def forward(self, x):
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)

        x = self.fc(x)
        x = x.view(-1, 5, 62)

        return x

if __name__ == "__main__":
    model = ResNet50(1)

    for x, y in train_data:
        x, y = x, y.long()

        outputs = model(x)
        print(outputs.size())
        print(y.size())