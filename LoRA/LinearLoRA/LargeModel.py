import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from captcha_dataset import train_data
from params import *

class LargeCNN(nn.Module):
    def __init__(
        self,
    ):
        super(LargeCNN, self).__init__()
        self.seq1 = nn.Sequential(
            nn.Conv2d(3, 100, 5, 1, 2),
            nn.Conv2d(100, 200, 5, 1, 2),
            nn.Conv2d(200, 500, 5, 1, 2),
        )
        self.seq2 = nn.Sequential(
            nn.Conv2d(500, 200, 5, 1, 2),
            nn.Conv2d(200, 50, 5, 1, 2),
            nn.Conv2d(50, 5, 5, 1, 2),
        )
        self.flatten = nn.Flatten(start_dim=1)
        self.linear = nn.Linear(30000, 5)
    
    def forward(self, x):
        x = self.seq1(x)
        x = self.seq2(x)
        x = self.flatten(x)
        x = self.linear(x)
        return x

if __name__ == "__main__":
    model = LargeCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr = learning_rate)
    losses = []
    

    for epoch in range(epochs):

        model.train()
        tot_loss = 0

        for x, y in train_data:
            x, y = x.to(device), y.to(device)

            optimizer.zero_grad()
            outputs = model(x)
            loss = criterion(outputs, y)
            loss.backward()
            optimizer.step()

            tot_loss += loss.item()
        
        avg_loss = tot_loss / len(train_data)
        print(f"Epoch [{epoch+1}/{epochs}] Loss: {avg_loss:.4f}")