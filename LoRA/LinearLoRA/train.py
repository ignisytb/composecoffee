import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from LargeModel import LargeCNN
from params import *
from captcha_dataset import train_data

import matplotlib.pyplot as plt
import numpy as np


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

    losses.append(avg_loss)
    print(f"Epoch [{epoch+1}/{epochs}] Loss: {avg_loss:.4f}")

torch.save(model.state_dict(), f"./model/3-500-5-normalize.pt")

x = np.arange(1, epochs+1)
y = np.array(losses)
plt.plot(x, y, 'bo--')
plt.xlabel("Epochs")
plt.xlabel("Loss")
plt.show()