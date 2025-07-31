import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter

from LargeModel import LargeCNN
from params import *
from captcha_dataset import train_data, validation_data, test_data

writer = SummaryWriter()

model = LargeCNN(1).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr = learning_rate)
epoch = 0


try:
    cp = torch.load("./model/?.pt")
except:
    cp = None

if cp:
    model.load_state_dict(cp['model_state_dict'])
    optimizer.load_state_dict(cp['optimizer_state_dict'])
    epoch = cp['epoch']



for epoch in range(epoch, epochs):

    model.train()
    tot_loss = 0

    for x, y in train_data:
        x, y = x.to(device), y.long().to(device)

        optimizer.zero_grad()
        outputs = model(x)
        loss = sum(
            criterion(outputs[:, i, :], y[:, i])
            for i in range(5)
        )
        loss.backward()
        optimizer.step()

        tot_loss += loss.item()
    
    train_avg_loss = tot_loss / len(train_data)
    writer.add_scalar("Loss/train", train_avg_loss, epoch)

    tot_loss = 0

    for x, y in validation_data:
        x, y = x.to(device), y.long().to(device)

        outputs = model(x)
        loss = sum(
            criterion(outputs[:, i, :], y[:, i])
            for i in range(5)
        )

        tot_loss += loss.item()
    
    valid_avg_loss = tot_loss / len(validation_data)
    writer.add_scalar("Loss/valid", valid_avg_loss, epoch)
    
    sftmax = F.softmax(outputs, dim=1)
    epsilon = 1e-18
    entropy = -torch.sum(sftmax * torch.log(sftmax + epsilon), dim=1)
    writer.add_scalar("Entropy", entropy, epoch)

    print(f"Epoch [{epoch+1}/{epochs}] | Train Loss: {train_avg_loss:.4f} | Valid Loss: {valid_avg_loss:.4f}")

    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': train_avg_loss,
    }, f"./model/captcha-resnet.pt")

torch.save({
    'epoch': epoch,
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'loss': train_avg_loss,
}, f"./model/captcha-resnet.pt")

writer.flush()
writer.close()

tot_loss = 0

for x, y in test_data:
    x, y = x.to(device), y.long().to(device)

    outputs = model(x)
    loss = sum(
        criterion(outputs[:, i, :], y[:, i])
        for i in range(5)
    )

    tot_loss += loss.item()

test_loss = tot_loss / len(test_data)
print(f"Test Loss: {test_loss:.4f}")