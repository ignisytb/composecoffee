import datetime

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter

from ResNet50 import ResNet50
from params import *
from captcha_dataset import train_data, validation_data, test_data

writer = SummaryWriter()

model = ResNet50(1).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr = learning_rate)
epoch = 0


start = datetime.datetime.now()


for epoch in range(epoch, epochs):

    model.train()
    ##### Train #####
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

    ##### Validation #####
    tot_loss = 0
    model.eval()
    with torch.no_grad():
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

    spentime = datetime.datetime.now()-start
    print(f"Time: {spentime.total_seconds()} sec | Epoch [{epoch+1}/{epochs}] | Train Loss: {train_avg_loss:.4f} | Valid Loss: {valid_avg_loss:.4f}")

    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': train_avg_loss,
    }, f"./model/{model_name}.pt")

torch.save({
    'epoch': epoch,
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'loss': train_avg_loss,
}, f"./model/{model_name}.pt")

writer.flush()
writer.close()


tot_loss = 0
model.eval()
with torch.no_grad():
    for x, y in train_data:
        x, y = x.to(device), y.long().to(device)

        outputs = model(x)
        loss = sum(
            criterion(outputs[:, i, :], y[:, i])
            for i in range(5)
        )

        tot_loss += loss.item()

test_avg_loss = tot_loss / len(train_data)

print(f"Test Avg Loss: {test_avg_loss:.4f}")