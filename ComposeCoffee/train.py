import datetime

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter

from RNN import SimpleSeq2Seq
from params import *
from enkodataset import train_data, validation_data

writer = SummaryWriter()
vocab_size = tokenizer.vocab_size

model = SimpleSeq2Seq(vocab_size, vocab_size).to(device)
criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_token_id)
optimizer = optim.Adam(model.parameters(), lr = learning_rate)
epoch = 0


start = datetime.datetime.now()

for epoch in range(epoch, epochs):

    model.train()
    ##### Train #####
    tot_loss = 0

    for x, y in train_data:
        x, y = x.to(device), y.to(device)
        y_input = y[:, :-1]
        y_target = y[:, 1:]

        optimizer.zero_grad()
        outputs = model(x, y_input)

        loss = criterion(outputs.reshape(-1, outputs.shape[-1]), y_target.reshape(-1))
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
            x, y = x.to(device), y.to(device)
            y_input = y[:, :-1]
            y_target = y[:, 1:]

            outputs = model(x, y_input)

            loss = criterion(outputs.reshape(-1, outputs.shape[-1]), y_target.reshape(-1))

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