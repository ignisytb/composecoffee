import torch

CHARSET="abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"

batchsize = 10
learning_rate = 0.001
epochs = 100

inputsize = (3, 40, 150)
outputsize = (5, 62)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if __name__=="__main__":
    print(device)