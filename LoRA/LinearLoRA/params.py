import torch

CHARSET="abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"

model_name = "captchat-resnet50-grayscale"

batchsize = 100
learning_rate = 0.001
epochs = 100

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if __name__=="__main__":
    print(device)