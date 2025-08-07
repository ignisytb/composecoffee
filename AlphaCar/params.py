import torch

batchsize=10

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")