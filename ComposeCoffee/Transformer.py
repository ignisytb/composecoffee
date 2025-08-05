import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionBlock(nn.Module):
    def __init__(self, )


class Simple_Transformer(nn.Module):
    def __init__(self, vocab_size):
        self.embed = nn.Embedding(vocab_size, 4096)

        