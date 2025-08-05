import torch
import torch.nn as nn
import torch.nn.functional as F

import math


class LoRALinear(nn.Module):
    def __init__(self, base_layer, r=8, alpha=1.0, dropout=0.0):
        super().__init__()
        self.base_layer = base_layer
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r

        self.lora_A = nn.Parameter(torch.zeros((r, base_layer.in_features)))
        self.lora_B = nn.Parameter(torch.zeros((base_layer.out_features, r)))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

        self.dropout = nn.Dropout(p=dropout)
    
    def forward(self, x):
        out = self.base_layer(x)
        lora = self.dropout(x) @ self.lora_A.T
        lora = lora @ self.lora_B.T
        return out + self.scaling * lora