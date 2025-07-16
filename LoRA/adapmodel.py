import torch
import torch.nn as nn
import torch.nn.functional as F

class Adapter(nn.Module):
    def __init__(self, d_model: int, bottleneck_dim: int = 64):
        super(Adapter, self).__init__()
        self.down = nn.Linear(d_model, bottleneck_dim)
        self.activation = nn.ReLU()
        self.up = nn.Linear(bottleneck_dim, d_model)

    def forward(self, x):
        residual = x
        x = self.down(x)
        x = self.activation(x)
        x = self.up(x)
        return x + residual

class GPTBlockWithAdapter(nn.Module):
    def __init__(self, original_block, bottleneck_dim=64):
        super().__init__()
        self.ln_1 = original_block.ln_1
        self.attn = original_block.attn
        self.adapter_attn = Adapter(original_block.attn.c_proj.nf, bottleneck_dim)

        self.ln_2 = original_block.ln_2
        self.mlp = original_block.mlp
        self.adapter_ffn = Adapter(original_block.mlp.c_proj.nf, bottleneck_dim)

    def forward(self, x):
        x = x + self.adapter_attn(self.attn(self.ln_1(x)))
        x = x + self.adapter_ffn(self.mlp(self.ln_2(x)))
        return x
