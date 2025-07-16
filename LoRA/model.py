import torch
import torch.nn as nn
import torch.nn.functional as F

class UNetBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.GroupNorm(8, out_ch)
            nn.LeLU()
        )
    
    def forward(self, x):
        return self.conv(x)

class UNet(nn.Module):
    def __init__(self, in_ch=4, cond_ch=768):
        super().__init__()
        self.down = UNetBlock(in_ch, 64)
        self.middle = UNetBlock(64, 64)
        self.up = UNetBlock(64, in_ch)

        self.time_embed = nn.Linear(1, 64)
        self.text_proj = nn.Linear(cond_ch, 64)

    def forward(self, x, t, text_emb):
        t_embed = self.time_embed(t.unsqueeze(1))
        text_embed = self.text_proj(text_emb)

        h = self.down(x)
        h = h + t_embed.view(-1, 64, 1, 1) + text_embed.view(-1, 64, 1, 1)
        h = self.middle(h)
        return self.up(h)