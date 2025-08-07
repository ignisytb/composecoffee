import torch
import torch.nn as nn
import torch.nn.functional as F

import math

class LoRALinear(nn.Module):
    def __init__(self, base_layer: nn.Linear, r=8, lora_alpha=32, dropout=0.0):
        super().__init__()
        self.r = r
        self.lora_alpha = lora_alpha
        self.scaling = lora_alpha / r
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        # 원래 Linear layer
        self.base = base_layer
        self.base.weight.requires_grad = False  # freeze

        # LoRA Low-rank adapter
        self.lora_A = nn.Linear(self.base.in_features, r, bias=False)
        self.lora_B = nn.Linear(r, self.base.out_features, bias=False)

        # 초기화
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x):
        base_out = self.base(x)
        lora_out = self.lora_B(self.lora_A(self.dropout(x))) * self.scaling
        return base_out + lora_out

def apply_lora_to_llama_qv(model, target_modules=["q_proj", "v_proj"], r=8, lora_alpha=32, dropout=0.05):
    for name, module in model.named_modules():
        if any(name.endswith(tm) for tm in target_modules):
            parent = get_parent_module(model, name)
            layer_name = name.split(".")[-1]
            base_linear = getattr(parent, layer_name)

            # LoRA 대체
            lora_layer = LoRALinear(base_linear, r=r, lora_alpha=lora_alpha, dropout=dropout)
            setattr(parent, layer_name, lora_layer)

def get_parent_module(model, module_name):
    # "model.layers.12.self_attn.q_proj" → model.layers[12].self_attn
    parts = module_name.split(".")
    obj = model
    for p in parts[:-1]:
        if p.isdigit():
            obj = obj[int(p)]
        else:
            obj = getattr(obj, p)
    return obj
