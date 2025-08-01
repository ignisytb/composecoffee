import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import AutoModelForCausalLM

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

modelname = "meta-llama/Llama-3.1-8B"

model = AutoModelForCausalLM.from_pretrained(modelname).to(device)

for name, module in model.named_modules():
    print(name, module)