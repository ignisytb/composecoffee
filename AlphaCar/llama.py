import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import AutoTokenizer, AutoModelForCausalLM

from lora import apply_lora_to_llama_qv, LoRALinear
from params import device

tokenizer = AutoTokenizer.from_pretrained("meta-llama/Meta-Llama-3-8B")
model = AutoModelForCausalLM.from_pretrained("meta-llama/Meta-Llama-3-8B")

with open("./model_describe/llama-3-8B.txt", 'w', encoding="UTF-8") as f:
    for name, module in model.named_modules():
        f.write(str(module))
        break

model.eval()

prompt = "Chat GPT는"
inputs = tokenizer(prompt, return_tensors="pt")

with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens = 50,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
        repetition_penalty=1.1
    )

generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
print(generated_text)


apply_lora_to_llama_qv(model, target_modules=["q_proj", "v_proj"], r=8, lora_alpha=32, dropout=0.05)

# 확인
for name, module in model.named_modules():
    if isinstance(module, LoRALinear):
        print(f"✅ LoRA applied to {name}")

with open("./model_describe/llama-3-8B-lora.txt", 'w', encoding="UTF-8") as f:
    for name, module in model.named_modules():
        f.write(str(module))
        break

inputs = tokenizer(prompt, return_tensors="pt")

with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens = 50,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
        repetition_penalty=1.1
    )

generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
print(generated_text)