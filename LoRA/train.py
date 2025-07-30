from transformers import GPT2Model
from adapmodel import GPTBlockWithAdapter

model = GPT2Model.from_pretrained("openai-community/gpt2")
print(model)

for i, block in enumerate(model.h):
    model.h[i] = GPTBlockWithAdapter(block, bottleneck_dim=64)