import torch
from transformers import AutoTokenizer

model_name = "SimpleS2S-test"

batchsize = 100
epochs = 100
learning_rate = 0.001

tokenizer = AutoTokenizer.from_pretrained("Helsinki-NLP/opus-mt-ko-en")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")