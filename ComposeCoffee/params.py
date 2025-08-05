import torch
from transformers import AutoTokenizer

model_name = "Seq2Seq-100-001"

batchsize = 100
epochs = 100
learning_rate = 0.001

tokenizer = AutoTokenizer.from_pretrained("Helsinki-NLP/opus-mt-ko-en")
special_tokens_dict = {"bos_token": "<sos>"}
tokenizer.add_special_tokens(special_tokens_dict)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if __name__ == "__main__":
    x = "hello world"

    x = tokenizer(
        x, max_length=64, return_tensors="pt", truncation=True
    )["input_ids"].squeeze(0)
    x = torch.cat([
        torch.tensor([tokenizer.bos_token_id]),
        x,
    ])
    
    print(tokenizer.decode(torch.tensor([0])))