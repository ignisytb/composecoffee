import torch
import torch.nn as nn
import torch.nn.functional as F

from RNN import SimpleSeq2Seq

from params import *

vocab_size = tokenizer.vocab_size
model = SimpleSeq2Seq(vocab_size, vocab_size)
model.load_state_dict(torch.load(f"./model/{model_name}.pt")["model_state_dict"])
model.eval()

def translate_sentence(sentence, max_len=64):
    # 1. 입력 문장 토크나이즈
    encoded = tokenizer.encode(sentence, return_tensors="pt")

    # 2. 디코더 입력 시작: 그냥 <pad> 하나 넣고 시작
    decoder_input = torch.tensor([[tokenizer.pad_token_id]])

    for _ in range(max_len):
        output = model(encoded, decoder_input)
        next_token = output[:, -1, :].argmax(-1, keepdim=True)

        # 종료 조건: 반복적으로 <pad>만 나오는 경우
        if next_token.item() == tokenizer.pad_token_id:
            break

        decoder_input = torch.cat([decoder_input, next_token], dim=1)

    output_tokens = decoder_input[0].tolist()[1:]  # 첫 <pad>는 제거
    decoded = tokenizer.decode(output_tokens, skip_special_tokens=True)
    return decoded

# 예시
src_sentence = "안녕하세요?"
translation = translate_sentence(src_sentence)
print("Input:", src_sentence)
print("Output:", translation)