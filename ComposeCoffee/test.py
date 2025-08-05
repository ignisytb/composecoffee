import torch
import torch.nn as nn
from RNN import Seq2Seq, Encoder, Decoder
from params import *  # tokenizer, model_name, device


device = torch.device("cpu")
# 모델 불러오기
vocab_size = tokenizer.vocab_size + 1
enc = Encoder(vocab_size, 256, 512).to(device)
dec = Decoder(vocab_size, 256, 512).to(device)
model = Seq2Seq(enc, dec).to(device)
model.load_state_dict(torch.load(f"./model/{model_name}.pt")["model_state_dict"])
model.eval()

def translate_sentence(sentence, max_len=64):
    model.eval()

    # 1. 입력 문장 토크나이즈 및 BOS 추가
    tokens = tokenizer.encode(sentence, return_tensors="pt", truncation=True, max_length=max_len).squeeze(0)
    tokens = torch.cat([
        torch.tensor([tokenizer.bos_token_id]),  # optional, if model trained that way
        tokens
    ]).unsqueeze(0).to(device)  # (1, seq_len)

    # 2. 인코더 실행
    with torch.no_grad():
        hidden, cell = model.encoder(tokens)

    # 3. 디코더 반복 시작
    input_token = torch.tensor([tokenizer.bos_token_id], device=device)  # decoder 시작 token
    outputs = []

    for _ in range(max_len):
        with torch.no_grad():
            output, hidden, cell = model.decoder(input_token, hidden, cell)

        pred_token = output.argmax(1).item()
        if pred_token == tokenizer.eos_token_id:
            break
        outputs.append(pred_token)
        input_token = torch.tensor([pred_token], device=device)

    # 4. 결과 디코딩
    translation = tokenizer.decode(
        [t for t in outputs if 0 <= t < tokenizer.vocab_size],
        skip_special_tokens=True,
    )
    return translation

# ✅ 테스트 코드
if __name__ == "__main__":
    test_sentences = [
        "안녕하세요?",
        "이 문장은 테스트입니다.",
        "오늘 날씨 어때요?",
        "나는 파이토치를 좋아합니다.",
    ]

    for s in test_sentences:
        translated = translate_sentence(s)
        print(f"[SRC] {s}")
        print(f"[TRG] {translated}")
        print("-" * 30)
