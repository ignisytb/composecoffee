좀 뒤늦게 작성하는 연구 노트
- NLP 쪽은 아에 아는게 없어서 "실험"이 필요했고, 그래서 작성해보는 연구 노트임.

### Aug01_16-18-47_DESKTOP-58S883N
- 얘가 뭐였는지 기억이 잘 안남...
- 아마 모델 구성이 잘 안된 상태에서 학습 돌렸던 친구였던 것으로 기억함.
- Loss에 유의미한 변화가 없길래 10 epoch 정도에서 정지함.

### Aug02_09-54-30_DESKTOP-58S883N (SimpleS2S-test.pt)
- 얘가 그래도 좀 정상적으로 세팅하고 준비 과정 거친 뒤에 만들어본 코드임.
- 학습은 어느정도 되는것 같음. (Loss가 줄어드는 모습이 보임)
- 근데 Validation Loss가 안 줄어듬.
- 아마 EOS 설정을 안해놔서 문장을 끝마치지 못하는 거 같음.
- EOS 없이 padding으로만 문장의 "끝"을 정의하게 되었는데, 사실 이것도 잘 작동을 안할 수도 있을 거 같은게, 어디선가 padding을 지워버리는 코드를 작성했던거 같은데 없네?
- => 아마 이래서 어느정도 학습은 되었나봄...
- 사실 padding 없이도 sequence size가 맞춰저 있으니깐 그 길이에 맞춰서 text generate 하는 부분은 알아서 학습이 되었을 것 같기도 함.
- 다음 학습은 EOS랑 dataset 생성 부분 (특히 Tokenizer)에 대해서 좀 더 공부해서 확실히 적용한 다음에 해볼 예정

### Aug04_15-57-03_DESKTOP-58S883N (~~Seq2Seq-100-001.pt~~)
- BOS/EOS 추가했고, Encoder/Decoder 디자인을 개선했음.
- 그래도 loss가 epoch 지남에 따라 줄어드는게 보이긴 함.
- 일단 적당한 길이의 Token Sequence는 만듦. 근데 내용의 정확도가 좀 많이 떨어지는거 같음...

### Aug05_12-49-37_DESKTOP-58S883N (~~Seq2Seq-100-001.pt~~)
- Dataset이 너무 말도 안되게 커서 학습 속도가 느린 것으로 판단.
    - Dataset size를 이전의 0.1배해서 학습 진행
- ㅅㅂㅅㅂㅅㅂㅅㅂ 지금까지 pad_token_id가 0인줄 알고 max_len 맞출 때 padding으로 맞추고 있었음;;
- batch size를 10으로 줄였음
- lr을 0.01으로 증가

### Aug05_18-18-04_DESKTOP-58S883N (~~Seq2Seq-100-001.pt~~)
- padding 다시 잘 해줌

### Aug06_20-51-43_DESKTOP-58S883N (Seq2Seq-100-001.pt)
- batch size를 100으로 다시 증가, lr을 0.001으로 다시 감소