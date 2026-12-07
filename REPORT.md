# REPORT — mini GPT LLM 구현

코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성합니다.

## 0. 반·팀원

| 반   | 팀명  | 팀원  | 구현·리뷰 방식 |
| --- | --- | --- | -------- |
| 301 | 7   |     |          |

---

## 1. 전체 흐름

text -> token -> Dataset -> attention -> GPT -> loss·classification이 어떻게 연결되는지 설명합니다.
대표 tensor 상태는 `python tools/selfcheck.py --day 7 --trace`로 확인할 수 있습니다.

```text
text
-> UTF-8 bytes / BPE token IDs
-> next-token Dataset (input, target)        (2, 8) / (2, 8)
-> tok_emb + pos_emb                         (2, 8, 32)
-> causal multi-head self-attention          (2, 4, 8, 8) -> (2, 8, 32)
-> TransformerBlock x N                      (2, 8, 32)
-> final_norm -> out_head                    (2, 8, 300)
-> cross entropy loss / 다음 token 생성
-> out_head 교체 -> 마지막 non-pad 위치 logits (2, 2)
```

설명
1. 텍스트를 utf-8 바이트로 인코딩하고, BPE 토크나이저를 통해 토큰 ID가 들어있는 리스트로 바뀐다.
2. context_length = 32이라 토큰 32개짜리 (입력, 타겟) 학습 데이터셋이 만들어진다.
3. 토큰 임베딩과 위치 임베딩을 broadcast 덧셈하여 입력 임베딩을 구한다.
4. head를 분리하고 어텐션 점수 계산 후, mask를 씌우고 softmax를 계산한 뒤 head를 합친다.
5. 입력 임베딩이 N개의 트랜스포머 블록을 거치고, 나온 출력을 마지막으로 정규화하여 최종 logit을 구한다.
6. logit에서 확률을 뽑아내고, 손실을 구한 다음 파라미터를 갱신한다.
7. out_head를 감성 분류용으로 바꿀 수 있고, 이때는 토큰의 길이가 가변이므로 마지막 위치가 아니라 마지막 "non-pad" 위치를 봐야 한다.

---

## 2. 핵심 구현

판단한 지점과 틀리기 쉬운 부분을 씁니다.

### 2.1 BPE (`get_pair_counts`, `merge_pair`, `train`)
`max` 함수로 가장 작은 토큰 ID를 뽑아낼 때 토큰 ID의 부호를 반전시키기
### 2.2 Dataset (`GPTDatasetV1`)·Embedding
데이터셋 구축할 때 범위를 벗어나면 더 이상 처리하지 않기
### 2.3 Attention (single-head, causal multi-head)
- `torch.masked_fill` 함수의 결과를 텐서에 새로 대입하기
- head 분리/결합할 때 텐서 전치하기 및 `contiguous()`로 메모리에 다시 쓰기
### 2.4 Block·GPT (LayerNorm, FeedForward, TransformerBlock, GPTModel, `calc_loss_batch`, generation)
- 임베딩 처리할 때 장치 설정 안 꼬이게 하기
- 텍스트 생성하는 함수에서 `context_size`만큼 잘라서 처리하기
### 2.5 분류 (`prepare_for_classification`, `last_token_logits`)
- 파라미터 얼리고 녹이는 구간 제대로 파악하기
- 분류할 때는 생성할 때와 다르게 마지막 non-pad 토큰의 위치를 계산하여 적용하기
	- 단, 모든 토큰이 pad이면 0번을 사용

---

## 3. 검증 결과

- 전체 테스트 결과 (`python tools/selfcheck.py --all`): 84개 모두 통과
- 초기 loss와 `ln(vocab_size)` 비교: 6.012 vs 5.704, ln(300)
- causal mask 확인 (mask 적용 전·후 attention matrix, 미래 token 변경 실험)
```
weight shape (B, H, T, T): (1, 2, 5, 5)

causal_mask=True  (head 0) — 상삼각이 0이어야 합니다
tensor([[1.0000, 0.0000, 0.0000, 0.0000, 0.0000],
        [0.4320, 0.5680, 0.0000, 0.0000, 0.0000],
        [0.4480, 0.2830, 0.2690, 0.0000, 0.0000],
        [0.2280, 0.2320, 0.2770, 0.2630, 0.0000],
        [0.1510, 0.2340, 0.2700, 0.2310, 0.1140]], grad_fn=<RoundBackward1>)

causal_mask=False (head 0) — 미래 위치도 봅니다
tensor([[0.1950, 0.2490, 0.1890, 0.2140, 0.1550],
        [0.1740, 0.2280, 0.2240, 0.2110, 0.1640],
        [0.2180, 0.1380, 0.1310, 0.1610, 0.3520],
        [0.1810, 0.1840, 0.2200, 0.2080, 0.2060],
        [0.1510, 0.2340, 0.2700, 0.2310, 0.1140]], grad_fn=<RoundBackward1>)

두 결과의 마지막 줄은 대각선을 가리지 않았으므로 똑같은 값이 나오는게 정상

"AssertionError: 미래 token을 바꿨더니 과거 출력이 변했습니다. 정보 누출이 있습니다."
최종적으로 위 메시지가 나오지 않았으므로 미래 token 변경 테스트 성공
```
- tiny-batch overfit: 초기 loss 5.6743 -> 최종 loss 0.0042 (150 step)

---

## 4. 규모별 실행

완료하지 못한 규모는 중단한 위치, 실행 환경, 확인한 결과를 기록합니다.

| 규모    | vocab | context | parameter 수 | step | 실행 범위 | train loss 변화  | validation loss 변화 |
| ----- | ----: | ------: | ----------: | ---: | ----- | -------------- | ------------------ |
| Smoke |   300 |      32 |      140160 |   67 | 완료    | 5.750 -> 4.556 | 5.802 -> 4.434     |
| Light |  1000 |      64 |      660224 |  800 | 완료    | 7.094 -> 5.459 | 7.063 -> 5.632     |
| Basic |  3000 |     128 |     2954112 |  784 | 완료    | 8.161 -> 6.741 | 8.162 -> 6.805     |

- 실행 환경 (로컬 CPU / Colab GPU 등)
	- NVIDIA RTX 4070 Laptop, torch 2.15.0-cu132
	- BPE 학습 및 인코딩은 CPU에서 진행하여 각각 878초, 380초 소요
- loss curve
![loss_basic](./fig/loss_basic.png)
- 완료한 가장 큰 규모의 생성 예시 (prompt, 생성 방식, 결과)
	- 입력: 이 영화는
	- 생성 방식: greedy
	- 결과: 이 영화는 **잘의 미화가 다만이면 이러지게 한다. 이러지지 않는가 나다, 영화.. 이러운영화.. 이러지. 아가는 드라마. 이지... 정말. 이러운건 다가**
- 감성 분류 실행 조건 (backbone, 데이터 수, max_length, epoch)
    - backbone Light, train 4,000 / val 800, max_length 64, 3 epoch
- 감성 분류 loss, 관찰 정확도, 예측 예시
```
Train/Val loss: 0.562 / 0.714
Training accuracy: 76.25% | Validation accuracy: 58.75%
정답 부정 | 예측 긍정 | 개재미없다. 감독의 연출력의 한계
정답 긍정 | 예측 긍정 | 이제서야 보게된 대 명작 연출미가 정말 훌륭하다!!!!!!!!
정답 부정 | 예측 긍정 | 소주미라클을 만들어라
정답 긍정 | 예측 긍정 | 귀여운 캐릭터들도 많이 나와서 보러 가야 겠어요..
정답 부정 | 예측 부정 | 블랙 코미디가 싫어요.
```

---

## 5. 오류와 해결

| 증상 (오류 메시지)                                                                                                                                                  | 최소 입력                                                                         | 실제 tensor 상태·실패한 불변조건                                                                      | 원인                                                                                                             | 수정 후 검증                                                                                                                                  |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------- |
| (Day 4) `AssertionError: 미래 token을 바꿨더니 과거 출력이 변했습니다. 정보 누출이 있습니다.` 예외 없이 테스트만 실패                                                                            | `test_changing_future_does_not_change_past`: 뒤쪽 token 4, 5번만 바꾼 두 입력          | 0~3번 위치 출력이 달라짐. "과거 출력은 미래 token에 의존하지 않는다"는 causal 불변조건이 깨짐                              | `attn_scores.masked_fill(mask, -torch.inf)`의 반환값을 대입하지 않음. `masked_fill`은 새 텐서를 반환하므로 원본 score에는 mask가 적용되지 않음 | 반환값을 대입하거나 in-place 방식으로 바꾼 뒤 Day 4 selfcheck 통과                                                                                         |
| (Day 4) `IndexError: The shape of the mask [3, 3] at index 0 does not match the shape of the indexed tensor [1, 3, 3] at index 0`. 노트북 traceback은 엉뚱한 줄을 가리킴 | score `(1, 3, 3)`, causal mask `(3, 3)`                                       | bool 인덱싱 `attn_scores[mask]`는 mask를 **앞쪽 축** `(B, T)`에 맞춤. B ≠ T라서 shape 불일치               | mask가 마지막 두 축 `(T, T)`에 맞아야 하는데 앞 축부터 정렬됨. traceback 줄 불일치는 파일 수정 후 커널이 옛 코드 객체로 줄 번호를 보고했기 때문                 | `attn_scores[..., mask] = -torch.inf`로 수정. `(2,3,3)`, `(2,4,3,3)`에서 shape 확인, `masked_fill` 결과와 `torch.equal` → True. Day 4 selfcheck 통과 |
| (Day 6) **오류 메시지 없음.** `test_model.py` 13개가 모두 통과했지만 블록 계산이 틀림                                                                                               | emb_dim=8, T=4, n_heads=2, drop_rate=0. FFN 가중치를 모두 0으로 만든 `TransformerBlock` | FFN 출력이 0이면 블록 출력은 `x + att(norm1(x))`여야 함. 실제로는 `out == x`가 True여서 attention 결과가 출력에서 사라짐 | FFN 경로의 shortcut으로 attention residual 결과가 아니라 **블록 입력 x**를 더함. "각 경로 직전의 x"를 블록 전체의 입력으로 잘못 해석                 | 경로마다 `shortcut = x`를 다시 저장하도록 수정. 같은 데모에서 `out == x` False, `out == x + att(norm1(x))` True. Day 6 selfcheck 13 passed                   |

---

## 6. 참고와 AI 사용

AI 사용 자체는 감점 사유가 아닙니다. 사용 사실과 검증 과정을 기록합니다.

| 출처 (교재 / HINTS.md 단계 / 동료 / AI) | 질문·참고 내용 | 먼저 시도한 것 | 직접 검증한 방법 |
|---|---|---|---|
| HINTS 2단계 + AI (Claude) | (Day 4) causal mask 적용 방법. `s[mask]`와 `s[..., mask]`의 축 정렬 차이, `masked_fill`(새 텐서 반환)과 in-place 대입의 차이 | `dir(torch)`로 `masked_fill`을 찾아 사용 → 대입 누락으로 정보 누출 실패. `attn_scores[mask]` → IndexError. 이전에 본 문법 `[..., mask]`로 통과했지만 이유를 몰라 질문 | 작은 텐서 `(2,3,3)`, `(2,4,3,3)`에서 인덱싱 결과 shape 확인. `[..., mask]`와 `masked_fill` 결과를 `torch.equal`로 비교 → True |
| AI (Claude) | (Day 4) 오류 메시지 해석. 노트북 traceback이 엉뚱한 줄을 가리키는 이유(파일 수정 후 커널의 코드 객체와 디스크 파일 불일치)와 IndexError, "정보 누출" assert 메시지의 의미 | 노트북 셀 실행 중 에러 확인. 기억나는 에러 문구("정보 누출")를 바탕으로 원인 추정 | 커널 재시작 후 셀 재실행. `tests/test_attention_practice.py`에서 해당 assert 메시지 위치 확인. 수정 후 Day 4 selfcheck 통과 (5번 섹션 참고) |
| AI (Claude) | (Day 6) selfcheck 재실행과 `TransformerBlock.forward` 코드 리뷰. 테스트는 통과했지만 FFN 경로 shortcut이 블록 입력 x를 더한다는 지적을 받음. 정답 코드는 받지 않고 TODO 주석의 "각 경로 직전"을 다시 읽는 힌트만 받음 | LayerNorm, FeedForward, TransformerBlock을 구현하고 테스트 13개 통과까지 확인 | FFN 가중치를 0으로 만든 데모로 수정 전 `out == x` True, 수정 후 `out == x + att(norm1(x))` True 확인. Day 6 selfcheck 재실행 13 passed |
| AI (Claude) | (Day 7) `GPTModel.forward` 코드 리뷰. 위치 인덱스 `torch.arange(T)`를 device 지정 없이 CPU에 만들어서, CPU 환경 테스트는 통과하지만 GPU에서는 device 불일치가 난다는 지적을 받음. `tensor.device`는 메서드가 아니라 속성이라는 점과 생성 함수의 `device=` 인자도 설명 들음 | TODO docstring의 device 주의사항을 다시 읽고 `in_idx.device()`로 장치를 가져오도록 수정 → `TypeError: 'torch.device' object is not callable` | 괄호를 지우고 `torch.arange(T).to(in_idx.device)`로 수정. Day 7 selfcheck 28 passed. 로컬에 torch-2.15.0+cu132를 설치 후 실행, 장치 이슈가 없음을 확인 |
| AI (Claude) | (Day 6–7 복습) pre-LN에서 shortcut 경로에 norm이 없는 이유. `y = x + f(norm(x))`의 미분 `I + J_f`에서 I 항이 gradient를 그대로 통과시킨다는 설명과, 스칼라의 1과 행렬의 I가 같은 역할이라는 설명을 들음. **AI가 "post-LN은 모든 블록에서 norm을 거치므로 깊어지면 gradient 고속도로가 사라진다"고 설명했으나, 데모 결과 과장으로 확인되어 정정함** | 복습 퀴즈에서 "shortcut을 정규화하면 값이 같은 평균·분산 안에 묶이니 표현력 문제"라고 답함(forward 관점으로 오답). 미분을 스칼라로 생각해 `1 + f'(x)`로 이해함 | `jacobian(lambda v: v + 0*v)`가 단위행렬 I임을 확인. FFN 블록을 2~48개 쌓아 1층 gradient 크기 비교: shortcut·norm 모두 없음 → 깊이 48에서 0.00, shortcut 있음(pre-LN·post-LN 모두) → 깊이와 무관하게 약 1.4e-1. 블록 24개를 Adam lr=1e-3, warmup 없이 300 step 학습해도 pre-LN·post-LN loss 차이 없음(둘 다 0.009). 결론: gradient 소실을 막는 주역은 shortcut의 I이고, post-LN의 불안정은 이 작은 설정에서는 재현되지 않음 |
| HINTS 2단계 + AI (Claude) | (Day 8) `last_token_logits`에서 샘플마다 마지막 유효 위치 구하기. AI에게 "위치를 찾는 대신 유효 token 수를 센다"는 발상, `x != pad`의 bool mask와 `sum(dim=-1)`, 전부 pad인 샘플을 if 없이 처리하는 방법(전부 1을 빼고 고치기), 두 index tensor로 짝지어 고르는 indexing(`L[rows, cols]` vs `L[:, cols]`)을 작은 텐서 데모로 설명 들음. 이후 HINTS Day 8 힌트 1, 2단계를 열어 구현. 구현 후 코드 리뷰에서 `.to(input_batch.device)`가 행 번호 `torch.arange(B)`가 아닌 고른 결과에 붙어 있다는 지적을 받음 | "처음 0이 나오는 위치"를 직접 찾는 방법을 떠올렸으나 텐서 연산으로 표현하지 못함. 개수에서 1을 빼는 것까지는 스스로 답했지만 0인 샘플만 제외하는 방법을 if로 생각함 | Day 8 selfcheck 11 passed. `torch.arange(B).to(last.device)`로 고친 뒤 재실행 11 passed. GPU(cuda)에서 Light 분류 실행: 같은 문장에 pad 2개·8개를 붙여 비교 → 마지막 non-pad 위치 방식 True, 교재 `[:, -1, :]` 방식 False. 전체 selfcheck 84 passed |

---

## 7. 회고

- 이해한 개념: BPE tokenize, (Q, K, V) embedding, attention, transformer, GPT model
- 남은 질문: post-LN으로 구현한 모델에서 pre-LN보다 gradient 차이가 언제 의미있게 벌어지는가?
- 다시 구현할 때 확인할 것: device.to로 장치를 옮길 때 이미 등록된 파라미터와 잘 맞춰서 장치 간 충돌이 없게 하기

