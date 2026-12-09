# REPORT — mini GPT LLM 구현

코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성합니다.

## 0. 반·팀원

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
|---|---|---|---|
| | | | 각자 개인 브랜치에서 Day 1~8 TODO를 구현하고 PR로 서로 리뷰한 뒤, 한 구현을 골라 병합 (내 구현: `minseong/gpt-lab` → 통합 브랜치 `minseong/gpt-lab-day1-8`, PR #2) |

---

## 1. 전체 흐름

text -> token -> Dataset -> attention -> GPT -> loss·classification이 어떻게 연결되는지 설명합니다.
대표 tensor 상태는 `python tools/selfcheck.py --day 7 --trace`로 확인할 수 있습니다.

```text
text
-> UTF-8 bytes / BPE token IDs
-> next-token Dataset (input, target)        (B, T) / (B, T)
-> tok_emb + pos_emb                         (B, T, C)
-> causal multi-head self-attention          (B, H, T, T) -> (B, T, C)
-> TransformerBlock x N                      (B, T, C)
-> final_norm -> out_head                    (B, T, V)
-> cross entropy loss / 다음 token 생성
-> out_head 교체 -> 마지막 non-pad 위치 logits (B, 2)
```

설명:

전체가 "앞을 보고 다음 token의 확률을 낸다"는 함수 하나를 만들고, 학습하고, 쓰는 과정이다.

1. **text → token ID (BPE):** 모델은 숫자만 다루고, 다음 token을 맞히려면 정답 후보가 정해진 개수(vocab)여야 한다. byte에서 시작해 가장 자주 붙어 나오는 짝을 새 ID로 합친다. 처음 보는 단어도 byte 조각으로 표현할 수 있고, decode는 `id_to_token` 표 찾기라 원문으로 항상 되돌아간다.
2. **next-token Dataset:** 원문을 한 칸 밀면 정답이 자동으로 생긴다(사람이 붙인 레이블 없음). 길이 T인 창 하나가 "여기까지 보고 다음 것"을 맞히는 문제 T개가 된다. stride는 창의 시작 간격이라 샘플 개수를 정하고, batch_size가 B를 정한다.
3. **tok_emb + pos_emb:** ID 번호 자체에는 뜻이 없어서 표에서 학습되는 벡터를 꺼낸다(token이 무엇인가). attention은 순서를 모르므로 위치 벡터를 더한다(몇 번째 자리인가). pos_emb 행이 context_length개라 창보다 긴 입력은 넣을 수 없다.
4. **causal multi-head self-attention:** 각 위치가 앞 위치들을 얼마나 참고할지(Q·K) 정하고 그 비율로 V를 섞는다. 미래 칸을 −inf로 가리지 않으면 바로 옆의 정답을 베껴서 학습 loss만 낮아지고 생성은 못 한다. 가려 두면 학습 조건이 생성 조건(미래가 아직 없음)과 같아진다. score가 (B, H, T, T)라 token 쌍마다 계산한다.
5. **TransformerBlock × N → final_norm → out_head:** attention이 token끼리 섞고 FeedForward가 token 하나 안에서 가공한다. residual과 LayerNorm은 층을 쌓아도 학습이 되게 한다. out_head가 vocab 칸짜리 점수(logits)를 낸다.
6. **loss / 생성:** 사전학습은 (B, T, V)와 target (B, T)를 펴서 cross-entropy로 B×T문제를 채점한다. 생성은 같은 모델로 마지막 위치의 점수에서 token을 고르고 붙이기를 반복한다(autoregressive).
7. **분류:** 사전학습한 모델의 out_head만 2칸(부정/긍정)으로 바꿔 적은 라벨로 학습한다. causal mask 때문에 리뷰 전체를 본 위치는 마지막 진짜 token 하나뿐이고 pad 자리 출력은 pad 개수에 따라 바뀌므로, pad가 아닌 마지막 위치의 점수 (B, 2)를 쓴다.

shape는 외울 대상이 아니라 각 단계가 맞게 동작하는지 확인하는 체크포인트로 썼다. 데이터는 항상 (B, T, …)로 시작하고 Linear는 마지막 축만 바꾼다. weight 표에는 B, T 축이 없다.

---

## 2. 핵심 구현

판단한 지점과 틀리기 쉬운 부분을 씁니다.

### 2.1 BPE (`get_pair_counts`, `merge_pair`, `train`)
- **판단:** 짝은 byte가 아니라 (ID, ID)로 센다. 한 번 합치면 새 ID가 다음 짝 세기에 다시 쓰이기 때문이다. 가장 많은 짝의 횟수가 2 미만이 되거나 vocab_size에 닿으면 멈춘다. 예: `[5,6,5,6,5]` → `[260,260,5]`, merges `[(5,6)]`.
- **세 표의 역할:** `merges`는 encode가 순서대로 다시 적용한다. 순서가 깨지면 뒤의 짝이 앞에서 만든 ID를 못 찾아서 encode만 깨진다. `id_to_token`은 decode가 쓰는 표라 decode는 항상 무손실이다. `token_to_id`는 저장하지 않고 load할 때 뒤집어 만든다.
- **틀리기 쉬운 부분:** 처음에 decode가 merges를 쓴다고 생각했다 → decode는 `id_to_token`, merges는 encode. 한글 한 글자는 UTF-8 3 byte라 Smoke context 32칸에 약 10글자만 들어간다(32×9글자가 아님). 확인은 `test_save_load_roundtrip`.

### 2.2 Dataset (`GPTDatasetV1`)·Embedding
- **판단:** input = `ids[i : i+T]`, target = `ids[i+1 : i+T+1]`. 시작 위치 i를 stride씩 옮긴다. stride < max_length이면 샘플 수가 늘고 이웃 샘플끼리 token이 겹친다(학습 문제는 늘지만 같은 token을 여러 번 봐서 과적합 위험).
- **틀리기 쉬운 부분 (직접 겪음):**
  - 슬라이스 끝에 `-1`을 붙여 길이가 7이 됐다. `a[s:e]`는 끝을 포함하지 않아 길이가 이미 e−s다.
  - 반복 종료를 `== len`으로 검사해서, token 33개·stride 8에서 i가 그 값을 밟지 않아 짧은 조각이 섞였다. 슬라이싱은 범위를 넘어도 에러 없이 조용히 짧아지므로 `i + max_length >= len`처럼 범위로 막아야 한다 (`tests/test_dataset.py`).
- **Embedding:** tok_emb는 ID로, pos_emb는 위치 번호(`arange(T)`)로 표의 행을 꺼낸다. 표에서 행을 꺼내는 것은 one-hot @ W와 같은 결과다.

### 2.3 Attention (single-head, causal multi-head)
- **순서:** score = Q @ Kᵀ → mask → ÷√D → softmax(dim=-1) → dropout → @ V. 반환하는 attn_weights는 dropout 전 값.
- **판단:**
  - mask 자리는 0이 아니라 **−inf**로 채운다. exp(0)=1이라 0을 넣으면 미래도 비율을 받는다. 예: [2, 1, 0, 0] → [0.61, 0.22, 0.08, 0.08], [2, 1, −inf, −inf] → [0.73, 0.27, 0, 0].
  - √D로 나누지 않으면 score가 커져 softmax가 한 칸에 몰리고 기울기가 거의 0이 된다. 예: [1, 2] → [0.27, 0.73], [8, 16] → [0.0003, 0.9997].
  - score(i, j) ≠ score(j, i). Q와 K는 다른 W에서 나온 벡터라 비대칭이다.
- **multi-head:** (B, T, C)를 `view(B, T, H, D)` 한 뒤 `transpose(1, 2)`로 (B, H, T, D). 곧바로 (B, H, T, D)로 view하면 shape는 맞지만 token과 head가 섞인다. 합칠 때는 transpose → `contiguous()` → view 순서여야 한다. mask는 `[:T, :T]`로 잘라 쓰고 dropout을 함께 넘긴다.
- **틀리기 쉬운 부분 (직접 겪음):** D를 `shape[0]`, `shape[1]`에서 꺼냈다 → keys의 마지막 축 `shape[-1]`. "미래를 안 가리면 과적합"이라고 생각했다 → 과적합이 아니라 정답 베끼기(정보 누출).

### 2.4 Block·GPT (LayerNorm, FeedForward, TransformerBlock, GPTModel, `calc_loss_batch`, generation)
- **LayerNorm:** token마다 마지막 축(C)의 평균과 분산으로 표준화(`dim=-1, keepdim=True`, `unbiased=False`) 후 scale·shift. batch 축이 아니라 token 하나 안의 C칸을 정규화한다.
- **FeedForward:** `Linear(C, 4C) → GELU → Linear(4C, C)`. GELU가 없으면 두 Linear가 하나의 선형 변환으로 합쳐진다.
- **TransformerBlock (Pre-LN):** `shortcut = x` → norm1 → att → drop_shortcut → + shortcut, FF 쪽도 같은 모양. 실수: `shortcut = x`는 복사가 아니라 같은 tensor에 이름을 하나 더 붙이는 것이라, `+=`(제자리 연산)를 쓰면 shortcut까지 바뀌었다. 계산 결과를 x에 다시 담지 않아 출력이 입력과 같아진 적도 있다.
- **GPTModel.forward:** `tok_emb(in_idx) + pos_emb(arange(T, device=in_idx.device))` → drop_emb → trf_blocks → final_norm → out_head. 실수: `pos_emb(in_idx)`로 위치 대신 token ID를 넣었다. `trf_blocks`는 이미 `nn.Sequential`이라 통째로 호출하면 된다.
- **calc_loss_batch:** logits (B, T, V)와 target (B, T)를 (B·T, V)와 (B·T,)로 펴서 cross_entropy. target은 모델에 넣지 않는다(정답이라 비교에만 쓴다).
- **generation:** `with torch.no_grad():` 안에서 `idx[:, -context_size:]`(pos_emb 행 수 한계) → model → `[:, -1, :]`(마지막 위치만) → `argmax(dim=-1, keepdim=True)` → `cat(dim=-1)`. 실수: max와 argmax 혼동(값이 아니라 위치가 token ID), keepdim이 빠져 cat에서 축이 안 맞음, `no_grad`를 함수처럼 호출.

### 2.5 분류 (`prepare_for_classification`, `last_token_logits`)
- **prepare_for_classification:** 모든 parameter를 동결 → `out_head = nn.Linear(out_head.in_features, num_classes)`(크기를 하드코딩하지 않음) → 마지막 block과 final_norm의 parameter만 다시 연다. Smoke 기준 140,160 − 19,200(64×300) + 130(64×2+2) = 121,090개 중 50,050개만 학습.
  - 실수: 모듈에 `requires_grad`를 붙이거나 `requires_grad_`에 대입했다 → parameter마다 `p.requires_grad = False`. `for i in ...: i = True`는 이름만 바꿀 뿐 parameter는 그대로다.
- **last_token_logits:** `(input != pad).sum(dim=1) - 1`로 리뷰마다 마지막 진짜 위치 (B,)를 구하고 `clamp(min=0)`, `logits[arange(B), last, :]` → (B, 2). B축은 전부 남기고 T축에서 하나를 고른다.
  - 왜: pad 자리를 읽는 `[:, -1, :]`은 pad 개수가 바뀌면 결과가 달라진다(pad 2개 vs 8개: 마지막 non-pad 방식은 같음 True, `[:, -1, :]`은 False). causal mask 때문에 리뷰 전체를 본 위치는 마지막 진짜 token뿐이다.
  - 실수: sum에 dim을 빼먹음, 행 번호 arange에 device를 안 맞춤, 값(위치 0~31)과 shape (B,)를 섞어 생각함.

---

## 3. 검증 결과

- 전체 테스트 결과 (`python tools/selfcheck.py --all`): **84 passed** (8.2초, 로컬 CPU)
- 초기 loss와 `ln(vocab_size)` 비교: Smoke **5.826 vs ln 300 = 5.704** (학습 전 모델, 무작위 ID 4×16). Light 학습 첫 평가 7.058 vs ln 1000 = 6.908. 학습 전 모델은 모든 token에 비슷한 확률을 주므로 정답 확률 ≈ 1/V, loss ≈ ln V가 정상이다.
- causal mask 확인 (Light checkpoint, 입력 "이 영화는 정말" 4 token, 첫 블록 head 0):

  ```text
  mask 적용                     mask 없음
  [1.00 0.00 0.00 0.00]         [0.14 0.37 0.22 0.27]
  [0.47 0.53 0.00 0.00]         [0.32 0.36 0.13 0.19]
  [0.41 0.19 0.40 0.00]         [0.26 0.12 0.26 0.36]
  [0.11 0.05 0.42 0.42]         [0.11 0.05 0.42 0.42]
  ```
  - mask를 적용하면 대각선 위쪽(미래)이 정확히 0이고 각 행의 합은 1이다. 마지막 행은 볼 수 있는 범위가 같아서 두 경우가 같다.
  - 미래 token 변경 실험: 마지막 token만 다른 ID로 바꿨을 때, mask 적용 시 앞 위치 3개의 logits는 **같음(True)**, 마지막 위치는 **달라짐(False)**. mask를 끄면 앞 위치 logits도 **달라짐(False)**. 따라서 과거 위치의 출력이 미래 token의 영향을 받지 않는다.
- tiny-batch overfit: 초기 loss **5.718 → 최종 loss 0.003 (200 step)**. 무작위 ID 2×8 batch 하나를 AdamW(lr 3e-3)로 반복 학습. 모델·loss·backward·optimizer가 연결되어 학습이 가능하다는 것은 확인하지만, 일반화가 되는지는 확인하지 못한다.

---

## 4. 규모별 실행

완료하지 못한 규모는 중단한 위치, 실행 환경, 확인한 결과를 기록합니다.

| 규모 | vocab | context | parameter 수 | step | 실행 범위 | train loss 변화 | validation loss 변화 |
|---|---:|---:|---:|---:|---|---|---|
| Smoke | 300 | 32 | 140,160 | 67 | 1 epoch 완료 (5,000자, train 270 / val 55 샘플, batch 4) | 5.750 → 4.556 | 5.802 → 4.434 |
| Light | 1000 | 64 | 660,224 | 800 | 5 epoch 완료 (10만 자, train 1,282 / val 128 샘플, batch 8, 약 34초) | 7.058 → 5.440 | 7.064 → 5.633 |
| Basic | 3000 | 128 | 2,954,112 | 784 | 2 epoch 완료 (150만 자, train 6,281 / val 557 샘플, batch 16, GPU 학습 37초. BPE vocab 학습 1,598초·encode 407초는 CPU) | 8.161 → 6.744 | 8.162 → 6.808 |

- 실행 환경: Smoke·Light는 로컬 CPU (Windows, Python 3.13, PyTorch 2.9.0+cpu). Basic은 같은 PC의 GPU (GTX 1650 Ti 4GB, PyTorch 2.9.0+cu126, 최대 GPU 메모리 387MB)
- Basic 생성 예시 (greedy): "이 영화는 잘의 미화가 다만의 미화가...너무 너무 잘의 미화가 다만의 이야기를 이리의 미화가". 초기 loss 8.16 ≈ ln 3000 = 8.01에서 6.81까지만 내려가 2 epoch로는 학습이 부족하다 (vocab이 달라 Light의 loss와 직접 비교하지 않는다).
- loss curve: `data/loss_smoke.png`, `data/loss_light.png`, `data/loss_basic.png` (`.gitignore` 대상이라 저장소에는 없으므로 이미지 첨부 필요)
- 완료한 가장 큰 규모(Light)의 생성 예시:

  | prompt | 생성 방식 | 결과 |
  |---|---|---|
  | 이 영화는 | greedy, 30 token | 이 영화는건가 있는 이영화가 있는 이야기이 없는건는건는건는건가 있는건가 있는건가 |
  | 이 영화는 | temperature 0.8, top-k 20 | 이 영화는 어지.... 지 정말의 명성주는 아깝이는 ���지영화의 이게 뭐가 아깝한 소지만 |
  | 배우들 연기가 | greedy | 배우들 연기가 있는건다니까운이 없는건는건는건는건는건가 있는건가 있는건가 있는 |

  - greedy는 "있는건가"를 되풀이한다. 샘플링하면 반복은 사라지지만 단어 조각이 남는다. 반복은 고르는 방법의 문제이고, 단어 조각은 학습량 부족(val loss 5.6, 시작값 6.9)으로 본다. `�`는 한글 3 byte 중 일부만 생성된 경우다.
- 감성 분류 실행 조건:
  - Smoke backbone: train 2,000 / val 500 리뷰, max_length 32, 2 epoch, 학습 parameter 50,050 / 121,090
  - Light backbone (사전학습 `light_ckpt.pth` 위에서 분류 학습. 아래는 분류 학습 조건): train 4,000 / val 800 리뷰, max_length 64, batch 16, 3 epoch, AdamW(lr 5e-4, weight_decay 0.1), 학습 parameter 198,402 / 532,482
- 감성 분류 loss, 관찰 정확도, 예측 예시:
  - Smoke: val 정확도 49.7%. 전부 긍정으로 예측했고 loss가 ln 2 ≈ 0.69 근처에 머물러 찍는 수준이다.
  - Light: train loss 0.723 → 0.566, val loss 0.748 → 0.743 (최저 0.672, step 300). 정확도 (train / val)는 epoch 1 57.5% / 56.25%, epoch 2 63.75% / **58.13%**, epoch 3 77.5% / 56.56%. epoch 3에서 train만 오르고 val은 내려가 과적합이 보인다. 평가는 일부 batch로 했다.
  - 예측 예시 (val 앞 8개, 5개 맞힘): "블랙 코미디가 싫어요." 부정 → 부정 ✓, "이제서야 보게된 대 명작 연출미가 정말 훌륭하다!!" 긍정 → 긍정 ✓, "개재미없다. 감독의 연출력의 한계" 부정 → 긍정 ✗, "평점깎고싶다10글자" 부정 → 긍정 ✗. 틀린 3개가 모두 부정을 긍정으로 본 경우라 긍정 쪽으로 치우쳐 있다.
  - pad 확인: 같은 리뷰에 pad 2개와 8개를 붙였을 때 마지막 non-pad 위치 logits는 같음(True), `[:, -1, :]`는 다름(False).

---

## 5. 오류와 해결

| 증상 (오류 메시지) | 최소 입력 | 실제 tensor 상태·실패한 불변조건 | 원인 | 수정 후 검증 |
|---|---|---|---|---|
| Day 3 Dataset 테스트 실패: 샘플 길이가 7, 마지막에 짧은 조각이 섞임 | token 33개, max_length 8, stride 8 | input 길이가 max_length와 같아야 하는데 7. 마지막 샘플은 범위를 넘어 짧아짐 | 슬라이스 끝에 `-1`을 붙임(`a[s:e]`는 끝 미포함). 종료 조건을 `== len`으로 검사해 i가 그 값을 밟지 않음 | 끝 `-1` 제거, `i + max_length >= len`이면 멈춤. `tests/test_dataset.py` 통과 |
| Day 6 TransformerBlock 테스트 실패: 출력이 입력과 같고 grad가 없음 | 작은 x (B, T, C) | 출력 == 입력. attention·FF를 지난 흔적이 없음 | norm·att·ff 결과를 x에 다시 담지 않아 계산이 버려짐 | 각 단계 결과를 x에 대입. 테스트 통과 |
| Day 6 residual 결과가 기대와 다름 | `shortcut = x` 후 `+=` | shortcut이 원래 입력이 아니라 바뀐 값을 가리킴 | `shortcut = x`는 복사가 아니라 같은 tensor에 이름을 하나 더 붙임. `+=`는 제자리 연산이라 둘 다 바뀜 | `x = drop_shortcut(f(norm(x))) + shortcut`로 새 tensor를 만듦. 테스트 통과 |
| Day 7 GPTModel 위치 임베딩 오류 | input ids (B, T) | pos_emb가 위치 0~T−1이 아니라 token ID로 행을 찾음. ID가 context_length 이상이면 index 오류 | `pos_emb(in_idx)`로 호출 | `pos_emb(torch.arange(T, device=in_idx.device))`. 테스트 통과 |
| Day 7 generate에서 `cat` 오류 | idx (1, 3) | 다음 token이 (1,)이라 idx (1, 3)과 차원 수가 다름. 처음에는 max를 써서 token ID가 아니라 점수를 붙이려 함 | argmax에 keepdim이 없음, max와 argmax 혼동 | `argmax(dim=-1, keepdim=True)` → (1, 1), `cat(dim=-1)`. 길이 3 → 43 확인 |
| Day 8 테스트 실패: "학습 가능한 모듈이 ['final_norm', 'out_head']입니다." | `prepare_for_classification(model)` | 마지막 block의 parameter가 `requires_grad=False` 그대로 | `i.requires_grad_ = True`로 메서드 이름에 대입, `i = True`로 반복 변수만 바꿈 | parameter마다 `p.requires_grad = True`. 학습 parameter 50,050 확인 |
| Day 8 last_token_logits shape 오류 | input (16, 32) | 리뷰별 위치 (16,)가 아니라 전체 합 하나가 나옴 | `sum`에 `dim`이 없음 | `sum(dim=1) - 1`, `clamp(min=0)`, 행 번호 arange를 같은 device로. 반환 (16, 2), pad 테스트 True |

---

## 6. 참고와 AI 사용

AI 사용 자체는 감점 사유가 아닙니다. 사용 사실과 검증 과정을 기록합니다.

| 출처 (교재 / HINTS.md 단계 / 동료 / AI) | 질문·참고 내용 | 먼저 시도한 것 | 직접 검증한 방법 |
|---|---|---|---|
| HINTS.md | (사용한 Day와 힌트 단계를 직접 기록) | | |
| AI (Claude, grill-me) | Day 1 사전 학습과 미세 튜닝: 레이블 없는 학습의 정답 출처, 출력층 크기(vocab 1000 vs 클래스 2), 학습 정답과 자기회귀 생성의 차이 | 질문에 내 말로 먼저 답함 | 틀린 답을 고친 3문장을 다시 씀 |
| AI (Claude, grill-me) | Day 2 BPE 15문항: context 창, decode 무손실성(`id_to_token` vs `merges`) | 질문에 내 말로 먼저 답함 | `test_save_load_roundtrip` |
| AI (Claude) | Day 3 슬라이딩 윈도 실패 원인 힌트(슬라이스 끝 미포함, `==` 경계 검사), position embedding 설명 | 직접 구현 후 테스트 실패 | token 33개·max_length 8 예시로 시작 위치를 직접 따라감 |
| AI (Claude, grill-me) | Day 4 attention 17문항: −inf mask와 √D 스케일링의 이유, shape | 질문에 내 말로 먼저 답함 | 작은 tensor softmax 계산 |
| AI (Claude) | Day 6~8 오류 힌트 (코드 대신 원인과 개념 설명, 5절 표의 항목들) | 직접 구현 후 테스트 실패 | 각 Day 테스트 통과, 84 passed |
| AI (Claude, grill-me) | 전체 shape 흐름 28문항(Day 3~8), Day 8 분류 개념(pad, 마지막 non-pad 위치) | 질문에 내 말로 먼저 답함 | pad 2개 vs 8개 비교 (True / False) |
| AI (Claude) | 노트북 Smoke·Light·감성 분류 셀을 스크립트로 옮겨 실행, causal mask 확인과 생성 예시 실행 (3·4절 숫자) | 노트북 실행 시 커널 설치 문제 | (직접 확인한 방법 기록) |
| AI (Claude) | 발표 실험(`presentation/`): head 비교·끄기·head 수 실험, Basic GPU 학습(20 epoch), KV cache 조건 확인의 설계·실행·그래프와 발표 README 초안 | "head마다 다른 관점을 본다는 보장이 있나?"라는 질문을 내가 먼저 던짐 | (직접 확인한 방법 기록) |
| AI (Claude) | REPORT 0~7절 초안: grill-me 답변, 구현 중 실수, 실행 결과를 바탕으로 AI가 문장으로 정리 | 각 개념을 grill-me에서 내 말로 먼저 답함 | (다시 읽고 고친 뒤 기록) |

---

## 7. 회고

- 이해한 개념:
  - 모든 구성 요소는 "앞을 보고 다음 token의 확률을 낸다"는 함수 하나를 만들고(Transformer), 학습하고(next-token loss), 쓰기(생성, 분류) 위해 있다.
  - causal mask는 정답 베끼기를 막는 동시에, 학습할 때의 조건을 생성할 때(미래가 아직 없음)와 같게 맞춘다. 덕분에 창 하나에서 T개의 문제를 한 번에 학습한다.
  - 분류는 새 모델이 아니라 머리만 바꾼 같은 모델이다. 리뷰 전체를 본 위치가 마지막 진짜 token뿐이라 그 위치를 쓴다.
  - shape는 외울 대상이 아니라 각 단계가 맞게 동작하는지 확인하는 체크포인트다. 크기가 같은 축(B=4, H=4)은 어디서 생겼는지로 구분한다.
- 남은 질문:
  - loss가 줄면 사람이 보기에 좋은 글이 되는가? Light는 val loss가 내려가도 greedy가 반복했고, 생성 방법만 바꿔도(loss는 그대로) 결과가 크게 달랐다.
  - mask 없이 먼저 학습한 뒤 mask를 켜면 더 빨리 배울까? 옆 칸 정답을 베끼는 지름길만 배울 것으로 예상하지만 확인하지 않았다.
  - context를 늘려도 왜 loss가 좋아지지 않았나? 리뷰 하나가 평균 약 30 token이라 긴 창에는 관계없는 리뷰가 섞이는 것이 원인 후보다.
- 다시 구현할 때 확인할 것:
  - 슬라이스 끝은 포함되지 않는다. 경계는 `==`가 아니라 범위로 검사한다.
  - head 분리는 view → transpose 순서, 합칠 때는 transpose → contiguous → view.
  - `+=` 같은 제자리 연산은 같은 tensor를 가리키는 다른 이름까지 바꾼다.
  - argmax와 sum에는 dim과 keepdim을 명시한다.
  - 새로 만든 tensor(`arange`)는 입력과 같은 device에 둔다.
  - `requires_grad`는 모듈이 아니라 parameter마다 바꾼다.
  - pad가 있는 입력에서 `[:, -1]`은 진짜 마지막 token이 아닐 수 있다.
