# head는 정말 서로 다른 것을 볼까?

> multi-head attention은 "head마다 다른 관계를 본다"고 설명한다.
> 그런데 loss에는 "head끼리 달라라"는 항이 없다. 정말 그런지 우리 mini-GPT에서 재 봤다.

**결론 한 줄:** 다름은 구조가 보장하지 않는다. 작게 덜 학습된 모델에서는 head가 겹쳤고, 더 크게·더 학습한 모델에서는 **마지막 블록부터** 중요한 head가 갈리기 시작했다. 업계는 이 겹침을 이용해 K·V를 나눠 쓰고(GQA), 그 이득은 생성 때 KV cache에서 나온다.

---

## 1. 질문: 왜 의심했나

```text
x (B, T, C) → Q, K, V (B, T, C)
            → view (B, T, H, D) → transpose → (B, H, T, D)     C = H × D
            → head마다 score (T, T) → softmax → V를 섞음
            → 다시 합쳐 (B, T, C)
```

- head를 나누는 것은 `view`와 `transpose`뿐이다. head마다 다른 일을 하라는 코드는 없다.
- head를 다르게 만드는 것은 **무작위 초기값 하나**뿐이다. 모든 head를 같은 값으로 시작하면 같은 기울기를 받아 끝까지 같다.
- 그래서 "다른 관계를 본다"는 **보장이 아니라 기대**다. 실제로 그런지는 재 봐야 안다.

**용어:** head 하나는 두 가지 일을 한다.
- **QK** (`W_query`, `W_key`): 어디를 볼지 정한다 → attention pattern
- **OV** (`W_value`, `out_proj`): 본 곳에서 무엇을 가져올지 정한다

head가 다르면 **specialization**(기능 분화), 겹치면 **redundancy**(중복)라고 한다.

---

## 2. 어떻게 쟀나

| 측정 | 방법 | 보는 것 |
|---|---|---|
| ① head 끄기 | head 하나의 출력을 0으로 만들고 val loss가 몇 % 오르는지 | 그 head가 **실제로 쓰이나** |
| ② 같은 곳을 보나 | 두 head가 같은 token에 비율을 얼마나 함께 주는지 (cosine 유사도) | head끼리 **겹치나** |
| ③ attention 그림 | 같은 예문에서 head별 attention 행렬을 나란히 그림 | 눈으로 보이는 차이 |
| ④ head 수 바꾸기 | Light에서 `n_heads`만 1·2·4·8로 바꿔 학습 (C=128 고정) | head가 많으면 좋아지나 |

**②를 그림으로 보면:**

![유사도를 재는 방법](presentation/img/cosine_explained.png)

- 같은 token("다")이 앞을 볼 때, head 1과 head 3은 둘 다 "재미있"에 몰린다 → 유사도 **0.97**
- head 1과 head 5는 서로 다른 token("재미있" / "고")을 본다 → 유사도 **0.02**
- 이것을 모든 위치, 모든 head 쌍에 대해 평균하면 Light **0.77**, Basic **0.41**이다.

②는 "다르게 생겼나"만 본다. 다르게 생겨도 둘 다 쓸모없을 수 있으니 ①로 "실제로 쓰이나"를 따로 본다.

**비교한 모델**

| | Light | Basic |
|---|---|---|
| 구조 | 2층, 4 head, C=128, context 64 | 4층, 6 head, C=192, context 128 |
| parameter | 660,224 | 2,954,112 |
| 학습 | 10만 자, 5 epoch, CPU 34초 | 150만 자, 20 epoch 중 val 최저인 epoch 15, GPU(GTX 1650 Ti) 약 6분 |
| val loss | 5.63 (ln 1000 = 6.91에서 시작) | 5.45 (ln 3000 = 8.01에서 시작) |

vocab 크기가 달라 두 모델의 loss 숫자는 직접 비교하지 않는다.

---

## 3. 결과: Light는 겹치고, Basic은 마지막 블록에서 갈렸다

![Light vs Basic 나란히 비교](presentation/img/heads_side_by_side.png)

| 핵심 지표 | Light (덜 학습) | Basic (더 학습) |
|---|---|---|
| head 하나 끄기, 가장 큰 영향 | +0.06% (잡음 ±0.04%와 비슷) | **+0.23%** (block 3 · head 5) |
| 같은 블록 안 head 중요도 차이 | 거의 없음 | block 3에서 **약 7배** (+0.03% ~ +0.23%) |
| 블록 attention 전체 끄기 | +0.26%, +0.12% | 앞 블록 −0.03% ~ +0.21%, **block 3: +0.81%** |
| head끼리 평균 유사도 | **0.77** (많이 겹침) | **0.41** |

- **Light:** head를 꺼도, 블록의 attention을 통째로 꺼도 loss가 거의 안 오른다. head가 겹치는 것보다 먼저, **이 모델은 attention 자체를 거의 쓰지 않는다.**
- **Basic:** 앞 블록은 여전히 attention을 거의 안 쓰지만, **마지막 블록에서는 중요한 head와 덜 중요한 head가 갈린다.**
- **그림 아래쪽 (Basic block 3):** head 1·3은 "재미있" 뒤의 token들이 거의 다 "재미있"을 본다. 감성을 가르는 단어를 붙잡는 것처럼 보인다. 예문 하나에서 본 것이라 "그렇게 보인다"까지만 말한다.

→ 더 학습하면 **attention이 실제로 쓰이기 시작하고, 쓰이는 곳에서 head의 역할이 갈린다.** 다름은 구조가 아니라 학습이 만든다.

---

## 4. head 수만 바꾸면? (Light)

| H (head 폭 D) | seed 42 | seed 0 | 평균 val loss |
|---|---|---|---|
| 1 (128) | 5.4165 | 5.4646 | 5.441 |
| 2 (64) | 5.4105 | 5.4627 | 5.437 |
| 4 (32) | 5.4064 | 5.4584 | 5.432 |
| 8 (16) | 5.4109 | 5.4587 | 5.435 |

- parameter 수는 모두 같다 (660,224). head를 나눠도 weight 크기는 그대로다.
- head 수에 따른 차이(0.01)가 seed에 따른 차이(0.05)보다 5배 작다. **차이 없음**으로 본다.

---

## 5. 현업 연결: 겹치니까 K·V를 나눠 쓴다

연구에서도 상당수 head는 잘라도 성능이 거의 떨어지지 않았다 (Michel 외 2019, Voita 외 2019). 업계는 이 겹침을 이용한다.

| 방식 | Q head | K·V head |
|---|---|---|
| MHA (우리 코드) | H개 | H개 |
| MQA (2019) | H개 | 1개 |
| **GQA** (2023, Llama 2 70B·Llama 3 등) | H개 | G개 (그룹마다 1벌) |
| MLA (DeepSeek-V2) | H개 | 압축한 벡터 하나 |

- Q는 head마다 그대로라 **어디를 보나는 head마다 다를 수 있다.** 그룹 안에서 공유하는 것은 K·V다.
- 기존 모델을 바꿀 때는 그룹의 K·V weight를 평균해 합친 뒤 사전학습의 약 5%만큼 더 학습한다 (uptraining).
- 학습 계산량은 거의 그대로다. score (B, H, T, T)는 Q head 수만큼 그대로 있기 때문이다.

**이득은 생성 때 KV cache에서 나온다.** 생성할 때 앞 token의 K·V를 다시 계산하지 않으려고 저장해 두는 것이 KV cache다.

| Llama 2 70B (80층, head 폭 128, 16bit) | token 하나당 | 4,096 token 대화 하나 |
|---|---|---|
| MHA라면 (K·V head 64개) | 2.6MB | 약 10.7GB |
| GQA (K·V head 8개, 실제 설정) | 0.33MB | 약 1.3GB |

같은 GPU로 동시에 처리하는 대화 수가 늘고, 생성이 빨라지고, 더 긴 context를 쓸 수 있다.

---

## 6. 확인: KV cache는 왜 맞는 계산인가

"위치 정보를 더하는데 앞 token의 K·V를 재사용해도 되나?"를 우리 모델에서 확인했다 (`presentation/scripts/kv_check.py`).

| 상황 | 앞 위치의 K·V |
|---|---|
| token을 하나 붙임 (블록 0·1의 K, V) | **같음** (True) |
| 맨 앞을 잘라 위치가 한 칸씩 당겨짐 | **다름** (False) |

- 앞 token의 K·V를 만드는 재료는 **자기와 앞 token의 ID, 그리고 위치 번호**뿐이다. token이 붙어도 이 재료는 안 바뀐다.
- 뒤 token이 재료에 들어가지 않게 막는 것이 **causal mask**다.
- 위치 인코딩이 문제가 되는 건 **위치 번호가 바뀔 때**(앞을 잘라낼 때)뿐이다.
- 우리 `generate_text_simple`은 KV cache를 구현하지 않았다. 매번 처음부터 다시 계산한다. 여기서는 **cache가 성립하는 조건**만 확인했다.

---

## 7. 한계

- **seed:** Basic은 seed 1개, Light의 head 수 실험은 2개다.
- **잡음:** Basic에서 head를 끄면 오히려 loss가 내려간 경우가 있었다 (−0.002). ±0.002(±0.04%) 정도는 잡음이고, Light의 head별 차이는 잡음과 비슷한 크기다.
- **cosine 비교:** Light는 context 64, Basic은 128이다. 위치가 많으면 분포가 덜 겹치기 쉬워서 0.8 → 0.4가 전부 학습 덕분이라고 할 수 없다. head 끄기 결과가 더 믿을 만한 근거다.
- **여러 변수가 함께 바뀜:** Light와 Basic은 층 수, head 수, vocab, 데이터 양, 학습량이 모두 다르다. "더 크고 더 학습했다"까지만 말할 수 있다.
- **head 수 실험:** H를 바꾸면 head 폭 D = C/H도 함께 바뀐다.
- **측정 범위:** attention 비율(QK)과 끄기 효과만 쟀다. head가 가져오는 정보(OV)는 비교하지 않았다.

---

## 8. 예상 질문

| 질문 | 답 |
|---|---|
| head가 다르다는 걸 어떻게 쟀나? | attention 분포의 유사도와 엔트로피로 "다르게 생겼나"를, head 끄기로 "실제로 쓰이나"를 따로 쟀다 |
| 그럼 head를 다르게 만들 수는 없나? | 학습 중 loss에 "head끼리 비슷하면 벌점"을 더하는 연구가 있다 (Li 외 2018). 학습이 끝난 뒤에는 weight를 기울기로만 바꿀 수 있어서, 겹치는 head를 잘라내는 것만 가능하다 |
| GQA는 학습도 빠르게 하나? | 거의 아니다. Q head 수가 그대로라 score 계산은 같다. 이득은 생성 때 KV cache다 |
| 위치 인코딩이 있는데 cache가 왜 되나? | 앞 token의 위치 번호는 token이 붙어도 그대로다. causal mask 때문에 뒤 token도 재료에 안 들어간다 (6절) |
| "인도"처럼 뜻이 뒤에서 밝혀지면 cache가 틀리지 않나? | cache 없이 다시 계산해도 그 자리는 앞만 보므로 같은 값이 나온다. 뜻은 뒤 token 자리에서 가린다. 애매함은 causal 구조의 성질이고 cache와 상관없다 |

---

## 9. 다시 실행하기

`gpt-lab-v2` 폴더에서 실행한다. `<out>`은 결과 JSON을 둘 폴더다. 그래프는 `presentation/img/`에 저장된다.

```powershell
python presentation/scripts/heads_look.py <out> light data/light_ckpt.pth
python presentation/scripts/heads_train.py <out>
python presentation/scripts/run_basic_long.py <out>/basic_long.json
python presentation/scripts/heads_look.py <out> basic data/basic_ckpt_long.pth
python presentation/scripts/heads_figures.py <out>
python presentation/scripts/kv_check.py
```

- `run_basic_long.py`는 GPU용 PyTorch(cu126)가 필요하다. Basic BPE vocab(`data/nsmc_bpe_vocab_basic.json`)이 있어야 하며, 처음 만들 때 CPU로 약 27분 걸렸다.

**참고 문헌**
- Vaswani 외, "Attention Is All You Need", 2017
- Michel 외, "Are Sixteen Heads Really Better than One?", NeurIPS 2019
- Voita 외, "Analyzing Multi-Head Self-Attention", ACL 2019
- Li 외, "Multi-Head Attention with Disagreement Regularization", EMNLP 2018
- Shazeer, "Fast Transformer Decoding: One Write-Head is All You Need" (MQA), 2019
- Ainslie 외, "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints", 2023
- Elhage 외, "A Mathematical Framework for Transformer Circuits", Anthropic 2021
