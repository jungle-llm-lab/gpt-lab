# head는 정말 서로 다른 것을 볼까?

> multi-head attention은 "head마다 다른 관계를 본다"고 설명한다.
> 그런데 loss에는 "head끼리 달라라"는 항이 없다. 정말 그런지 우리 mini-GPT에서 재 봤다.

**결론 한 줄:** 다름은 구조가 보장하지 않고 학습이 만든다. 학습 전 head들은 거의 같은 곳을 보고(유사도 0.90), 더 학습할수록 달라졌다(Light 0.78 → Basic 0.42). 하지만 두 모델 모두 attention을 통째로 꺼도 loss가 1% 안팎만 올라서, 많은 head는 따로 둘 필요가 크지 않았다. 실제로 Basic의 K·V를 head끼리 나눠 쓰게 합쳐 보니(GQA), 짧게 추가 학습하면 성능이 원래와 거의 같았고 KV cache는 최대 1/6로 줄었다. 업계도 같은 이유로 GQA를 쓰고, 그 이득은 생성 때 나온다.

---

## 1. 질문: 왜 의심했나

```text
x (B, T, C) → Q, K, V (B, T, C)
            → view (B, T, H, D) → transpose → (B, H, T, D)     C = H × D
            → head마다 score (T, T) → softmax → V를 섞음
            → 다시 합쳐 (B, T, C)
```

- head를 나누는 것은 `view`와 `transpose`뿐이다. head마다 다른 일을 하라는 코드는 없다.
- loss에도 "head끼리 달라라"는 항이 없다. head를 다르게 만드는 것은 **무작위성뿐**이다: head마다 다른 무작위 초기값, 그리고 학습 중 head마다 다르게 걸리는 dropout.
- 그래서 "다른 관계를 본다"는 **보장이 아니라 기대**다. 실제로 그런지는 재 봐야 안다.

**용어:** head 하나는 두 가지 일을 한다.
- **QK** (`W_query`, `W_key`): 어디를 볼지 정한다 → attention pattern
- **OV** (`W_value`, `out_proj`): 본 곳에서 무엇을 가져올지 정한다

head가 다르면 **specialization**(기능 분화), 겹치면 **redundancy**(중복)라고 한다.

---

## 2. 어떻게 쟀나

| 측정 | 방법 | 보는 것 |
|---|---|---|
| ① head 끄기 | head 하나의 출력을 0으로 만들고 loss가 몇 % 오르는지. 평가 batch를 bootstrap해서 95% 구간도 구함 | 그 head가 **실제로 쓰이나** |
| ② 같은 곳을 보나 | 위치마다 두 head의 attention 비율이 얼마나 겹치는지(cosine 유사도)를 재고, 모든 위치·모든 head 쌍으로 평균 | head끼리 **겹치나** |
| ③ 엔트로피 | 위치마다 attention이 얼마나 고르게 퍼졌는지. 볼 수 있는 칸 수로 나눠 1 = 앞을 모두 똑같이 봄, 0 = 한 칸만 봄 | 한곳에 **집중하나** |
| ④ attention 그림 | 같은 예문에서 head별 attention 행렬을 나란히 그림 | 눈으로 보이는 차이 |
| ⑤ head 수 바꾸기 | Light에서 `n_heads`만 1·2·4·8로 바꿔 학습 (C=128 고정) | head가 많으면 좋아지나 |

**평가 글:** ①~③은 감성 분류 **test 리뷰** 앞 10만 자로 쟀다. 학습에도, checkpoint 고르기에도 쓰지 않은 글이다.

**②를 그림으로 보면:**

![유사도를 재는 방법](presentation/img/cosine_explained.png)

- 같은 token("다")이 앞을 볼 때, head 1과 head 3은 둘 다 "재미있"에 몰린다 → 유사도 **0.97**
- head 1과 head 5는 서로 다른 token("재미있" / "고")을 본다 → 유사도 **0.02**
- 이것을 모든 위치, 모든 head 쌍에 대해 평균하면 Light **0.78**, Basic **0.42**다.
- **기준점:** attention 비율은 모두 0 이상이라, 앞을 고르게 보면 유사도가 1에 가깝다. 실제로 **학습 전 모델은 Light·Basic 모두 0.90**이다. 그래서 "0.78이 많이 겹친다"는 학습 전 0.90과 비교해서 하는 말이다.

②는 "다르게 생겼나"만 본다. 다르게 생겨도 둘 다 쓸모없을 수 있으니 ①로 "실제로 쓰이나"를 따로 본다.

**비교한 모델**

| | Light | Basic |
|---|---|---|
| 구조 | 2층, 4 head, C=128, context 64 | 4층, 6 head, C=192, context 128 |
| parameter | 660,224 | 2,954,112 |
| 학습 | 10만 자, 5 epoch, CPU 34초 (노트북 Day 8 Light 셀) | 150만 자, 20 epoch 중 val loss가 가장 낮은 epoch 15, GPU(GTX 1650 Ti) 약 6분 |
| 평가 글 loss | 5.41 (학습 전 7.08) | 5.42 (학습 전 8.17) |

vocab 크기가 달라(1000 / 3000) 두 모델의 loss 숫자는 직접 비교하지 않는다.

---

## 3. 결과: 학습할수록 head가 달라지지만, attention 의존은 두 모델 모두 작다

![Light vs Basic 나란히 비교](presentation/img/heads_side_by_side.png)

| 핵심 지표 | 학습 전 | Light (덜 학습) | Basic (더 학습) |
|---|---|---|---|
| head끼리 평균 유사도 | 0.90 | **0.78** | **0.42** |
| 평균 엔트로피 (1 = 고르게) | 0.98 | 0.94~0.95 | 앞 블록 0.84~0.85, 마지막 블록 **0.78** |
| attention 전부 끄기 | 약 0% | **+0.45%** [0.42, 0.48] | **+1.06%** [0.98, 1.15] |
| 블록 attention 끄기 | | +0.23%, +0.11% | +0.03%, +0.05%, +0.19%, **+0.77%** |
| head 하나 끄기 | | 8개 모두 +0.01~+0.04%, 구간이 모두 0보다 큼 | 앞 두 블록 12개 중 10개는 구간이 0을 포함. 마지막 블록은 +0.05~+0.16% |

[ ] 안은 95% 구간이다.

- **다름은 학습이 만든다.** 학습 전에는 head들이 거의 같은 곳을 고르게 본다(유사도 0.90, 엔트로피 0.98). Light, Basic 순으로 유사도가 내려가고 집중도가 올라간다.
- **attention 의존은 두 모델 모두 작다.** attention을 통째로 꺼도 Light는 0.45%, Basic은 1.06%만 오른다. 같은 잣대로 보면 Basic도 "attention을 많이 쓴다"고 할 수는 없다. 리뷰가 짧아서(평균 약 30 token) 지금 token만으로 맞힐 수 있는 부분이 많은 것이 원인 후보다 (확인하지 않음).
- **쓰는 곳은 다르다.** Light는 8개 head가 모두 조금씩 비슷하게 쓰인다. Basic은 앞 블록 head 대부분이 0과 구분되지 않고, 의존이 **마지막 블록**에 몰려 있다. 그 안에서도 head 5(+0.16% [0.13, 0.18])와 head 2(+0.13% [0.10, 0.15])는 나머지 4개(+0.05~+0.07%)와 구간이 겹치지 않을 만큼 크다.
- **그림 아래쪽 (Basic block 3):** head 1·3은 "재미있" 뒤의 token들이 거의 다 "재미있"을 본다. 감성을 가르는 단어를 붙잡는 것처럼 보인다. 예문 하나에서 본 것이라 "그렇게 보인다"까지만 말한다.

→ head는 학습하면서 달라지고, 더 학습한 모델에서는 쓰임이 일부 head에 몰린다. 반대로 말하면 **많은 head는 꺼도 거의 변화가 없다.** 이것이 5~6절의 출발점이다.

---

## 4. head 수만 바꾸면? (Light)

| H (head 폭 D) | seed 42 | seed 0 | seed 간 차이 | 평균 val loss |
|---|---|---|---|---|
| 1 (128) | 5.4165 | 5.4646 | 0.048 | 5.441 |
| 2 (64) | 5.4105 | 5.4627 | 0.052 | 5.437 |
| 4 (32) | 5.4064 | 5.4584 | 0.052 | 5.432 |
| 8 (16) | 5.4109 | 5.4587 | 0.048 | 5.435 |

- parameter 수는 모두 같다 (660,224). head를 나눠도 weight 크기는 그대로다.
- head 수에 따른 평균 차이(최대 0.009)가 seed 간 차이(약 0.05)보다 훨씬 작다. **차이를 말할 수 없음**으로 본다. seed가 2개뿐이라 seed 간 차이도 대략적인 값이다.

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

## 6. 직접 해 보기: Basic을 GQA로 바꾸면

5절의 방법(그룹의 K·V weight 평균 → 추가 학습)을 우리 Basic에 그대로 적용했다 (`presentation/scripts/gqa_convert.py`).
- K·V head를 6 → 3, 2, 1로 줄인다. 같은 그룹 head의 `W_key`, `W_value`를 평균해 같은 값으로 묶는다. Q는 head마다 그대로다.
- 추가 학습은 1 epoch (392 step, 사전학습 15 epoch의 약 7%). 학습 중에도 매 step 다시 묶어 그룹 안 K·V가 계속 같게 둔다.
- 대조군: K·V를 합치지 않고(6개 그대로) 같은 1 epoch만 더 학습한 모델.

![GQA 변환 결과](presentation/img/gqa.png)

| K·V head | KV cache (문장 하나, 128 token) | 합친 직후 val loss | 추가 학습 후 | 대조군과 차이 |
|---|---|---|---|---|
| 6 (지금 모델, 대조군) | 768KB (100%) | 5.450 | 5.450 | 0 |
| 3 | 384KB (50%) | 5.479 | 5.442 | −0.008 |
| 2 | 256KB (33%) | 5.495 | 5.447 | −0.004 |
| 1 (MQA) | 128KB (17%) | 5.505 | 5.455 | +0.004 |

- **합친 직후에는 나빠진다.** 많이 합칠수록 더 나빠진다 (+0.03 → +0.06).
- **1 epoch만 더 학습하면 원래 수준으로 돌아온다.** 차이는 ±0.01 이내다. 3개, 2개로 줄인 쪽은 오히려 조금 낮지만, seed 하나라 "나빠지지 않았다"까지만 말한다.
- **KV cache는 K·V head 수에 비례해 준다.** 1개로 줄이면 1/6이다.
- K·V를 공유해도 Q는 head마다 달라서, attention 비율(어디를 보나)은 head마다 여전히 다를 수 있다.

→ 많은 head가 꺼도 거의 변화가 없다는 것은 **K·V를 head마다 따로 둘 필요가 크지 않다**는 뜻이었고, 실제로 합쳐도 짧은 추가 학습으로 성능이 돌아왔다. 우리 모델에서는 cache가 수백 KB라 체감이 없지만, 같은 비율이 Llama 2 70B에서는 대화 하나당 10.7GB → 1.3GB가 된다.

---

## 7. 확인: KV cache는 왜 맞는 계산인가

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

## 8. 한계

- **구간의 의미:** 95% 구간은 평가 batch를 다시 뽑는 bootstrap으로 구했다. 평가 글이 달라질 때의 흔들림만 담고, **학습 seed가 달라질 때의 흔들림은 담지 않는다.**
- **seed:** Light·Basic 사전학습과 GQA 실험은 seed 1개, head 수 실험은 2개다.
- **여러 변수가 함께 바뀜:** Light와 Basic은 층 수, head 수, vocab, 데이터 양, 학습량, context 길이가 모두 다르다. "더 크고 더 학습했다"까지만 말할 수 있다. 학습 전 유사도는 context 64와 128에서 똑같이 0.90이라, context 길이 자체가 유사도를 크게 바꾸지는 않는다.
- **checkpoint 선택:** Basic은 val loss가 가장 낮은 epoch를 골랐다. 3절 측정은 이와 겹치지 않는 test 리뷰로 했지만, 6절 GQA 실험의 val loss는 고르는 데 쓴 val 글로 쟀다. 모든 조건이 같은 checkpoint에서 출발해 비교 자체는 공정하지만, 절대값은 조금 낙관적일 수 있다.
- **head 수 실험:** H를 바꾸면 head 폭 D = C/H도 함께 바뀐다.
- **GQA 실험:** 추가 학습 1 epoch, 그룹은 번호 순서대로 묶었다. 비슷한 head끼리 묶으면 결과가 달라질 수 있다.
- **측정 범위:** attention 비율(QK)과 끄기 효과만 쟀다. head가 가져오는 정보(OV)는 비교하지 않았다.

---

## 9. 예상 질문

| 질문 | 답 |
|---|---|
| head가 다르다는 걸 어떻게 쟀나? | 위치별 attention 비율의 유사도와 엔트로피로 "다르게 생겼나"를, head 끄기로 "실제로 쓰이나"를 따로 쟀다. 유사도는 학습 전 모델(0.90)과 비교한다 |
| 유사도 0.78은 높은 건가? | 비율이 모두 0 이상이라 고르게 보면 1에 가깝다. 그래서 0과 비교하지 않고 학습 전 0.90과 비교해 "조금 달라졌다", Basic 0.42는 "많이 달라졌다"로 읽는다 |
| 같은 값으로 초기화하면 head가 끝까지 같나? | dropout이 없으면 그렇다. 우리 모델은 attention weight에 dropout(0.1)이 head마다 다르게 걸려서 그것만으로도 달라질 수 있다 |
| 그럼 head를 다르게 만들 수는 없나? | 학습 중 loss에 "head끼리 비슷하면 벌점"을 더하는 연구가 있다 (Li 외 2018). 학습이 끝난 뒤에도 그런 벌점을 넣어 추가 학습하거나, head를 잘라내거나 합치거나(6절), distillation으로 작은 모델에 옮길 수 있다 |
| GQA는 우리가 실험했나? | Basic의 K·V를 평균해 합치고 1 epoch 더 학습했다. val loss가 원래와 ±0.01 이내로 돌아왔다 (6절). 큰 모델과 긴 학습에서도 그런지는 확인하지 않았다 |
| GQA는 학습도 빠르게 하나? | 거의 아니다. Q head 수가 그대로라 score 계산은 같다. 이득은 생성 때 KV cache다 |
| 위치 인코딩이 있는데 cache가 왜 되나? | 앞 token의 위치 번호는 token이 붙어도 그대로다. causal mask 때문에 뒤 token도 재료에 안 들어간다 (7절) |
| "인도"처럼 뜻이 뒤에서 밝혀지면 cache가 틀리지 않나? | cache 없이 다시 계산해도 그 자리는 앞만 보므로 같은 값이 나온다. 뜻은 뒤 token 자리에서 가린다. 애매함은 causal 구조의 성질이고 cache와 상관없다 |

---

## 10. 다시 실행하기

저장소 루트에서 실행한다. `<out>`은 결과 JSON을 둘 폴더다. 그래프는 `presentation/img/`에 저장된다. checkpoint(`.pth`)와 데이터 글(`data/*.txt`, `*.jsonl`)은 `.gitignore` 대상이라 저장소에 없으므로 먼저 만든다.

**준비**
1. 데이터: `python download_data.py`
2. Light checkpoint `data/light_ckpt.pth`: `gpt-lab.ipynb`의 Day 8 "Light 사전 학습" 셀(49번째 셀)을 실행한다.
3. Basic vocab `data/nsmc_bpe_vocab_basic.json`: `python presentation/scripts/make_basic_vocab.py` (직접 구현한 BPE로 CPU 약 27분)
4. Basic checkpoint `data/basic_ckpt_long.pth`: `python presentation/scripts/run_basic_long.py <out>/basic_long.json` (GPU용 PyTorch 필요, encode 약 7분 + 학습 약 6분)

**실험과 그림**

```powershell
python presentation/scripts/heads_look.py <out> light data/light_ckpt.pth
python presentation/scripts/heads_look.py <out> light untrained
python presentation/scripts/heads_look.py <out> basic data/basic_ckpt_long.pth
python presentation/scripts/heads_look.py <out> basic untrained
python presentation/scripts/heads_figures.py <out>
python presentation/scripts/heads_train.py <out>
python presentation/scripts/gqa_convert.py <out>/gqa.json
python presentation/scripts/gqa_plot.py <out>/gqa.json
python presentation/scripts/kv_check.py
```

`presentation/gqa_result.json`은 6절 그래프를 그린 결과 파일이다.

**참고 문헌**
- Vaswani 외, "Attention Is All You Need", 2017
- Michel 외, "Are Sixteen Heads Really Better than One?", NeurIPS 2019
- Voita 외, "Analyzing Multi-Head Self-Attention", ACL 2019
- Li 외, "Multi-Head Attention with Disagreement Regularization", EMNLP 2018
- Shazeer, "Fast Transformer Decoding: One Write-Head is All You Need" (MQA), 2019
- Ainslie 외, "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints", 2023
- Elhage 외, "A Mathematical Framework for Transformer Circuits", Anthropic 2021
