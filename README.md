# head는 정말 다른 것을 볼까? 그리고 그걸 어떻게 쓰나

> **결론 한 줄:** head의 다름은 구조가 보장하지 않고 학습이 만든다. 그래도 남는 head가 많아서, K·V를 head끼리 나눠 쓰는 **GQA**로 줄일 수 있다. 그 이득은 생성할 때 **KV cache**에서 나온다.

| 순서 | 내용 | 시간 |
|:---:|---|:---:|
| 1 | 질문: 코드는 나누기만 한다 | 0:30 |
| 2 | 재 봤다: 다름은 학습이 만든다 | 0:40 |
| 3 | 그런데: 남는 head가 많다 | 0:30 |
| 4 | 그러면 줄이자: GQA | 0:40 |
| 5 | 왜 K·V를 줄이나: KV cache | 0:40 |
| 6 | 우리 모델도 바꿔 봤다 | 0:30 |
| 7 | 결론 | 0:30 |

---

## 1. 질문: 코드는 나누기만 한다

```text
x (B, T, C) → Q, K, V (B, T, C)
            → view (B, T, H, D) → transpose (B, H, T, D)       C = H × D
            → head마다 따로 attention → 다시 합침 (B, T, C)
```

- head를 나누는 코드는 `view`와 `transpose`뿐이다.
- loss에도 "head끼리 달라라"는 항이 없다. head를 다르게 만드는 것은 무작위 초기값과 dropout 같은 **무작위성뿐**이다.

> multi-head는 "head마다 다른 관계를 본다"고 설명한다. **정말 그럴까?**

---

## 2. 재 봤다: 다름은 학습이 만든다

**어떻게 쟀나:** 같은 위치에서 두 head가 앞 token을 보는 비율이 얼마나 겹치는지(cosine 유사도)를 재고, 모든 위치와 head 쌍으로 평균했다.

![유사도를 재는 방법](presentation/img/cosine_explained.png)

| | 학습 전 | Light (덜 학습) | Basic (더 학습) |
|---|:---:|:---:|:---:|
| head끼리 평균 유사도 | **0.90** | **0.78** | **0.42** |

- 학습 전에는 head들이 거의 같은 곳을 본다.
- 학습할수록 달라진다. **다름은 구조가 아니라 학습이 만든다.**

<details>
<summary>모델 정보</summary>

| | Light | Basic |
|---|---|---|
| 구조 | 2층, 4 head, C=128, context 64 | 4층, 6 head, C=192, context 128 |
| parameter | 660,224 | 2,954,112 |
| 학습 | 10만 자, 5 epoch | 150만 자, 20 epoch 중 val loss 최저 epoch |

측정은 학습에도 checkpoint 선택에도 쓰지 않은 감성 분류 test 리뷰 10만 자로 했다.
</details>

---

## 3. 그런데: 남는 head가 많다

**기준: 학습이 끝난 모델에서, 평가할 때만** head 출력을 0으로 바꾸고 loss가 얼마나 오르는지 쟀다. 다시 학습하지 않았고 weight도 바꾸지 않았다.

![Light vs Basic, head 출력을 0으로 바꿨을 때 loss 변화](presentation/img/heads_side_by_side.png)

| 0으로 바꾼 범위 | Light | Basic |
|---|:---:|:---:|
| 모든 블록의 모든 head | +0.45% | +1.06% |
| head 하나씩 | 모두 +0.01~+0.04% | 앞 블록 대부분 0과 구분 안 됨, 마지막 블록에 몰림 (최대 +0.16%) |

- residual 덕분에 모델은 멈추지 않고, **지금 token만 보고 다음 token을 맞히는 상태**가 된다. 그래도 loss는 1% 안팎만 올랐다.
- 이 모델들은 아직 앞 문맥에서 얻는 몫이 작고, 그 몫도 일부 head에 몰려 있다. **출력을 0으로 바꿔도 loss가 거의 그대로인 head가 많다.**

> **남는다면, 줄여도 되지 않을까?**

---

## 4. 그러면 줄이자: GQA

**GQA (Grouped-Query Attention):** Q head는 그대로 두고, **K·V를 여러 head가 한 세트씩 같이 쓰게** 한다.

```text
MHA (지금 코드)                    GQA (2그룹)

Q head:  0   1   2   3             Q head:  0   1   2   3
         │   │   │   │                      └─┬─┘   └─┬─┘
K·V:     0   1   2   3             K·V:       0       1
```

**비유:** head마다 **이름표(K)**와 **내용 카드(V)**를 한 세트씩 들고 있었다. GQA는 여러 head가 카드 한 세트를 같이 쓴다. **질문(Q)은 각자 따로** 하니까, 어디를 볼지는 head마다 여전히 다르다.

| | Q head | K·V head |
|---|:---:|:---:|
| MHA | H개 | H개 |
| **GQA** | H개 | G개 (그룹마다 1세트) |
| MQA | H개 | 1개 |

- 실제 모델은 **처음부터 GQA로 학습**하고, **번호 순서로** 묶는다. 예: OpenAI가 weight를 공개한 **gpt-oss-120b**는 층마다 Q head 64개, **K·V head 8개**다 (Q head 8개가 K·V 한 세트를 같이 씀). Llama 2 70B, Llama 3, Mistral도 GQA를 쓴다.
- 이미 학습된 MHA 모델은 그룹 안 K·V weight를 **평균해 합친 뒤** 짧게 추가 학습한다 (원래 사전학습의 약 5%).

> **그런데 왜 하필 K·V를 줄일까? 생성할 때 저장하는 게 K·V이기 때문이다.**

---

## 5. 왜 K·V를 줄이나: KV cache

**비유:** 글을 한 token씩 만들 때, 새 token은 앞 token들의 이름표(K)와 내용 카드(V)를 보고 다음 말을 정한다.

```text
새 token마다 앞 카드를 전부 다시 만든다     →  글이 길수록 느려짐
앞 카드는 바뀌지 않으니 상자에 저장해 둔다  →  KV cache (빠름, 대신 상자가 커짐)
```

- 앞 token의 K·V가 안 바뀌는 이유: **causal mask** 때문에 뒤 token이 앞 token에 영향을 주지 않는다. 우리 모델에서도 확인했다 (`presentation/scripts/kv_check.py`: token을 붙이면 앞 K·V가 같고, 앞을 잘라 위치가 당겨지면 달라진다).
- **상자 크기는 K·V head 수에 비례한다.** GQA로 카드 세트가 줄면 상자도 그만큼 작아진다.

| gpt-oss-120b (36층, head 폭 64, 16bit), 대화 하나 4,096 token | K·V head | token 하나당 | 대화 하나 |
|---|:---:|:---:|:---:|
| MHA였다면 | 64 | 576KB | 약 2.4GB |
| GQA (실제) | 8 | 72KB | 약 **0.3GB** |

```text
KV cache = 2(K와 V) × 36층 × K·V head 수 × 64 × 2byte × token 수
```

대화 하나에 드는 공간이 1/8이 되니, 같은 메모리에 대화를 8배 담거나 8배 긴 글을 처리할 수 있다.

<sub>위 계산은 모든 층이 문맥 전체를 저장한다고 본 값이다. gpt-oss는 층 절반이 앞 128 token만 보는 구조라 실제 cache는 이보다 더 작다.</sub>

> GQA는 학습할 때는 거의 이득이 없다. 이득은 **생성할 때 KV cache에서만** 나온다.

---

## 6. 우리 모델도 바꿔 봤다

Basic(MHA, head 6개)의 K·V를 그룹별로 평균해 합치고, 1 epoch 더 학습했다. 대조군은 합치지 않고 같은 1 epoch만 더 학습한 모델이다.

![GQA 변환 결과](presentation/img/gqa.png)

| K·V head | KV cache (128 token) | 합친 직후 | 1 epoch 더 학습 후 | 대조군과 차이 |
|:---:|:---:|:---:|:---:|:---:|
| 6 (대조군) | 768KB | 5.450 | 5.450 | 0 |
| 3 | 384KB | 5.479 | 5.442 | −0.008 |
| 2 | 256KB | 5.495 | 5.447 | −0.004 |
| 1 (MQA) | 128KB | 5.505 | 5.455 | +0.004 |

- 합친 직후에는 나빠진다. 많이 합칠수록 더 나빠진다.
- **1 epoch만 더 학습하면 원래와 ±0.01 이내로 돌아온다.** KV cache는 최대 1/6.

---

## 7. 결론

1. head의 다름은 보장되지 않는다. **학습이 만들고, 남는 부분이 있다.**
2. 남는 K·V를 head끼리 나눠 쓰는 것이 **GQA**이고, 그 이득은 생성 때 **KV cache**에서 나온다. 실제 모델은 처음부터 GQA로 학습하고 번호 순서로 묶는다.
3. **이미 학습된 모델을 바꿀 때는, 비슷한 head끼리 묶으면 나아졌다는 보고가 있다.** AsymGQA는 LLaMA-2-7B에서 MMLU 29.0 → 36.5를 보고했다. 다만 기본 방식이 찍기 수준(4지선다 25점)까지 떨어진 조건이고, 그룹 크기를 다르게 한 효과도 섞여 있으며, 다른 연구(Jin 외)에서는 차이가 작았다.

---

## 예상 질문

| 질문 | 답 |
|---|---|
| GQA면 결국 head 하나 쓰는 거 아냐? | 아니다. Q는 head마다 그대로라 어디를 볼지는 head 수만큼 다르다. 나눠 쓰는 건 K·V뿐이다 |
| 묶는 기준은? | 몇 그룹으로 할지는 메모리와 성능을 보고 사람이 정한다. 누구끼리 묶을지는 번호 순서다. 처음부터 그렇게 학습하니 기준이 필요 없다 |
| 유사도로 묶는 게 정답이야? | 아니다. 한 연구는 효과가 컸고 다른 연구는 작았다. head마다 K·V 좌표축이 제각각이라, 회전으로 맞추지 않고 잰 유사도는 실제로 하는 일이 비슷한지를 정확히 반영하지 못할 수 있다 |
| 위치 정보가 있는데 KV cache를 재사용해도 돼? | 앞 token의 위치 번호는 token이 붙어도 그대로다. 앞을 잘라 위치가 당겨질 때만 다시 계산해야 한다 |
| 우리 코드에 KV cache가 있어? | 없다. `generate_text_simple`은 매번 처음부터 다시 계산한다. 성립 조건만 확인했다 |
| head 출력을 0으로 바꾸면 다시 학습해? | 아니다. 학습이 끝난 모델에서 평가할 때만 바꿨다. residual로 token 자기 벡터는 그대로 넘어가서 모델은 지금 token만 보고 예측하는 상태가 된다 |
| 유사도 0.78이면 겹친 거야? | attention 비율은 모두 0 이상이라 고르게 보기만 해도 1에 가깝다. 그래서 0이 아니라 학습 전 0.90과 비교한다 |

## 한계

- 95% 구간은 평가 글의 흔들림만 담고, 학습 seed의 흔들림은 담지 않는다. 사전학습과 GQA 실험은 seed 1개다.
- Light와 Basic은 층 수, head 수, 데이터 양, 학습량이 모두 다르다. "더 크고 더 학습했다"까지만 말할 수 있다.
- GQA 실험의 val loss는 checkpoint를 고를 때 쓴 val 글로 쟀다. 모든 조건이 같은 checkpoint에서 출발해 비교는 공정하지만 절대값은 조금 낙관적일 수 있다.

---

## 다시 실행하기

저장소 루트에서 실행한다. `<out>`은 결과 JSON을 둘 폴더다. checkpoint(`.pth`)와 데이터는 `.gitignore` 대상이라 먼저 만든다.

1. 데이터: `python download_data.py`
2. Light checkpoint `data/light_ckpt.pth`: `gpt-lab.ipynb`의 Day 8 "Light 사전 학습" 셀(49번째 셀)
3. Basic vocab: `python presentation/scripts/make_basic_vocab.py` (CPU 약 27분)
4. Basic checkpoint: `python presentation/scripts/run_basic_long.py <out>/basic_long.json` (GPU, 약 13분)

```powershell
python presentation/scripts/heads_look.py <out> light data/light_ckpt.pth
python presentation/scripts/heads_look.py <out> light untrained
python presentation/scripts/heads_look.py <out> basic data/basic_ckpt_long.pth
python presentation/scripts/heads_look.py <out> basic untrained
python presentation/scripts/heads_figures.py <out>
python presentation/scripts/gqa_convert.py <out>/gqa.json
python presentation/scripts/gqa_plot.py <out>/gqa.json
python presentation/scripts/kv_check.py
```

## 참고 문헌

- Vaswani 외, "Attention Is All You Need", 2017
- Clark 외, "What Does BERT Look At? An Analysis of BERT's Attention", BlackboxNLP 2019
- Michel 외, "Are Sixteen Heads Really Better than One?", NeurIPS 2019
- Voita 외, "Analyzing Multi-Head Self-Attention", ACL 2019
- Shazeer, "Fast Transformer Decoding: One Write-Head is All You Need" (MQA), 2019
- Ainslie 외, "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints", 2023
- OpenAI, "gpt-oss-120b & gpt-oss-20b Model Card", 2025 (층마다 Q head 64개, K·V head 8개의 GQA)
- Chen 외, "Optimised Grouped-Query Attention Mechanism for Transformers" (AsymGQA), arXiv 2406.14963, 2024
- Jin 외, "Align Attention Heads Before Merging Them: An Effective Way for Converting MHA to GQA", arXiv 2412.20677, 2024
