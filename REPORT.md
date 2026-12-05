# REPORT — mini GPT LLM 구현

코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성합니다.

## 0. 반·팀원

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
|---|---|---|---|
| | | | |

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

---

## 2. 핵심 구현

판단한 지점과 틀리기 쉬운 부분을 씁니다.

### 2.1 BPE (`get_pair_counts`, `merge_pair`, `train`)

- `get_pair_counts`: `zip(ids, ids[1:])`로 이웃한 두 token을 짝으로 꺼내고, 딕셔너리에 `get(pair, 0) + 1`로 센다. 저장하는 key와 꺼내는 key가 같은 튜플 `(a, b)`여야 한다.
- `merge_pair`: 한 칸 또는 두 칸을 움직여야 해서 `for` 대신 인덱스를 직접 움직이는 `while`을 썼다. 짝이면 `new_id`를 담고 두 칸, 아니면 지금 값을 담고 한 칸 간다. 그래서 `[5, 5, 5]`가 `[99, 5]`가 되고 겹쳐 치환하지 않는다.
  - 틀리기 쉬운 곳: 다음 칸이 있는지(`i + 1 < len(ids)`)를 `and`의 왼쪽에 둬야 마지막 칸에서 `IndexError`가 나지 않는다. 입력 리스트를 고치지 않고 새 리스트에 담는다.
- `train`: 한 번 반복할 때 짝 빈도를 세고 → 가장 잦은 짝을 고르고(동점이면 ID가 작은 짝, `key=(counts[p], -p[0], -p[1])`) → 빈도가 2 미만이면 멈추고 → 새 ID(현재 어휘 크기)와 두 token의 bytes를 이은 값을 `id_to_token`, `token_to_id`, `merges` 세 곳에 기록하고 → `ids`를 합친다.
  - `merges` 순서와 새 ID 규칙(`260 + k`)이 어긋나면 `encode` 결과가 달라진다.

### 2.2 Dataset (`GPTDatasetV1`)·Embedding

- 시작 위치를 `range(0, len(token_ids) - max_length, stride)`로 움직이며 input은 `[i : i + max_length]`, target은 한 칸 민 `[i + 1 : i + max_length + 1]`로 자른다.
- target이 한 칸 밀린 이유: 다음 token을 예측하도록 학습하기 때문에 각 위치의 정답은 바로 다음 위치의 token이다. stride와는 상관없다.
- 범위 끝을 `len - max_length`로 둔 이유: target에 한 칸이 더 필요해서, 마지막 시작 위치에서도 `시작 + max_length`의 token이 있어야 한다.
- stride를 max_length보다 작게 하면 샘플 수는 늘고 이웃한 샘플끼리 겹친다.
- token embedding은 무슨 token인지(뜻), position embedding은 문장 안에서 몇 번째 자리인지를 나타내고, 둘을 더해서 넣는다. 처음엔 "정제해서 넣는다"고 생각했는데 단순한 덧셈이다.

### 2.3 Attention (single-head, causal multi-head)

single-head (`scaled_dot_product_attention`)를 손계산으로 먼저 따라간 뒤 구현했다.

| 단계 | 하는 일 | shape |
|---|---|---|
| 1 | Q와 뒤집은 K의 행렬 곱(`@`)으로 점수 | (B, T, D) → (B, T, T) |
| 2 | mask가 True인 칸을 `-inf`로 (`masked_fill` 결과를 다시 담음) | (B, T, T) |
| 3 | √D로 나누고 마지막 축(key 방향)으로 softmax | (B, T, T) |
| 4 | dropout을 적용한 weight로 V를 가중합 | (B, T, D) |

- 손계산 예: token `[1,0]`, `[0,1]`, `[1,1]`에서 mask 없이 token 1의 점수 `[0, 1, 1]` → ÷√2 → softmax `[0.2, 0.4, 0.4]` → V 가중합 `[0.6, 0.8]`.
- score의 (i, j): i번 token이 j번 token을 얼마나 참고할지 나타내는 점수(두 벡터의 내적).
- √D로 나누는 이유: D가 크면 내적이 커져 softmax가 한 칸에 쏠리고 기울기가 거의 0이 된다. 예: `[1, 2, 3]` → `[0.09, 0.24, 0.67]`이지만 8배 하면 `[0.0000001, 0.0003, 0.9997]`.
- 대각선을 가리지 않는 이유: 첫 token은 자기 자신만 볼 수 있어서 대각선까지 가리면 행 전체가 `-inf`가 되어 `nan`이 나온다. 자기 자신은 이미 받은 입력이지 미래가 아니다.
- 틀리기 쉬운 곳:
  - 축 번호를 음수(`-2, -1`, `dim=-1`)로 써야 Day 5의 `(B, H, T, D)`에도 그대로 쓸 수 있다.
  - 반환하는 `attn_weights`는 dropout 전 값이라, 섞을 때 쓰는 weight를 다른 변수에 둔다.

### 2.4 Block·GPT (LayerNorm, FeedForward, TransformerBlock, GPTModel, `calc_loss_batch`, generation)
### 2.5 분류 (`prepare_for_classification`, `last_token_logits`)

---

## 3. 검증 결과

- 전체 테스트 결과 (`python tools/selfcheck.py --all`): Day 4까지 Day별로 확인. Day 2 `17 passed`, Day 3 `6 passed`, Day 4 `10 passed`.
- 초기 loss와 `ln(vocab_size)` 비교: ____ vs ____
- causal mask 확인 (mask 적용 전·후 attention matrix, 미래 token 변경 실험): Day 4 테스트로 확인. mask가 있으면 미래 칸 weight가 0이고 첫 token은 자기 자신에 1.0, 미래 token을 바꿔도 앞 위치의 출력이 같다. mask가 없으면 미래 칸 weight가 0보다 크다.
- tiny-batch overfit: 초기 loss ____ -> 최종 loss ____ (____ step)

---

## 4. 규모별 실행

완료하지 못한 규모는 중단한 위치, 실행 환경, 확인한 결과를 기록합니다.

| 규모 | vocab | context | parameter 수 | step | 실행 범위 | train loss 변화 | validation loss 변화 |
|---|---:|---:|---:|---:|---|---|---|
| Smoke | 300 | 32 | | | | | |
| Light | 1000 | 64 | | | | | |
| Basic | 3000 | 128 | | | | | |

- 실행 환경 (로컬 CPU / Colab GPU 등):
- loss curve: (이미지 첨부)
- 완료한 가장 큰 규모의 생성 예시 (prompt, 생성 방식, 결과):
- 감성 분류 실행 조건 (backbone, 데이터 수, max_length, epoch):
- 감성 분류 loss, 관찰 정확도, 예측 예시:

---

## 5. 오류와 해결

| 증상 (오류 메시지) | 최소 입력 | 실제 tensor 상태·실패한 불변조건 | 원인 | 수정 후 검증 |
|---|---|---|---|---|
| `get_pair_counts` 결과가 틀림 (실행 전 코드 검토에서 발견) | `[1, 2, 1, 2, 3]` | `count.get(a, 0)`으로 꺼내 `(1, 2)`가 늘 1 | 저장한 key `(a, b)`와 꺼낸 key `a`가 다름 | `TestGetPairCounts` 3 passed |
| 빈 딕셔너리 대신 타입이 들어감 (실행 전 발견) | 함수 첫 줄 | `count = dict[int, int]` | 타입 표기를 값으로 씀. 빈 딕셔너리는 `{}` | 같은 테스트 |
| `merge_pair`에서 `IndexError: list index out of range` | `[1, 2, 3]`, pair `(7, 8)` | 마지막 칸에서 `ids[i + 1]`을 읽음 | 다음 칸이 있는지 먼저 확인하지 않음 | `i + 1 < len(ids) and ...` 순서로 고친 뒤 `TestMergePair` 4 passed |
| `TestTrain` 4개가 `NoneType` 오류 | `"aaabdaaabac"` | `train()`이 `None`을 돌려줌 | 반복 뒤 `return self`가 빠짐 | BPE 17 passed |
| attention 점수 계산이 내적이 아님 (실행 전 발견) | (B, T, D) 입력 | `queries * keys.transpose(-2, -1)` | `*`는 같은 자리끼리 곱, 내적은 `@` | Day 4 테스트 |
| dropout 순서 오류 (실행 전 발견, `test_dropout_applies_to_value_sum_only`가 잡는 경우) | dropout p=1.0 | dropout 전 weight로 V를 섞음, 또는 dropout 후 weight를 반환 | 섞는 줄을 dropout 앞에 둠 / 반환 변수를 바꿈 | 섞는 줄을 dropout 뒤로 옮기고 `attn_weights`를 반환해 10 passed |
| 고쳤는데 Day 4 테스트 10개가 그대로 실패 | — | 파일에 첫 줄만 있음 | 편집한 코드를 파일에 저장하지 않음 | 저장 후 10 passed |

---

## 6. 참고와 AI 사용

AI 사용 자체는 감점 사유가 아닙니다. 사용 사실과 검증 과정을 기록합니다.

| 출처 (교재 / HINTS.md 단계 / 동료 / AI) | 질문·참고 내용 | 먼저 시도한 것 | 직접 검증한 방법 |
|---|---|---|---|
| AI (Claude) | Day 1 개념(파라미터, 다음 token 고르기, 임베딩)과 Transformer 관련 논문 정리 페이지 | 교재 1장을 읽고 질문 | Day 1·3·4 selfcheck 질문에 직접 답하고 피드백을 받아 다시 답함 |
| AI (Claude) | BPE 전에 필요한 파이썬 문법 연습 페이지 2개 (정답 코드 없음, 다른 주제 예제) | — | — |
| AI (Claude) | `get_pair_counts`: `zip`, docstring, `dict.get` 문법 설명. 내가 쓴 코드의 틀린 줄을 짚어 줌 | 의사 코드와 코드를 먼저 써서 보여 줌 | `pytest tests/test_bpe.py -k TestGetPairCounts` |
| AI (Claude) | `merge_pair`: 수도 코드, 조각 예제 3개(한 칸·두 칸 이동, 조건별로 담기, 다음 칸 확인과 튜플 비교), 비슷한 문제(양말 짝 세기) 코드 | "감이 안 잡힌다"고 해서 단계별로 받음 | `TestMergePair` 4 passed |
| AI (다른 도우미) | `merge_pair` 규칙과 새 token 번호 배치, `train`의 세 곳 기록과 `return self` | 직접 작성 후 질문 | BPE 17 passed |
| AI (Claude) | Day 4 attention을 숫자 예제로 손계산 (단계별로 나눠 직접 계산) | 단계별 질문에 직접 계산해 답함 (합, 비율, 가중합) | 손계산 값과 설명이 맞는지 확인받음 |
| AI (Claude) | Day 4 각 줄을 빈칸 채우기 형태로 안내 (`@`, `masked_fill`, `softmax(dim=-1)`, dropout 순서) | 빈칸을 직접 채우고 틀린 곳을 고침 | `pytest tests/test_attention_practice.py` 10 passed |
| AI (Claude) | 이 REPORT의 2.1~2.3절, 3절 일부, 5절, 6절 초안 작성 | — | 아직 직접 검토하지 않음. 읽은 뒤 고칠 것 |

---

## 7. 회고

- 이해한 개념:
- 남은 질문:
- 다시 구현할 때 확인할 것:
