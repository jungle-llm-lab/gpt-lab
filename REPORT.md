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
### 2.2 Dataset (`GPTDatasetV1`)·Embedding
### 2.3 Attention (single-head, causal multi-head)
### 2.4 Block·GPT (LayerNorm, FeedForward, TransformerBlock, GPTModel, `calc_loss_batch`, generation)
### 2.5 분류 (`prepare_for_classification`, `last_token_logits`)

---

## 3. 검증 결과

- 전체 테스트 결과 (`python tools/selfcheck.py --all`):
- 초기 loss와 `ln(vocab_size)` 비교: ____ vs ____
- causal mask 확인 (mask 적용 전·후 attention matrix, 미래 token 변경 실험):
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
| (Day 4) `AssertionError: 미래 token을 바꿨더니 과거 출력이 변했습니다. 정보 누출이 있습니다.` 예외 없이 테스트만 실패 | `test_changing_future_does_not_change_past`: 뒤쪽 token 4, 5번만 바꾼 두 입력 | 0~3번 위치 출력이 달라짐. "과거 출력은 미래 token에 의존하지 않는다"는 causal 불변조건이 깨짐 | `attn_scores.masked_fill(mask, -torch.inf)`의 반환값을 대입하지 않음. `masked_fill`은 새 텐서를 반환하므로 원본 score에는 mask가 적용되지 않음 | 반환값을 대입하거나 in-place 방식으로 바꾼 뒤 Day 4 selfcheck 통과 |
| (Day 4) `IndexError: The shape of the mask [3, 3] at index 0 does not match the shape of the indexed tensor [1, 3, 3] at index 0`. 노트북 traceback은 엉뚱한 줄을 가리킴 | score `(1, 3, 3)`, causal mask `(3, 3)` | bool 인덱싱 `attn_scores[mask]`는 mask를 **앞쪽 축** `(B, T)`에 맞춤. B ≠ T라서 shape 불일치 | mask가 마지막 두 축 `(T, T)`에 맞아야 하는데 앞 축부터 정렬됨. traceback 줄 불일치는 파일 수정 후 커널이 옛 코드 객체로 줄 번호를 보고했기 때문 | `attn_scores[..., mask] = -torch.inf`로 수정. `(2,3,3)`, `(2,4,3,3)`에서 shape 확인, `masked_fill` 결과와 `torch.equal` → True. Day 4 selfcheck 통과 |
| (Day 6) **오류 메시지 없음.** `test_model.py` 13개가 모두 통과했지만 블록 계산이 틀림 | emb_dim=8, T=4, n_heads=2, drop_rate=0. FFN 가중치를 모두 0으로 만든 `TransformerBlock` | FFN 출력이 0이면 블록 출력은 `x + att(norm1(x))`여야 함. 실제로는 `out == x`가 True여서 attention 결과가 출력에서 사라짐 | FFN 경로의 shortcut으로 attention residual 결과가 아니라 **블록 입력 x**를 더함. "각 경로 직전의 x"를 블록 전체의 입력으로 잘못 해석 | 경로마다 `shortcut = x`를 다시 저장하도록 수정. 같은 데모에서 `out == x` False, `out == x + att(norm1(x))` True. Day 6 selfcheck 13 passed |

---

## 6. 참고와 AI 사용

AI 사용 자체는 감점 사유가 아닙니다. 사용 사실과 검증 과정을 기록합니다.

| 출처 (교재 / HINTS.md 단계 / 동료 / AI) | 질문·참고 내용 | 먼저 시도한 것 | 직접 검증한 방법 |
|---|---|---|---|
| HINTS 2단계 + AI (Claude) | (Day 4) causal mask 적용 방법. `s[mask]`와 `s[..., mask]`의 축 정렬 차이, `masked_fill`(새 텐서 반환)과 in-place 대입의 차이 | `dir(torch)`로 `masked_fill`을 찾아 사용 → 대입 누락으로 정보 누출 실패. `attn_scores[mask]` → IndexError. 이전에 본 문법 `[..., mask]`로 통과했지만 이유를 몰라 질문 | 작은 텐서 `(2,3,3)`, `(2,4,3,3)`에서 인덱싱 결과 shape 확인. `[..., mask]`와 `masked_fill` 결과를 `torch.equal`로 비교 → True |
| AI (Claude) | (Day 4) 오류 메시지 해석. 노트북 traceback이 엉뚱한 줄을 가리키는 이유(파일 수정 후 커널의 코드 객체와 디스크 파일 불일치)와 IndexError, "정보 누출" assert 메시지의 의미 | 노트북 셀 실행 중 에러 확인. 기억나는 에러 문구("정보 누출")를 바탕으로 원인 추정 | 커널 재시작 후 셀 재실행. `tests/test_attention_practice.py`에서 해당 assert 메시지 위치 확인. 수정 후 Day 4 selfcheck 통과 (5번 섹션 참고) |
| AI (Claude) | (Day 6) selfcheck 재실행과 `TransformerBlock.forward` 코드 리뷰. 테스트는 통과했지만 FFN 경로 shortcut이 블록 입력 x를 더한다는 지적을 받음. 정답 코드는 받지 않고 TODO 주석의 "각 경로 직전"을 다시 읽는 힌트만 받음 | LayerNorm, FeedForward, TransformerBlock을 구현하고 테스트 13개 통과까지 확인 | FFN 가중치를 0으로 만든 데모로 수정 전 `out == x` True, 수정 후 `out == x + att(norm1(x))` True 확인. Day 6 selfcheck 재실행 13 passed |
| AI (Claude) | (Day 7) `GPTModel.forward` 코드 리뷰. 위치 인덱스 `torch.arange(T)`를 device 지정 없이 CPU에 만들어서, CPU 환경 테스트는 통과하지만 GPU에서는 device 불일치가 난다는 지적을 받음. `tensor.device`는 메서드가 아니라 속성이라는 점과 생성 함수의 `device=` 인자도 설명 들음 | TODO docstring의 device 주의사항을 다시 읽고 `in_idx.device()`로 장치를 가져오도록 수정 → `TypeError: 'torch.device' object is not callable` | 괄호를 지우고 `torch.arange(T).to(in_idx.device)`로 수정. Day 7 selfcheck 28 passed. 로컬에 CUDA가 없어서 GPU 실행은 아직 확인하지 못함 |

---

## 7. 회고

- 이해한 개념:
- 남은 질문:
- 다시 구현할 때 확인할 것:
