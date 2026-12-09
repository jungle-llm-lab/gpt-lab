# Basic(MHA, 6 head)을 GQA로 바꾸면 성능이 얼마나 떨어지나.
# GQA 논문(Ainslie 외 2023) 방식: 같은 그룹 head의 K·V weight를 평균해 합친 뒤(mean pooling) 짧게 추가 학습(uptraining).
# 구조는 그대로 두고 그룹 안 head의 W_key·W_value 행을 같은 값으로 묶는다 → 그룹 안 head가 같은 K·V를 쓰므로 GQA와 같은 계산.
# 실행: 저장소 루트에서 GPU용 python으로  python presentation/scripts/gqa_convert.py <결과 json 경로>
import sys, time, json, torch
from pathlib import Path
sys.path.insert(0, "src")
from utils import set_seed, get_device
from configs import BASIC_CONFIG, BASIC_TRAIN, BASIC_DATA
from bpe import BPETokenizer
from dataset import create_dataloader_v1
from model import GPTModel
from train import load_checkpoint, calc_loss_batch, calc_loss_loader

DEV = get_device()
H, C, L = BASIC_CONFIG["n_heads"], BASIC_CONFIG["emb_dim"], BASIC_CONFIG["n_layers"]
D, T = C // H, BASIC_CONFIG["context_length"]
UPTRAIN_STEPS = 392  # 1 epoch. 사전학습 15 epoch의 약 7% (논문은 약 5%)

def tie_kv(model, G):
    """그룹마다 K·V weight를 평균해 같은 값으로 맞춘다 (G = K·V head 수)."""
    with torch.no_grad():
        for blk in model.trf_blocks:
            for lin in (blk.att.W_key, blk.att.W_value):
                w = lin.weight.view(G, H // G, D, C)          # 출력 행 h*D:(h+1)*D 가 head h
                w.copy_(w.mean(1, keepdim=True).expand_as(w))

def kv_shared(model, G):
    w = model.trf_blocks[0].att.W_key.weight.view(G, H // G, D, C)
    return bool((w - w[:, :1]).abs().max() < 1e-6)

tok = BPETokenizer(vocab_size=BASIC_DATA["vocab_size"]).load(BASIC_DATA["vocab_path"])
corpus = Path("data/nsmc_lm_train.txt").read_text(encoding="utf-8")[:BASIC_DATA["chars"]]
val_text = Path("data/nsmc_lm_val.txt").read_text(encoding="utf-8")
t0 = time.time()
set_seed(42)
tr = create_dataloader_v1(corpus, tok, batch_size=BASIC_TRAIN["batch_size"], max_length=T, stride=T, drop_last=True, shuffle=True)
va = create_dataloader_v1(val_text, tok, batch_size=BASIC_TRAIN["batch_size"], max_length=T, stride=T, drop_last=False, shuffle=False)
print(f"encode {time.time() - t0:.0f}초", flush=True)

def val_loss(m):
    m.eval()
    with torch.no_grad():
        return calc_loss_loader(va, m, DEV)

res = []
for G in [6, 3, 2, 1]:
    set_seed(42)
    m = GPTModel(BASIC_CONFIG).to(DEV)
    load_checkpoint(m, None, "data/basic_ckpt_long.pth", DEV)
    before = val_loss(m)
    tie_kv(m, G); assert kv_shared(m, G)
    merged = val_loss(m)
    opt = torch.optim.AdamW(m.parameters(), lr=BASIC_TRAIN["learning_rate"], weight_decay=BASIC_TRAIN["weight_decay"])
    m.train(); step = 0
    while step < UPTRAIN_STEPS:
        for x, y in tr:
            opt.zero_grad(); calc_loss_batch(x, y, m, DEV).backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), BASIC_TRAIN["grad_clip"])
            opt.step(); tie_kv(m, G)  # 갱신 뒤 다시 묶어 그룹 안 K·V가 계속 같게 유지
            step += 1
            if step == UPTRAIN_STEPS: break
    assert kv_shared(m, G)
    after = val_loss(m)
    cache_kb = 2 * L * T * G * D * 4 / 1024  # K·V, 층, token, K·V head, head 폭, float32 4 byte
    res.append(dict(G=G, before=before, merged=merged, after=after, cache_kb=cache_kb))
    print(f"### K·V head {G}: 원래 {before:.4f} → 합친 직후 {merged:.4f} → 추가 학습 후 {after:.4f} | KV cache {cache_kb:.0f}KB/문장", flush=True)
json.dump(res, open(sys.argv[1], "w"), indent=1)
