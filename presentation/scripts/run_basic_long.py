# 노트북 Basic 셀(52)에서 epoch만 20으로 늘리고, val loss가 가장 낮은 epoch를 data/basic_ckpt_long.pth로 저장. 저장소 루트에서 GPU용 python으로 실행.
import sys, time, torch
from pathlib import Path
sys.path.insert(0, "src")
from utils import set_seed, get_device, count_parameters
from configs import BASIC_CONFIG, BASIC_TRAIN, BASIC_DATA, assert_vocab_match
from bpe import BPETokenizer
from dataset import create_dataloader_v1
from model import GPTModel
from train import train_model_simple, plot_losses, generate, text_to_token_ids, token_ids_to_text

set_seed(42)
DEVICE = get_device()
print("torch", torch.__version__, "| device", DEVICE, torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "")
corpus = Path("data/nsmc_lm_train.txt").read_text(encoding="utf-8")
val_corpus = Path("data/nsmc_lm_val.txt").read_text(encoding="utf-8")

basic_tok = BPETokenizer(vocab_size=BASIC_DATA["vocab_size"]).load(BASIC_DATA["vocab_path"])
assert_vocab_match(BASIC_CONFIG, basic_tok)

ctx = BASIC_CONFIG["context_length"]
t0 = time.time()
tr = create_dataloader_v1(corpus[:BASIC_DATA["chars"]], basic_tok, batch_size=BASIC_TRAIN["batch_size"],
                          max_length=ctx, stride=ctx, drop_last=True, shuffle=True)
va = create_dataloader_v1(val_corpus, basic_tok, batch_size=BASIC_TRAIN["batch_size"],
                          max_length=ctx, stride=ctx, drop_last=False, shuffle=False)
print(f"encode {time.time()-t0:.0f}초 | train {len(tr.dataset):,}개 / val {len(va.dataset):,}개 sample", flush=True)

set_seed(42)
model = GPTModel(BASIC_CONFIG).to(DEVICE)
print(f"파라미터 {count_parameters(model):,} | {len(tr)} steps/epoch", flush=True)
opt = torch.optim.AdamW(model.parameters(), lr=BASIC_TRAIN["learning_rate"], weight_decay=BASIC_TRAIN["weight_decay"])
import json
from train import calc_loss_loader, save_checkpoint
EPOCHS = 20  # 기본 2 epoch는 학습 부족. 과적합 대비로 epoch마다 전체 val loss를 재고 가장 낮은 것을 저장
hist, best = [], 9e9
t0 = time.time()
for ep in range(EPOCHS):
    train_model_simple(model, tr, va, opt, DEVICE, num_epochs=1, eval_freq=10**9, eval_iter=BASIC_TRAIN["eval_iter"],
                       start_context="이 영화는", tokenizer=basic_tok, grad_clip=BASIC_TRAIN["grad_clip"])
    model.eval()
    with torch.no_grad():
        v = calc_loss_loader(va, model, DEVICE); t = calc_loss_loader(tr, model, DEVICE, num_batches=50)
    hist.append(dict(epoch=ep + 1, train=t, val=v))
    print(f"### epoch {ep+1}: train {t:.3f} val {v:.3f} ({time.time()-t0:.0f}초)", flush=True)
    if v < best:
        best = v; save_checkpoint(model, None, "data/basic_ckpt_long.pth")
json.dump(hist, open(sys.argv[1], "w"))
print(f"최저 val {best:.3f} | GPU 최대 메모리 {torch.cuda.max_memory_allocated() / 2**20:.0f}MB")
from train import load_checkpoint
load_checkpoint(model, None, "data/basic_ckpt_long.pth", DEVICE)
model.eval()
for p in ["이 영화는", "배우들 연기가"]:
    ids = text_to_token_ids(p, basic_tok).to(DEVICE)
    print(f"[greedy] {token_ids_to_text(generate(model, ids, 30, ctx, temperature=0.0), basic_tok)!r}")
    set_seed(0)
    print(f"[T=0.8 top-k=20] {token_ids_to_text(generate(model, ids, 30, ctx, temperature=0.8, top_k=20), basic_tok)!r}")
