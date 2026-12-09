# 실험 3: Light 설정에서 n_heads만 1·2·4·8로 바꾼 통제 실험 (seed 2개). gpt-lab-v2 폴더에서 실행.
# 고정: 데이터 10만 자, tokenizer, C=128(그래서 head 폭 D=C/H는 같이 바뀜), 층 2, lr, epoch 5, batch 8, context 64
import sys, time, json, torch
from pathlib import Path
sys.path.insert(0, "src")
from utils import set_seed
from configs import LIGHT_CONFIG, LIGHT_TRAIN, LIGHT_DATA
from bpe import BPETokenizer
from dataset import create_dataloader_v1
from model import GPTModel
from train import train_model_simple, calc_loss_loader

corpus = Path("data/nsmc_lm_train.txt").read_text(encoding="utf-8")[:LIGHT_DATA["chars"]]
val_text = Path("data/nsmc_lm_val.txt").read_text(encoding="utf-8")[:LIGHT_DATA["chars"] // 10]
tok = BPETokenizer(vocab_size=LIGHT_DATA["vocab_size"]).load(LIGHT_DATA["vocab_path"])
ctx, B = LIGHT_CONFIG["context_length"], LIGHT_TRAIN["batch_size"]
res = []
for seed in [42, 0]:
    for H in [1, 2, 4, 8]:
        set_seed(seed)
        tr = create_dataloader_v1(corpus, tok, batch_size=B, max_length=ctx, stride=ctx, drop_last=True, shuffle=True)
        va = create_dataloader_v1(val_text, tok, batch_size=B, max_length=ctx, stride=ctx, drop_last=False, shuffle=False)
        set_seed(seed)
        m = GPTModel(dict(LIGHT_CONFIG, n_heads=H))
        opt = torch.optim.AdamW(m.parameters(), lr=LIGHT_TRAIN["learning_rate"], weight_decay=LIGHT_TRAIN["weight_decay"])
        t0 = time.time()
        tl, vl, seen = train_model_simple(m, tr, va, opt, "cpu", num_epochs=LIGHT_TRAIN["num_epochs"],
                                          eval_freq=LIGHT_TRAIN["eval_freq"], eval_iter=LIGHT_TRAIN["eval_iter"],
                                          start_context="이 영화는", tokenizer=tok, grad_clip=LIGHT_TRAIN["grad_clip"])
        m.eval()
        with torch.no_grad():
            v = calc_loss_loader(va, m, "cpu")
        res.append(dict(seed=seed, H=H, D=LIGHT_CONFIG["emb_dim"] // H, val=v, sec=time.time() - t0,
                        params=sum(p.numel() for p in m.parameters())))
        print(f"### seed {seed} H={H} D={res[-1]['D']} | 전체 val loss {v:.4f} | {res[-1]['sec']:.0f}초 | parameter {res[-1]['params']:,}", flush=True)
json.dump(res, open(Path(sys.argv[1]) / "heads_train.json", "w"), indent=1)
