# head 측정: ① head 끄기 (bootstrap 95% 구간), ② head끼리 같은 곳을 보는 정도, 엔트로피, ③ 예문 attention.
# 평가 글은 학습·checkpoint 선택에 쓰지 않은 감성 분류 test 리뷰 앞 10만 자다.
# 실행: 저장소 루트에서  python presentation/scripts/heads_look.py <out 폴더> <light|basic> <checkpoint 경로 | untrained>
import sys, json, torch
from pathlib import Path
sys.path.insert(0, "src")
import configs
from utils import set_seed
from model import GPTModel
from bpe import BPETokenizer
from dataset import create_dataloader_v1
from train import load_checkpoint, calc_loss_batch
from finetune import load_sentiment_jsonl

OUT, NAME, CKPT = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
CFG, DATA = getattr(configs, NAME.upper() + "_CONFIG"), getattr(configs, NAME.upper() + "_DATA")
L, H = CFG["n_layers"], CFG["n_heads"]; D = CFG["emb_dim"] // H; ctx = CFG["context_length"]
tok = BPETokenizer(vocab_size=DATA["vocab_size"]).load(DATA["vocab_path"])
set_seed(42)
m = GPTModel(CFG)
if CKPT != "untrained":
    load_checkpoint(m, None, CKPT, "cpu")
m.eval()
text = "\n".join(r["text"] for r in load_sentiment_jsonl("data/nsmc_sentiment_test.jsonl"))[:100_000]
loader = create_dataloader_v1(text, tok, batch_size=8, max_length=ctx, stride=ctx, drop_last=True, shuffle=False)
batches = list(loader)

weights = {}
for b, blk in enumerate(m.trf_blocks):
    f = blk.att.forward
    def wrapped(x, causal_mask=True, return_attention_weights=False, _f=f, _b=b):
        c, w = _f(x, causal_mask=causal_mask, return_attention_weights=True)
        weights[_b] = w.detach()
        return (c, w) if return_attention_weights else c
    blk.att.forward = wrapped

# ---- 예문 attention
ids = tok.encode("이 영화는 정말 재미있고 배우들 연기도 좋았다")
with torch.no_grad():
    m(torch.tensor([ids]))
example = {"labels": [tok.decode([i]) for i in ids], "w": [[weights[b][0, h].tolist() for h in range(H)] for b in range(L)]}

# ---- 같은 곳을 보는 정도: 위치(행)마다 두 head의 attention 비율 cosine → 모든 행 평균. 엔트로피는 행마다 ln(볼 수 있는 칸 수)로 나눔
sim = torch.zeros(L, H, H); ent = torch.zeros(L, H); n = 0
with torch.no_grad():
    for x, _ in batches:
        m(x)
        T = x.shape[1]; rows = torch.arange(1, T)            # 0번 행은 자기 자신만 볼 수 있어 모든 head가 같으므로 뺌
        for b in range(L):
            w = weights[b][:, :, 1:, :]                         # (B, H, T-1, T)
            u = w / w.norm(dim=-1, keepdim=True)
            sim[b] += torch.einsum("bitk,bjtk->ijbt", u, u).mean((2, 3))
            e = -(w * (w + 1e-12).log()).sum(-1) / (rows + 1).log()   # 1 = 앞을 모두 똑같이 봄, 0 = 한 칸만 봄
            ent[b] += e.mean((0, 2))
        n += 1
sim, ent = sim / n, ent / n
pair_mean = [float((sim[b].sum() - H) / (H * (H - 1))) for b in range(L)]

# ---- head 끄기: batch별 loss를 저장해 bootstrap 95% 구간 (같은 batch끼리 짝지어 비교)
def batch_losses():
    with torch.no_grad():
        return torch.tensor([float(calc_loss_batch(x, y, m, "cpu")) for x, y in batches])

def zero_heads(blocks, heads):
    hooks = []
    for b in blocks:
        cols = torch.cat([torch.arange(h * D, (h + 1) * D) for h in heads])
        hooks.append(m.trf_blocks[b].att.out_proj.register_forward_pre_hook(
            lambda mod, inp, cols=cols: (inp[0].index_fill(-1, cols, 0.0),)))
    return hooks

base = batch_losses()
g = torch.Generator().manual_seed(0)
idx = torch.randint(0, len(base), (2000, len(base)), generator=g)
def summarize(lb):
    d = 100 * (lb - base) / base.mean()                    # batch별 증가율(%)
    boot = d[idx].mean(1)
    return dict(pct=float(d.mean()), lo=float(boot.quantile(0.025)), hi=float(boot.quantile(0.975)))

abl = []
for b in range(L):
    for h in list(range(H)) + ["all"]:
        hooks = zero_heads([b], range(H) if h == "all" else [h])
        abl.append(dict(block=b, head=h, **summarize(batch_losses())))
        for k in hooks: k.remove()
hooks = zero_heads(range(L), range(H))
all_off = summarize(batch_losses())
for k in hooks: k.remove()

print(f"[{NAME} {CKPT}] 평가 batch {len(base)}개, 기준 loss {base.mean():.4f}")
print(f"  attention 전부 끄기: {all_off['pct']:+.2f}% [{all_off['lo']:+.2f}, {all_off['hi']:+.2f}]")
for r in abl:
    print(f"  block {r['block']} head {r['head']}: {r['pct']:+.3f}% [{r['lo']:+.3f}, {r['hi']:+.3f}]")
print("  block별 head끼리 평균 유사도", [round(v, 3) for v in pair_mean], "| 전체", round(sum(pair_mean) / L, 3))
print("  block별 평균 엔트로피(0~1)", [round(float(ent[b].mean()), 3) for b in range(L)])
tag = NAME + ("_untrained" if CKPT == "untrained" else "")
json.dump(dict(example=example, base=float(base.mean()), n_batches=len(base), abl=abl, all_off=all_off,
               pair_sim=sim.tolist(), pair_mean=pair_mean, entropy=ent.tolist()),
          open(OUT / f"heads_look_{tag}.json", "w", encoding="utf-8"), ensure_ascii=False)
