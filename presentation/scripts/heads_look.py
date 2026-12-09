# 실험 1(head별 attention 보기·패턴 측정) + 실험 2(head 하나씩 끄기). gpt-lab-v2 폴더에서 실행.
import sys, json, torch
from pathlib import Path
sys.path.insert(0, "src")
from model import GPTModel
import configs
NAME, CKPT = sys.argv[2], sys.argv[3]  # 예: light data/light_ckpt.pth
CFG, DATA = getattr(configs, NAME.upper() + '_CONFIG'), getattr(configs, NAME.upper() + '_DATA')
from bpe import BPETokenizer
from dataset import create_dataloader_v1
from train import load_checkpoint, calc_loss_loader

OUT = Path(sys.argv[1])
tok = BPETokenizer(vocab_size=DATA["vocab_size"]).load(DATA["vocab_path"])
m = GPTModel(CFG); load_checkpoint(m, None, CKPT, "cpu"); m.eval()
L, H = CFG["n_layers"], CFG["n_heads"]
D = CFG["emb_dim"] // H
ctx = CFG["context_length"]
val_text = Path("data/nsmc_lm_val.txt").read_text(encoding="utf-8")[:10_000]
va = create_dataloader_v1(val_text, tok, batch_size=8, max_length=ctx, stride=ctx,
                          drop_last=False, shuffle=False)

# 블록마다 attention weight를 꺼내도록 forward를 감쌈
weights = {}
for b, blk in enumerate(m.trf_blocks):
    f = blk.att.forward
    def wrapped(x, causal_mask=True, return_attention_weights=False, _f=f, _b=b):
        c, w = _f(x, causal_mask=causal_mask, return_attention_weights=True)
        weights[_b] = w.detach()
        return (c, w) if return_attention_weights else c
    blk.att.forward = wrapped

# ---- 실험 1-a: 예문 하나의 attention 행렬
text = "이 영화는 정말 재미있고 배우들 연기도 좋았다"
ids = tok.encode(text)
labels = [tok.decode([i]).replace("\n", "\\n") for i in ids]
with torch.no_grad():
    m(torch.tensor([ids]))
example = {"labels": labels, "w": [[weights[b][0, h].tolist() for h in range(H)] for b in range(L)]}

# ---- 실험 1-b: val 전체에서 head별 패턴 (위치 1 이상만)
stats = {k: torch.zeros(L, H) for k in ["self", "prev", "first", "dist", "entropy"]}
pair_sim = torch.zeros(L, H, H); n = 0
with torch.no_grad():
    for x, _ in va:
        m(x)
        T = x.shape[1]; i = torch.arange(T)
        for b in range(L):
            w = weights[b][:, :, 1:, :]                      # (B, H, T-1, T)
            rows = i[1:]
            stats["self"][b] += w[:, :, torch.arange(T - 1), rows].mean((0, 2))
            stats["prev"][b] += w[:, :, torch.arange(T - 1), rows - 1].mean((0, 2))
            stats["first"][b] += w[:, :, :, 0].mean((0, 2))
            stats["dist"][b] += (w * (rows.view(-1, 1) - i.view(1, -1)).clamp(min=0)).sum(-1).mean((0, 2))
            stats["entropy"][b] += -(w * (w + 1e-9).log()).sum(-1).mean((0, 2))
            v = w.permute(1, 0, 2, 3).reshape(H, -1)          # head끼리 attention 분포가 얼마나 비슷한가 (cosine)
            v = v / v.norm(dim=1, keepdim=True)
            pair_sim[b] += v @ v.T
        n += 1
stats = {k: (v / n).tolist() for k, v in stats.items()}
pair_sim = (pair_sim / n).tolist()

# ---- 실험 2: head 하나씩 끄기 (out_proj에 들어가기 전, 그 head의 D칸을 0으로)
def val_loss():
    with torch.no_grad():
        return calc_loss_loader(va, m, "cpu")
base = val_loss()
abl = []
for b, blk in enumerate(m.trf_blocks):
    for h in range(H):
        hook = blk.att.out_proj.register_forward_pre_hook(
            lambda mod, inp, h=h: (inp[0].index_fill(-1, torch.arange(h * D, (h + 1) * D), 0.0),))
        abl.append(dict(block=b, head=h, loss=val_loss()))
        hook.remove()
    hook = blk.att.out_proj.register_forward_pre_hook(lambda mod, inp: (torch.zeros_like(inp[0]),))
    abl.append(dict(block=b, head="all", loss=val_loss()))
    hook.remove()

print(f"기준 val loss {base:.4f}")
for r in abl:
    print(f"block {r['block']} head {r['head']}: {r['loss']:.4f} (Δ {r['loss'] - base:+.4f})")
for b in range(L):
    for h in range(H):
        print(f"block {b} head {h}: 자기 {stats['self'][b][h]:.2f} 바로앞 {stats['prev'][b][h]:.2f} "
              f"첫token {stats['first'][b][h]:.2f} 평균거리 {stats['dist'][b][h]:.1f} 엔트로피 {stats['entropy'][b][h]:.2f}")
    print(f"block {b} head끼리 cosine:", [[round(v, 2) for v in r] for r in pair_sim[b]])
json.dump(dict(example=example, stats=stats, pair_sim=pair_sim, base=base, abl=abl),
          open(OUT / f"heads_look_{NAME}.json", "w", encoding="utf-8"), ensure_ascii=False)
