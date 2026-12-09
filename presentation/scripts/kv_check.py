# KV cache가 성립하는 조건 확인: token을 하나 붙여도 앞 위치의 K·V가 그대로인가 (Light checkpoint).
# 실행: gpt-lab-v2 폴더에서 python presentation/scripts/kv_check.py
import sys, torch
sys.path.insert(0, "src")
from model import GPTModel
from configs import LIGHT_CONFIG, LIGHT_DATA
from bpe import BPETokenizer
from train import load_checkpoint

tok = BPETokenizer(vocab_size=LIGHT_DATA["vocab_size"]).load(LIGHT_DATA["vocab_path"])
m = GPTModel(LIGHT_CONFIG); load_checkpoint(m, None, "data/light_ckpt.pth", "cpu"); m.eval()
KV = {}
for b, blk in enumerate(m.trf_blocks):
    blk.att.W_key.register_forward_hook(lambda mod, i, o, b=b: KV.__setitem__(("K", b), o))
    blk.att.W_value.register_forward_hook(lambda mod, i, o, b=b: KV.__setitem__(("V", b), o))

ids = torch.tensor([tok.encode("이 영화는 정말 재미있고")])
T = ids.shape[1]
with torch.no_grad():
    m(ids[:, :T - 1]); short = dict(KV)   # token T-1개
    m(ids); long = dict(KV)               # 하나 붙인 뒤
    m(ids[:, 1:]); shifted = dict(KV)     # 맨 앞을 잘라 위치가 한 칸씩 당겨짐
for k in short:
    same = torch.allclose(short[k], long[k][:, :T - 1], atol=1e-6)
    print(f"{k[0]} block {k[1]}: token을 붙여도 앞 {T - 1}개 위치 같음 = {same}")
    assert same
shift_same = torch.allclose(long[("K", 0)][:, 1:], shifted[("K", 0)], atol=1e-6)
print("앞을 잘라 위치가 당겨지면 block 0 K 같음 =", shift_same)
assert not shift_same
