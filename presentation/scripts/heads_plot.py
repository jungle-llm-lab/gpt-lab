# heads_look_light.json, heads_train.json → gpt-lab-v2/data/heads_*.png. gpt-lab-v2 폴더에서 실행.
import sys, json, math
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

S = Path(sys.argv[1])
look = json.load(open(S / "heads_look_light.json", encoding="utf-8"))
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORANGE, INK2 = "#257de0", "#f47230", "#6b6b6b"

# 균등 분포(앞 token들을 똑같이 보는 경우) 기준값: 위치 i=1..63에서 볼 수 있는 칸은 i+1개
pos = range(1, 64)
uni_entropy = sum(math.log(i + 1) for i in pos) / 63
uni_dist = sum(i / 2 for i in pos) / 63
print(f"균등 기준: 엔트로피 {uni_entropy:.2f}, 평균 거리 {uni_dist:.1f}, 자기 자신 {sum(1/(i+1) for i in pos)/63:.3f}")

# ---- 그림 1: 예문의 head별 attention
ex = look["example"]; lab = ex["labels"]; L, H = len(ex["w"]), len(ex["w"][0])
fig, axes = plt.subplots(L, H, figsize=(3.1 * H, 3.0 * L))
for b in range(L):
    for h in range(H):
        ax = axes[b][h]
        ax.imshow(ex["w"][b][h], cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(lab)), lab, rotation=90, fontsize=7); ax.set_yticks(range(len(lab)), lab, fontsize=7)
        ax.set_title(f"block {b} · head {h}", fontsize=9)
        for s in ax.spines.values(): s.set_visible(False)
fig.suptitle("예문의 head별 attention (행 = 보는 token, 열 = 보이는 token, 진할수록 많이 봄)", fontsize=11)
fig.tight_layout(); fig.savefig("data/heads_attention.png", dpi=150)

# ---- 그림 2: head 하나씩 끄기 + 균등 분포와 비교
abl, base = look["abl"], look["base"]
names = [f"b{r['block']}·h{r['head']}" if r["head"] != "all" else f"b{r['block']} 전체" for r in abl]
fig, (a, c) = plt.subplots(1, 2, figsize=(11.5, 4.2))
a.bar(range(len(abl)), [r["loss"] - base for r in abl], color=[BLUE if r["head"] != "all" else ORANGE for r in abl], width=0.65)
for i, r in enumerate(abl):
    a.text(i, r["loss"] - base, f"+{r['loss'] - base:.3f}", ha="center", va="bottom", fontsize=7, color="#333333")
a.set_xticks(range(len(abl)), names, fontsize=8)
a.set(ylabel="val loss 증가량", title=f"head를 끄면 val loss가 얼마나 오르나 (기준 {base:.3f})")
a.grid(axis="y", color="#e6e6e6"); a.set_axisbelow(True)
a.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=ORANGE)],
         labels=["head 하나 끄기", "그 블록의 attention 전체 끄기"], frameon=False, fontsize=8)
ent = [look["stats"]["entropy"][b][h] for b in range(L) for h in range(H)]
c.bar(range(L * H), ent, color=BLUE, width=0.65, label="측정한 엔트로피")
c.axhline(uni_entropy, color=INK2, ls="--", lw=1.2, label=f"앞 token을 똑같이 볼 때 {uni_entropy:.2f}")
c.set_xticks(range(L * H), [f"b{b}·h{h}" for b in range(L) for h in range(H)], fontsize=8)
c.set(ylim=(0, 3.6), ylabel="attention 엔트로피 (클수록 고르게 퍼짐)", title="head들은 얼마나 고르게 보나 (val 평균)")
c.grid(axis="y", color="#e6e6e6"); c.set_axisbelow(True); c.legend(frameon=False, fontsize=8, loc="lower right")
fig.tight_layout(); fig.savefig("data/heads_ablation.png", dpi=150)

# ---- 그림 3: n_heads 통제 실험
tr = json.load(open(S / "heads_train.json"))
Hs = sorted({r["H"] for r in tr})
fig, a = plt.subplots(figsize=(6, 4))
for r in tr:
    a.plot(Hs.index(r["H"]), r["val"], "o", color=BLUE, ms=7, alpha=0.55)
mean = [sum(r["val"] for r in tr if r["H"] == h) / sum(1 for r in tr if r["H"] == h) for h in Hs]
a.plot(range(len(Hs)), mean, "-", color=BLUE, lw=2, label="seed 평균")
for i, v in enumerate(mean):
    a.text(i + 0.08, v, f"{v:.3f}", fontsize=8, va="center", color="#333333")
a.set_xticks(range(len(Hs)), [f"H={h}\n(D={128 // h})" for h in Hs])
a.set(ylabel="전체 val loss", title="n_heads만 바꾼 Light 학습 (C=128, 점 = seed 하나)")
a.grid(axis="y", color="#e6e6e6"); a.set_axisbelow(True); a.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig("data/heads_count.png", dpi=150)
print("저장: data/heads_attention.png, heads_ablation.png, heads_count.png")
