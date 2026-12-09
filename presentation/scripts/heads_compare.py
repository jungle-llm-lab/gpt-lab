# Light vs Basic(20 epoch) head 측정 비교 → gpt-lab-v2/data/heads_compare.png, heads_attention_basic.png
import sys, json, math
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

S = Path(sys.argv[1])
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORANGE, INK2 = "#257de0", "#f47230", "#6b6b6b"
runs = {"Light (2층·4head)": ("light", 64), "Basic (4층·6head)": ("basic", 128)}
data = {k: json.load(open(S / f"heads_look_{n}.json", encoding="utf-8")) for k, (n, _) in runs.items()}

def uniform_entropy(T):  # 앞 token을 모두 똑같이 볼 때 (위치 1..T-1 평균)
    return sum(math.log(i + 1) for i in range(1, T)) / (T - 1)

fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
x0 = 0
for (label, (n, T)), color in zip(runs.items(), [BLUE, ORANGE]):
    d = data[label]; base = d["base"]
    one = [r for r in d["abl"] if r["head"] != "all"]
    allb = [r for r in d["abl"] if r["head"] == "all"]
    xs = range(x0, x0 + len(one))
    axes[0].bar(xs, [100 * (r["loss"] - base) / base for r in one], color=color, width=0.7, label=label)
    axes[1].bar(range(x0, x0 + len(allb)), [100 * (r["loss"] - base) / base for r in allb], color=color, width=0.7, label=label)
    for i, r in zip(range(x0, x0 + len(allb)), allb):
        axes[1].text(i, 100 * (r["loss"] - base) / base, f"{100 * (r['loss'] - base) / base:.1f}%", ha="center", va="bottom", fontsize=8)
    L, H = len(d["pair_sim"]), len(d["pair_sim"][0])
    ent = [d["stats"]["entropy"][b][h] / uniform_entropy(T) for b in range(L) for h in range(H)]
    axes[2].bar(range(x0, x0 + len(ent)), ent, color=color, width=0.7, label=label)
    x0 += max(len(one), len(ent)) + 2
axes[0].set(ylabel="val loss 증가율 (%)", title="head 하나를 끄면 val loss가 몇 % 오르나")
axes[1].set(ylabel="val loss 증가율 (%)", title="블록의 attention 전체를 끄면")
axes[1].set_xticks([])
axes[2].axhline(1, color=INK2, ls="--", lw=1.2, label="앞 token을 똑같이 볼 때 = 1")
axes[2].set(ylim=(0, 1.35), ylabel="엔트로피 ÷ 균등 분포 엔트로피", title="head가 얼마나 고르게 퍼져 보나 (작을수록 집중)")
for a in axes:
    a.grid(axis="y", color="#e6e6e6"); a.set_axisbelow(True); a.legend(frameon=False, fontsize=8)
    if a is not axes[1]: a.set_xticks([])
axes[0].set_xlabel("막대 하나 = head 하나 (block 순서대로)"); axes[2].set_xlabel("막대 하나 = head 하나 (block 순서대로)")
fig.tight_layout(); fig.savefig("data/heads_compare.png", dpi=150)

# Basic 예문 attention (block 0과 마지막 block)
ex = data["Basic (4층·6head)"]["example"]; lab = ex["labels"]; L, H = len(ex["w"]), len(ex["w"][0])
fig, axes = plt.subplots(2, H, figsize=(2.7 * H, 5.8))
for r, b in enumerate([0, L - 1]):
    for h in range(H):
        ax = axes[r][h]
        ax.imshow(ex["w"][b][h], cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(lab)), lab, rotation=90, fontsize=6); ax.set_yticks(range(len(lab)), lab, fontsize=6)
        ax.set_title(f"block {b} · head {h}", fontsize=9)
        for s in ax.spines.values(): s.set_visible(False)
fig.suptitle("Basic 20 epoch: 예문의 head별 attention (위: 첫 블록, 아래: 마지막 블록)", fontsize=11)
fig.tight_layout(); fig.savefig("data/heads_attention_basic.png", dpi=150)

for label, d in data.items():
    L = len(d["pair_sim"]); H = len(d["pair_sim"][0])
    cos = [sum(d["pair_sim"][b][i][j] for i in range(H) for j in range(H) if i != j) / (H * (H - 1)) for b in range(L)]
    print(label, "| 기준", round(d["base"], 3), "| block별 head끼리 평균 cosine", [round(c, 2) for c in cos])
print("저장: data/heads_compare.png, data/heads_attention_basic.png")
