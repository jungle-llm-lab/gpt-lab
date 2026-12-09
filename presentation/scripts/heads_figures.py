# 발표용 그림 2장: Light vs Basic 나란히 비교, cosine 유사도 설명.
# 실행: gpt-lab-v2 폴더에서 python presentation/scripts/heads_figures.py <heads_look_*.json이 있는 폴더>
import sys, json
from pathlib import Path
import torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

S = Path(sys.argv[1]); OUT = Path("presentation/img")
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#222222", "#6b6b6b", "#e6e6e6"
M = {"light": dict(title="Light (2층 · 4 head, 덜 학습)", color=BLUE),
     "basic": dict(title="Basic (4층 · 6 head, 더 학습)", color=ORANGE)}
D = {n: json.load(open(S / f"heads_look_{n}.json", encoding="utf-8")) for n in M}

def mean_cos(d):
    s = torch.tensor(d["pair_sim"]); H = s.shape[-1]
    return float((s.sum((1, 2)) - H).sum() / (s.shape[0] * H * (H - 1)))

# ---------------- 그림 1: Light | Basic 나란히 ----------------
fig = plt.figure(figsize=(14, 8.6))
outer = fig.add_gridspec(2, 2, height_ratios=[1.05, 1], hspace=0.42, wspace=0.12)
NOISE = 0.04  # %: head를 꺼서 loss가 내려간 경우(-0.002/5.46)로 본 잡음 크기
for col, n in enumerate(M):
    d, c = D[n], M[n]["color"]; base = d["base"]
    one = [r for r in d["abl"] if r["head"] != "all"]
    allb = {r["block"]: 100 * (r["loss"] - base) / base for r in d["abl"] if r["head"] == "all"}
    L = len(allb); H = len(one) // L
    pct = [100 * (r["loss"] - base) / base for r in one]
    xs = [r["block"] * (H + 1) + r["head"] for r in one]
    top = max(range(len(pct)), key=pct.__getitem__)

    ax = fig.add_subplot(outer[0, col])
    ax.axhspan(-NOISE, NOISE, color="#f0f0f0", zorder=0)
    ax.text(-0.6, 0.308, "회색 띠 = 잡음 범위 (±0.04%)", fontsize=8, color=INK2, va="top", ha="left")
    ax.bar(xs, pct, color=[INK if i == top else c for i in range(len(pct))], width=0.75, zorder=2)
    ax.annotate(f"가장 중요한 head\nblock {one[top]['block']} · head {one[top]['head']}: +{pct[top]:.2f}%",
                xy=(xs[top], pct[top]), xytext=(xs[top] + (0.8 if col == 0 else -0.8), 0.16), fontsize=9, color=INK,
                arrowprops=dict(arrowstyle="->", color=INK, lw=1), ha="left" if col == 0 else "right")
    for b in range(L):
        mid = b * (H + 1) + (H - 1) / 2
        ax.text(mid, -0.075, f"block {b}", ha="center", fontsize=9, color=INK2)
        ax.text(mid, 0.255, f"블록 전체 끄면\n{allb[b]:+.2f}%", ha="center", fontsize=8,
                color=INK if allb[b] == max(allb.values()) else INK2,
                fontweight="bold" if allb[b] == max(allb.values()) else "normal")
    ax.set(ylim=(-0.09, 0.31), xticks=[], title=M[n]["title"])
    ax.set_ylabel("head 하나를 끄면 val loss 증가 (%)" if col == 0 else "")
    ax.grid(axis="y", color=GRID, zorder=0); ax.spines["bottom"].set_visible(False)
    ax.axhline(0, color=INK2, lw=0.8)

    # 아래: 마지막 블록의 head별 attention (같은 예문)
    ex = d["example"]; lab = [t.strip() for t in ex["labels"]]; b = len(ex["w"]) - 1
    inner = outer[1, col].subgridspec(2, 3) if H == 6 else outer[1, col].subgridspec(2, 2)
    imp = [r for r in one if r["block"] == b]
    best_h = max(imp, key=lambda r: r["loss"])["head"]
    for h in range(H):
        a = fig.add_subplot(inner[h // (H // 2), h % (H // 2)])
        a.imshow(ex["w"][b][h], cmap="Blues" if n == "light" else "Oranges", vmin=0, vmax=1)
        a.set_xticks(range(len(lab)), lab if h // (H // 2) == 1 else [], rotation=90, fontsize=6)
        a.set_yticks(range(len(lab)), lab if h % (H // 2) == 0 else [], fontsize=6)
        a.set_title(f"head {h}" + ("  ← 가장 중요" if h == best_h else ""), fontsize=8,
                    fontweight="bold" if h == best_h else "normal")
        for s in a.spines.values(): s.set_visible(h == best_h); s.set_color(INK); s.set_linewidth(2)
    fig.text(0.29 if col == 0 else 0.71, 0.455, f"마지막 블록(block {b})의 attention · 행 = 보는 token, 열 = 보이는 token",
             ha="center", fontsize=9, color=INK2)
fig.suptitle("head를 하나씩 꺼 보면: Light는 모두 잡음 근처, Basic은 마지막 블록에서 중요한 head가 갈린다", fontsize=13, y=0.98)
fig.savefig(OUT / "heads_side_by_side.png", dpi=150, bbox_inches="tight")

# ---------------- 그림 2: cosine 유사도를 직관적으로 ----------------
ex = D["basic"]["example"]; lab = [t.strip() for t in ex["labels"]]; w = torch.tensor(ex["w"])[3, :, -1]  # 마지막 블록, 마지막 token '다'의 행
def cos(i, j): return float(w[i] @ w[j] / w[i].norm() / w[j].norm())
fig = plt.figure(figsize=(13, 7.2))
g = fig.add_gridspec(2, 2, height_ratios=[1.25, 0.65], hspace=0.55, wspace=0.18)
for col, (i, j, head) in enumerate([(1, 3, "같은 곳을 본다"), (1, 5, "다른 곳을 본다")]):
    ax = fig.add_subplot(g[0, col]); x = torch.arange(len(lab)).float()
    ax.bar(x - 0.2, w[i], 0.38, color=ORANGE, label=f"head {i}")
    ax.bar(x + 0.2, w[j], 0.38, color="#8a5cc8", label=f"head {j}")
    ax.set_xticks(range(len(lab)), lab, fontsize=9)
    ax.set(ylim=(0, 1), ylabel="'다'가 각 token을 보는 비율" if col == 0 else "",
           title=f"{head}  →  유사도 {cos(i, j):.2f}")
    ax.title.set_fontweight("bold"); ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    k = int(torch.argmax(w[i] * w[j])) if col == 0 else None
    if col == 0:
        ax.annotate("둘 다 '재미있'에 몰림", xy=(k, float(max(w[i][k], w[j][k]))), xytext=(k + 1.6, 0.62),
                    arrowprops=dict(arrowstyle="->", color=INK), fontsize=9)
    else:
        ax.annotate(f"head {i}: '{lab[int(w[i].argmax())]}'", xy=(int(w[i].argmax()) - 0.2, float(w[i].max())),
                    xytext=(0.0, 0.9), arrowprops=dict(arrowstyle="->", color=INK), fontsize=9)
        ax.annotate(f"head {j}: '{lab[int(w[j].argmax())]}'", xy=(int(w[j].argmax()) + 0.2, float(w[j].max())),
                    xytext=(int(w[j].argmax()) + 1.0, 0.55), arrowprops=dict(arrowstyle="->", color=INK), fontsize=9)
fig.text(0.5, 0.39, "유사도 = 두 head가 같은 token에 비율을 얼마나 함께 주는가   (1 = 완전히 같은 곳, 0 = 겹치는 곳이 없음)",
         ha="center", fontsize=10.5, color=INK)

ax = fig.add_subplot(g[1, :])
ax.plot([0, 1], [0, 0], color=INK2, lw=2)
for v in [0, 0.25, 0.5, 0.75, 1]:
    ax.plot([v, v], [-0.08, 0.08], color=INK2, lw=1); ax.text(v, -0.28, f"{v:g}", ha="center", fontsize=9, color=INK2)
ax.text(0, 0.35, "다른 곳을 봄", ha="left", fontsize=9, color=INK2); ax.text(1, 0.35, "같은 곳을 봄", ha="right", fontsize=9, color=INK2)
for n, dy in [("light", 0.55), ("basic", 0.55)]:
    v = mean_cos(D[n]); c = M[n]["color"]
    ax.plot(v, 0, "o", ms=14, color=c, markeredgecolor="white", markeredgewidth=2, zorder=3)
    ax.text(v, dy, f"{M[n]['title'].split(' (')[0]}  {v:.2f}", ha="center", fontsize=11, color=c, fontweight="bold")
ax.set(xlim=(-0.05, 1.05), ylim=(-0.4, 0.8)); ax.axis("off")
ax.set_title("모든 head 쌍의 평균 유사도 (val 글 전체)", fontsize=10, color=INK, loc="left")
fig.suptitle("head끼리 '같은 곳을 보는지'를 어떻게 재나  ·  예: Basic 마지막 블록, 마지막 token '다'", fontsize=13, y=0.99)
fig.savefig(OUT / "cosine_explained.png", dpi=150, bbox_inches="tight")
print("저장:", OUT / "heads_side_by_side.png", OUT / "cosine_explained.png",
      "| 평균 유사도", {n: round(mean_cos(D[n]), 2) for n in M})
