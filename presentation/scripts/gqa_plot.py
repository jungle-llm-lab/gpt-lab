# gqa_convert.py 결과 → presentation/img/gqa.png
# 실행: 저장소 루트에서 python presentation/scripts/gqa_plot.py <gqa json 경로>
import sys, json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

r = json.load(open(sys.argv[1]))
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False})
ORANGE, INK, INK2, GRID = "#f47230", "#222222", "#6b6b6b", "#e6e6e6"
base = r[0]["before"]; ref = r[0]["after"]  # G=6: 합치지 않고 같은 만큼 추가 학습만 한 대조군
fig, ax = plt.subplots(figsize=(9, 5))
ax.axhline(base, color=INK2, ls="--", lw=1)
# 점과 숫자가 없는 1번과 2번 사이에 둬서 글자가 겹치지 않게 함
ax.text(1.5, base + 0.0005, f"원래 모델 {base:.3f}", va="bottom", ha="center", fontsize=8.5, color=INK2)
for i, x in enumerate(r):
    if x["G"] != 6:
        ax.annotate("", xy=(i, x["after"]), xytext=(i, x["merged"]),
                    arrowprops=dict(arrowstyle="->", color=INK2, lw=1.2))
        ax.plot(i, x["merged"], "o", ms=10, mfc="white", mec=ORANGE, mew=2, zorder=3,
                label="K·V를 합친 직후" if i == 1 else None)
        ax.text(i + 0.1, x["merged"], f"{x['merged']:.3f}", va="center", fontsize=8.5, color=INK2)
    ax.plot(i, x["after"], "o", ms=10, color=ORANGE, mec="white", mew=1.5, zorder=4,
            label="추가 학습 1 epoch 후" if i == 0 else None)
    tail = "대조군" if x["G"] == 6 else f"{x['after'] - ref:+.3f}"
    ax.text(i + 0.1, x["after"], f"{x['after']:.3f}  ({tail})", va="center", fontsize=9,
            color=INK, fontweight="bold")
names = {6: "6 (MHA, 지금 모델)", 3: "3", 2: "2", 1: "1 (MQA)"}
ax.set_xticks(range(len(r)), [f"K·V head {names[x['G']]}\nKV cache {x['cache_kb']:.0f}KB ({x['G'] / 6:.0%})" for x in r])
ax.set_xlim(-0.4, len(r) - 0.3)
ax.set_ylabel("val loss (낮을수록 좋음)")
ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=9, loc="upper left")
ax.set_title("Basic의 K·V를 head끼리 나눠 쓰게 바꾸면 (괄호 = 합치지 않은 모델과의 차이)", fontsize=11)
fig.tight_layout(); fig.savefig("presentation/img/gqa.png", dpi=150)
print("저장: presentation/img/gqa.png")
