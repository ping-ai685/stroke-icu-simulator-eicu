"""
第五篇图 5：第三部分学习曲线。只读 results/part3_curves.csv（汇总数，无病人行），风格与 29_figures.py 相同。
横轴为每折平均加入的 eICU 训练病人数；组 2a（按医院整院加入）实线，组 2b（各医院内按比例抽病人）虚线，
组 2b 的 100% 与组 2a 的 100% 是同一训练集，所以虚线终点接到 2a_100。组 3（主要为 eICU）单独画一个空心菱形。
组 1 与敏感性分析 S-a、S-b 不画（见表 6 与补充表 S18）。描述性图，不画置信区间（学习曲线为描述性，方案 v1.0）。
输出：outputs/figures/fig5_learning_curves.{pdf,png}
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
OUT = HERE / "outputs" / "figures"

BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "legend.frameon": False, "figure.dpi": 150, "savefig.dpi": 300})

d = pd.read_csv(RES / "part3_curves.csv", encoding="utf-8-sig").set_index(["point", "model"])
MODELS = [("sim", "Simulator", BLUE, "o"), ("gbm", "GBM", ORANGE, "s")]
G2A = ["R0", "G2a_25", "G2a_50", "G2a_75", "G2a_100"]
G2B = ["R0", "G2b_25", "G2b_50", "G2b_75", "G2a_100"]
METRICS = [("brier24", "Brier score, 24-hour live exit\n(lower is better)"),
           ("slope24", "Calibration slope, 24 hours\n(1 = ideal)"),
           ("C24", "C statistic, 24 hours\n(higher is better)")]


def x(p):
    return d.loc[(p, "sim"), "eicu_patients_mean"]


fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.7))
fig.subplots_adjust(wspace=0.5, bottom=0.3)
for ax, (col, lab), letter in zip(axs, METRICS, "abc"):
    for m, nm, c, mk in MODELS:
        ax.plot([x(p) for p in G2A], [d.loc[(p, m), col] for p in G2A], "-" + mk, color=c, lw=1.6, ms=3.8)
        ax.plot([x(p) for p in G2B], [d.loc[(p, m), col] for p in G2B], "--", color=c, lw=1.0, alpha=0.8)
        ax.plot([x(p) for p in G2B[1:4]], [d.loc[(p, m), col] for p in G2B[1:4]], mk, color=c, ms=3.8,
                mfc="white", mew=1)
        ax.plot(x("G3") + 120, d.loc[("G3", m), col], "D", color=c, ms=4.5, mfc="white", mew=1.2)
    if col == "slope24":
        ax.axhline(1, color=INK2, lw=0.8, ls=":")
    ax.set_xticks([x(p) for p in G2A], ["R0", "25%", "50%", "75%", "100%"], fontsize=7)
    ax.set_xlim(-150, 2650)
    ax.set_ylabel(lab, fontsize=7)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.text(-0.3, 1.06, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", color=INK, va="bottom")
fig.text(0.5, 0.15, "Share of eICU training hospitals added (spacing proportional to mean eICU training patients per fold)",
         ha="center", fontsize=7, color=INK)
handles = [Line2D([], [], color=BLUE, lw=1.6, marker="o", ms=3.8, label="Simulator"),
           Line2D([], [], color=ORANGE, lw=1.6, marker="s", ms=3.8, label="GBM"),
           Line2D([], [], color=INK2, lw=1.6, label="Group 2a: whole hospitals added"),
           Line2D([], [], color=INK2, lw=1.0, ls="--", marker="o", mfc="white", ms=3.8,
                  label="Group 2b: patients sampled within all hospitals"),
           Line2D([], [], color=INK2, lw=0, marker="D", mfc="white", ms=4.5, label="Group 3: mainly eICU")]
fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=6.3, handlelength=1.8, columnspacing=1.0,
           bbox_to_anchor=(0.5, -0.02))
fig.savefig(OUT / "fig5_learning_curves.pdf", bbox_inches="tight")
fig.savefig(OUT / "fig5_learning_curves.png", bbox_inches="tight")
print("图 5 已写出到", OUT)
for p in G2A + ["G2b_25", "G2b_50", "G2b_75", "G3"]:
    print(p, *[f"{m}: {d.loc[(p, m), 'brier24']:.4f}/{d.loc[(p, m), 'slope24']:.2f}/{d.loc[(p, m), 'C24']:.3f}"
               for m in ("sim", "gbm")])
