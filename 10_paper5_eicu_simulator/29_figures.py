"""
第五篇稿件图 1–4。只读 results/ 中的汇总结果（不读病人行），风格与第四篇 60_paper_table1_figs.py 相同。
图 3 中各医院只画病人数 ≥ 20 的医院，不标名称、不排名（按估计值排序只为便于阅读，图注说明）。
输出：outputs/figures/fig{1..4}_*.{pdf,png}
"""
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
OUT = HERE / "outputs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID, LIGHT = "#0b0b0b", "#52514e", "#e4e3df", "#b9b7b1"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "legend.frameon": False, "figure.dpi": 150, "savefig.dpi": 300})


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


def panel(ax, letter, x=-0.22):
    ax.text(x, 1.06, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", color=INK, va="bottom")


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


S = pickle.load(open(RES / "primary_summary.pkl", "rb"))
flow = pd.read_csv(HERE / "prelock/固定名单_人群流程.csv")
nflow = dict(zip(flow.step, flow.stays))
hflow = dict(zip(flow.step, flow.hospitals))
cens = S["comparison"]["因 24 小时内删失未进入的病人·时点（按时点）"]
ep = pd.read_csv(RES / "primary_endpoint.csv")
nk = {int(r.k): int(r.n) for r in ep[(ep.model == "A") & (ep.k != "合并")].itertuples()}

# ---------------------------------------------------------------------------
# 图 1：人群与设计
# ---------------------------------------------------------------------------
TINT = {"data": "#f4f3f0", "cond": "#cde2fb", "dec": "#fbd8c9", "ready": "#c6eedf"}
EDGE = {"data": INK2, "cond": BLUE, "dec": ORANGE, "ready": AQUA}
fig = plt.figure(figsize=(7.4, 4.6))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 100)
ax.set_ylim(0, 62)
ax.axis("off")


def box(x, y, w, h, text, kind="data", size=7, align="center", weight="normal"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", facecolor=TINT[kind],
                                edgecolor=EDGE[kind], linewidth=1))
    ax.text(x + (w / 2 if align == "center" else 1.2), y + h / 2, text, ha=align, va="center", fontsize=size,
            color=INK, linespacing=1.35, weight=weight)


def arrow(x1, y1, x2, y2, rad=0.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=9, color=INK2, lw=1,
                                 connectionstyle=f"arc3,rad={rad}"))


ax.text(1, 60, "a", fontsize=11, weight="bold")
ax.text(4, 60, "Population", fontsize=8.5, weight="bold")
box(2, 52, 34, 5.2, f"Frozen eICU stroke cohort (earlier study)\n{nflow['第二篇冻结队列']:,} stays · {int(hflow['第二篇冻结队列'])} hospitals")
arrow(19, 51.7, 19, 46.6)
box(24, 47.6, 16, 3.4, f"Excluded: unspecified\nsubtype (n = {nflow['排除卒中类型不明']:,})", size=6.2)
box(2, 40.8, 34, 5.2, f"Extended population: {nflow['扩展人群：类型明确']:,} patients · {int(hflow['扩展人群：类型明确'])} hospitals\n(simulation from ICU admission only)")
arrow(19, 40.5, 19, 35.4)
box(2, 29.6, 34, 5.2, f"GCS-eligible hospitals: {nflow['GCS 合格医院中类型明确']:,} patients · {int(hflow['GCS 合格医院中类型明确'])} hospitals\n(≥20 patients, GCS in ≥50% of 6-h windows)")
arrow(19, 29.3, 19, 24.2)
box(2, 18.4, 34, 5.2, f"Primary population: {nflow['主分析人群：GCS 合格且在用 infusionDrug，类型明确']:,} patients · {int(hflow['主分析人群：GCS 合格且在用 infusionDrug，类型明确'])} hospitals\n(infusion table used for ≥10% of stays)", "cond", weight="normal")
arrow(19, 18.1, 19, 15.6)
lm = "\n".join(f"  {k:>2} h: {nk[k] + cens[k]:,} in ICU and alive · {cens[k]} censored ≤24 h" for k in [0, 24, 48, 72])
box(2, 2, 34, 13, "Patient-landmarks (24-h window)\n" + lm + f"\n  Evaluated: {sum(nk.values()):,}", size=6.6, align="left")

ax.text(42, 60, "b", fontsize=11, weight="bold")
ax.text(45, 60, "What was validated", fontsize=8.5, weight="bold")
box(43, 47, 25, 9.5, "MIMIC-IV (one centre)\nSimulator built on stays ≤2016\nand frozen; direct models (LR,\nGBM, GRU) frozen; GBM chosen\nas strongest before eICU", size=6.5)
box(73, 47, 25, 9.5, "Rebuild check (before eICU)\nLightGBM byte-identical;\nlogistic / GRU parameters\nidentical; elastic net: frozen\ncoefficients written back", size=6.5)
arrow(68.2, 51.7, 72.8, 51.7)
box(43, 33, 55, 10, "Locked before any eICU outcome\n• Input-mapping table: ICU segments, censoring, readiness criteria, term dictionaries\n"
    "   (clinical review), local clock offset per hospital, weekday averaged over 7 days\n• Statistical analysis plan: one primary endpoint, one primary comparison", "ready", size=6.4, align="left")
arrow(70.5, 46.7, 70.5, 43.4)
box(43, 17, 55, 12.5, "Applied unchanged to eICU (2014–2015)\n• 1,000 simulated paths per patient-landmark (0, 24, 48, 72 h)\n"
    "• Primary: 24-h alive-exit Brier, simulator − GBM,\n   2,000 hospital-cluster bootstrap samples\n• Hospital heterogeneity (random effects), module calibration", "dec", size=6.4, align="left")
arrow(70.5, 32.7, 70.5, 29.9)
box(43, 2, 55, 11.5, "Reported after the unchanged results\n• Sensitivity analyses S1–S13 (mapping rules), Q1–Q3\n• Reduced simulators A–C (rebuilt)\n"
    "• Update: intercept and slope per module, 5 folds by hospital", size=6.4, align="left")
arrow(70.5, 16.7, 70.5, 13.9)
save(fig, "fig1_design")

# ---------------------------------------------------------------------------
# 图 2：24 小时存活离开的校准
# ---------------------------------------------------------------------------
eb = pd.read_csv(RES / "secondary_exit_bias.csv")
eb = eb[eb.h == 24]
fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.5), gridspec_kw={"wspace": 0.45, "width_ratios": [1.35, 0.85, 1.0]})
ax = axs[0]
g = eb[eb.group == "全部"].set_index("k")
ks = ["0", "24", "48", "72", "合并"]
x = np.arange(len(ks))
for off, col, c, lab in [(-0.26, "observed", INK2, "Observed"), (0, "pred_A", BLUE, "Simulator"), (0.26, "pred_GBM", ORANGE, "GBM")]:
    ax.bar(x + off, g.loc[ks, col], 0.25, color=c, label=lab, edgecolor="white", linewidth=0.5)
ax.set_xticks(x, ["0 h", "24 h", "48 h", "72 h", "Pooled"])
ax.set_xlabel("Landmark")
ax.set_ylabel("24-h alive exit, proportion")
ax.set_ylim(0, 0.4)
grid(ax)
ax.legend(fontsize=6.5, loc="upper left", ncol=3, handlelength=1, columnspacing=0.8)
panel(ax, "a", -0.2)
ax = axs[1]
g = eb[eb.k == "合并"].set_index("group")
gs = ["未确认", "已确认"]
x = np.arange(2)
for off, col, c in [(-0.26, "observed", INK2), (0, "pred_A", BLUE), (0.26, "pred_GBM", ORANGE)]:
    ax.bar(x + off, g.loc[gs, col], 0.25, color=c, edgecolor="white", linewidth=0.5)
ax.set_xticks(x, ["Not\nconfirmed", "Confirmed"])
ax.set_xlabel("Readiness at landmark")
ax.set_ylim(0, 0.4)
grid(ax)
panel(ax, "b", -0.3)
ax = axs[2]
dc = pd.read_csv(RES / "fig2_deciles.csv")
ax.plot([0, 0.6], [0, 0.6], color=INK2, lw=0.8, ls="--")
for nm, c, mk in [("Simulator", BLUE, "o"), ("GBM", ORANGE, "s")]:
    q = dc[dc.model == nm]
    ax.plot(q.pred, q.obs, "-" + mk, color=c, lw=1.6, ms=3.5, label=nm)
ax.set_xlim(0, 0.6)
ax.set_ylim(0, 0.6)
ax.set_xlabel("Predicted (decile mean)")
ax.set_ylabel("Observed")
grid(ax, "both")
panel(ax, "c", -0.3)
save(fig, "fig2_calibration")

# ---------------------------------------------------------------------------
# 图 3：医院间异质性（只画病人数 ≥ 20 的医院）
# ---------------------------------------------------------------------------
hm = pd.read_csv(RES / "primary_hospital_metrics.csv")
show = hm[hm.reported_individually].copy()
M = S["meta"]
fig, axs = plt.subplots(1, 3, figsize=(7.4, 3.4), gridspec_kw={"wspace": 0.35})
specs = [("diff_A_GBM", "var_diff", "A − GBM", "Brier difference, simulator − GBM"),
         ("cal_bias", "var_bias", "校准偏差（模拟器 A）", "Calibration bias, simulator\n(predicted − observed)"),
         ("cal_slope", None, "校准斜率（模拟器 A）", "Calibration slope, simulator")]
for ax, (col, var, mk, xl), letter in zip(axs, specs, "abc"):
    d = show.dropna(subset=[col]).sort_values(col).reset_index(drop=True)
    yy = np.arange(len(d)) + 2
    if var:
        se = np.sqrt(d[var])
        ax.hlines(yy, d[col] - 1.96 * se, d[col] + 1.96 * se, color=LIGHT, lw=1)
    ax.plot(d[col], yy, "o", color=BLUE, ms=3)
    m = M[mk]
    ax.axvspan(m["pi"][0], m["pi"][1], ymin=0, ymax=1, color=GRID, alpha=0.6, lw=0)
    ax.plot([m["ci"][0], m["ci"][1]], [0.6, 0.6], color=INK, lw=2)
    ax.plot(m["pooled"], 0.6, "D", color=INK, ms=5)
    ax.axvline(1 if col == "cal_slope" else 0, color=INK2, lw=0.8, ls="--")
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-0.5, len(d) + 2.5)
    ax.set_xlabel(xl, fontsize=7.5)
    ax.text(0.02, 0.995, f"{len(d)} hospitals\npooled {m['pooled']:.3f}" if col != "cal_slope" else f"{len(d)} hospitals\npooled {m['pooled']:.2f}",
            transform=ax.transAxes, fontsize=6.5, va="top", color=INK)
    panel(ax, letter, -0.05)
save(fig, "fig3_hospitals")

# ---------------------------------------------------------------------------
# 图 4：模拟器在哪里失准
# ---------------------------------------------------------------------------
fr = pd.read_csv(RES / "fig4_cif_ready.csv")
fa = pd.read_csv(RES / "fig4_cif_after.csv")
ck = pd.read_csv(RES / "secondary_exit_clock.csv")
fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.4), gridspec_kw={"wspace": 0.4})
for ax, d, ttl, xl, letter in [(axs[0], fr, "First confirmed readiness", "Hours from ICU admission", "a"),
                               (axs[1], fa, "Alive exit after readiness", "Hours from confirmed readiness", "b")]:
    ax.plot(d.hour, d.observed, color=INK, lw=2, label="Records")
    ax.plot(d.hour, d.simulated, color=BLUE, lw=2, label="Simulated")
    ax.set_xlim(0, 168)
    ax.set_xticks([0, 24, 48, 72, 96, 120, 144, 168])
    ax.tick_params(axis="x", labelsize=6.5)
    ax.set_ylim(0, 1)
    ax.set_xlabel(xl)
    ax.set_ylabel("Cumulative incidence")
    ax.set_title(ttl, fontsize=7.5, color=INK)
    grid(ax, "both")
    panel(ax, letter)
axs[0].legend(fontsize=6.5, loc="lower right")
ax = axs[2]
ax.plot(ck.hour, ck.observed_pct, color=INK, lw=2, label="Records")
ax.plot(ck.hour, ck.simulated_pct, color=BLUE, lw=2, label="Simulated")
ax.axvspan(19, 23.5, color=GRID, alpha=0.6, lw=0)
ax.axvspan(-0.5, 7, color=GRID, alpha=0.6, lw=0)
ax.set_xlim(-0.5, 23.5)
ax.set_xticks([0, 4, 8, 12, 16, 20])
ax.set_xlabel("Local hour of ICU exit")
ax.set_ylabel("% of alive exits")
ax.set_title("Hour of exit (19:00–07:00 shaded)", fontsize=7.5, color=INK)
grid(ax)
panel(ax, "c")
save(fig, "fig4_where_failed")
print("图 1–4 已写出到", OUT)
