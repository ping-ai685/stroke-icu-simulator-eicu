# 重算 18_evaluate_primary.py 中主要比较、各时点差值与区间、逐一排除范围、Q1 区间的未舍入值（只打印汇总数，不写文件）。2026-11-16，核对稿件中五位小数再舍入的问题。前 122 行照抄 18 号脚本。
"""
第五篇 · 分析方案 v1.0 第 4 节（主要终点、主要比较、关键次要终点）与第 6 节（跨医院异质性）

4.1 主要终点：未来 24 小时存活离开 ICU 的 Brier 分数，主分析人群，0 / 24 / 48 / 72 小时病人·时点等权合并；
    该时点后 24 小时内删失（SDU / Other ICU 无紧接记录）的病人·时点不进入，人数报告
4.2 主要比较：模拟器 A − 直接基线 GBM；按医院整群自助法 2,000 次（种子 20261111）；
    另报按病人自助法（Q1，只供与第四篇对照）；医院影响分析（逐一排除一家医院）；各时点分别报告
4.3 关键次要终点：入 ICU 起点停留时间分布的 Wasserstein 距离：
    模拟 F_sim(t) = 1,000 次中在 t 小时及以前以死亡或离开结束的比例；观察 F̂(t) 为 Kaplan–Meier（事件 = 死亡或离开，
    删失 = SDU / Other ICU 无紧接记录，720 小时仍在 ICU 者在 720 小时作为未结束）；W = Σ_{t=0}^{719} |F_sim − F̂|；
    另报 0–72 小时的距离（模拟器对 GBM、LR：基线的分布由逐小时风险累积得到）
6   各医院的 Brier、A − GBM、校准偏差、校准截距与斜率（院内按病人自助法 1,000 次估计方差）；REML 随机效应汇总、τ、
    95% 预测区间；主分析人群病人数 < 20 的医院只进入汇总，不单独给出估计
只用主分析人群（扩展人群只用于 4.3）。输出：results/primary_*.csv、results/primary_report.md
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch  # noqa: F401
from scipy.optimize import minimize_scalar
from scipy.stats import norm, t as tdist
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p5_frozen as PF  # noqa: E402,F401
import baseline_lib as BL  # noqa: E402
import selection_lib as SL  # noqa: E402
import simlib as S  # noqa: E402

RES = HERE / "results"
T = S.load_tables(HERE / "work_eicu")
P, H = T["P"], T["H"]
SEED = 20261111
HOR = [24, 48, 72]


# ---------------------------------------------------------------------------
# 结局与删失（与第四篇 baseline_lib 的 y{h} 定义相同，另加删失）
# ---------------------------------------------------------------------------
def outcomes(tasks):
    d = pd.DataFrame(tasks, columns=["stay_id", "k"]).join(P[["K", "died", "trunc", "censored", "hospitalid", "primary"]],
                                                            on="stay_id")
    for h in HOR:
        end_in = d.K <= d.k + h - 1
        d[f"y{h}"] = np.select([~d.died & ~d.trunc & ~d.censored & end_in, d.died & end_in], [1, 2], default=0)
        d[f"cens{h}"] = d.censored & end_in
    return d


sims = {c: pd.read_pickle(RES / f"sim_{c}.pkl") for c in ["A", "B"]}
bp = pickle.load(open(RES / "baselines.pkl", "rb"))
tasks = list(zip(sims["A"].stay_id, sims["A"].k))
assert tasks == list(map(tuple, bp["tasks"])), "模拟与基线的病人·时点不一致"
D = outcomes(tasks)
for c in ["A", "B"]:
    for h in HOR:
        D[[f"{c}{h}_stay", f"{c}{h}_exit", f"{c}{h}_death"]] = np.stack(sims[c][f"p{h}"])
for nm in ["GBM", "LR", "GRU"]:
    for h in HOR:
        D[[f"{nm}{h}_stay", f"{nm}{h}_exit", f"{nm}{h}_death"]] = np.asarray(bp[nm][h])
prim = D[D.primary & (D.k.isin([0, 24, 48, 72]))].copy()
MODELS = ["A", "B", "GBM", "LR", "GRU"]


def brier_rows(d, m, h=24):
    ok = ~d[f"cens{h}"]
    return ((d.loc[ok, f"{m}{h}_exit"] - (d.loc[ok, f"y{h}"] == 1)) ** 2), ok


R = []
# 4.1 主要终点
ok24 = ~prim.cens24
P1 = prim[ok24]
for m in MODELS:
    R.append({"section": "4.1 主要终点", "model": m, "k": "合并",
              "brier": float(((P1[f"{m}24_exit"] - (P1.y24 == 1)) ** 2).mean()), "n": len(P1)})
    for k in [0, 24, 48, 72]:
        q = P1[P1.k == k]
        R.append({"section": "4.1 各时点", "model": m, "k": k,
                  "brier": float(((q[f"{m}24_exit"] - (q.y24 == 1)) ** 2).mean()), "n": len(q)})
cens_n = prim.groupby("k").cens24.sum().to_dict()

# 4.2 主要比较
se_a = (P1.A24_exit - (P1.y24 == 1)) ** 2
se_g = (P1.GBM24_exit - (P1.y24 == 1)) ** 2
diff = float(se_a.mean() - se_g.mean())
agg = pd.DataFrame({"h": P1.hospitalid, "s": P1.stay_id, "a": se_a, "g": se_g, "n": 1})
byh = agg.groupby("h")[["a", "g", "n"]].sum()
rng = np.random.default_rng(SEED)
hs = byh.index.to_numpy()
boot = []
for _ in range(2000):
    pick = byh.loc[rng.choice(hs, len(hs), replace=True)]
    boot.append((pick.a.sum() - pick.g.sum()) / pick.n.sum())
ci_h = np.percentile(boot, [2.5, 97.5])
bys = agg.groupby("s")[["a", "g", "n"]].sum().to_numpy()
rng = np.random.default_rng(SL.SEED1)
bp_ = [(bys[i, 0].sum() - bys[i, 1].sum()) / bys[i, 2].sum() for i in (rng.integers(0, len(bys), len(bys)) for _ in range(1000))]
ci_p = np.percentile(bp_, [2.5, 97.5])
loo = [((byh.a.sum() - byh.loc[h_, "a"]) - (byh.g.sum() - byh.loc[h_, "g"])) / (byh.n.sum() - byh.loc[h_, "n"]) for h_ in hs]
loo_cross = [h_ for h_, v in zip(hs, loo) if (np.sign(v) != np.sign(diff))]
verdict = "模拟器 A 更好" if ci_h[1] < 0 else ("模拟器 A 更差" if ci_h[0] > 0 else "无法区分")
comp = {"A − GBM（24 小时存活离开 Brier）": diff, "医院整群自助法 95% 区间": ci_h.round(5).tolist(), "判断": verdict,
        "按病人自助法 95% 区间（Q1，只供对照）": ci_p.round(5).tolist(),
        "逐一排除一家医院：差值范围": [round(min(loo), 5), round(max(loo), 5)],
        "排除后差值正负改变的医院": loo_cross, "进入评价的病人·时点": len(P1), "医院数": len(hs),
        "因 24 小时内删失未进入的病人·时点（按时点）": cens_n}
for k in [0, 24, 48, 72]:
    q = P1[P1.k == k]
    a_ = (q.A24_exit - (q.y24 == 1)) ** 2
    g_ = (q.GBM24_exit - (q.y24 == 1)) ** 2
    bh = pd.DataFrame({"h": q.hospitalid, "a": a_, "g": g_, "n": 1}).groupby("h").sum()
    rr = np.random.default_rng(SEED + k)
    bb = []
    for _ in range(2000):
        pk = bh.loc[rr.choice(bh.index.to_numpy(), len(bh), replace=True)]
        bb.append((pk.a.sum() - pk.g.sum()) / pk.n.sum())
    comp[f"第 {k} 小时时点 A − GBM 及区间"] = [round(float(a_.mean() - g_.mean()), 5), np.percentile(bb, [2.5, 97.5]).round(5).tolist()]
print("primary diff", f"{diff:.7f}", "CI", [f"{x:.7f}" for x in ci_h])
print("Q1 CI", [f"{x:.7f}" for x in ci_p])
print("LOO", f"{min(loo):.7f}", f"{max(loo):.7f}")
for k in [0, 24, 48, 72]:
    q = P1[P1.k == k]
    a_ = (q.A24_exit - (q.y24 == 1)) ** 2
    g_ = (q.GBM24_exit - (q.y24 == 1)) ** 2
    bh = pd.DataFrame({"h": q.hospitalid, "a": a_, "g": g_, "n": 1}).groupby("h").sum()
    rr = np.random.default_rng(SEED + k)
    bb = []
    for _ in range(2000):
        pk = bh.loc[rr.choice(bh.index.to_numpy(), len(bh), replace=True)]
        bb.append((pk.a.sum() - pk.g.sum()) / pk.n.sum())
    print("landmark", k, f"{float(a_.mean() - g_.mean()):.7f}", [f"{x:.7f}" for x in np.percentile(bb, [2.5, 97.5])])

# 写出未舍入汇总值，供 27_verify_manuscript.py 核对（只有汇总数）
_rows = [{"item": "primary", "k": "合并", "diff": diff, "ci_lo": ci_h[0], "ci_hi": ci_h[1]},
         {"item": "Q1", "k": "合并", "diff": diff, "ci_lo": ci_p[0], "ci_hi": ci_p[1]},
         {"item": "LOO", "k": "合并", "diff": diff, "ci_lo": min(loo), "ci_hi": max(loo)}]
for k in [0, 24, 48, 72]:
    q = P1[P1.k == k]
    a_ = (q.A24_exit - (q.y24 == 1)) ** 2
    g_ = (q.GBM24_exit - (q.y24 == 1)) ** 2
    bh = pd.DataFrame({"h": q.hospitalid, "a": a_, "g": g_, "n": 1}).groupby("h").sum()
    rr = np.random.default_rng(SEED + k)
    bb = []
    for _ in range(2000):
        pk = bh.loc[rr.choice(bh.index.to_numpy(), len(bh), replace=True)]
        bb.append((pk.a.sum() - pk.g.sum()) / pk.n.sum())
    lo, hi = np.percentile(bb, [2.5, 97.5])
    _rows.append({"item": "landmark", "k": k, "diff": float(a_.mean() - g_.mean()), "ci_lo": lo, "ci_hi": hi})
pd.DataFrame(_rows).to_csv(RES / "primary_exact_values.csv", index=False)
