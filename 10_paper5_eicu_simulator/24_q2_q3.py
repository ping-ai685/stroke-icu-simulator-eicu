"""
第五篇 · 分析方案 v1.0 第 8.2 节 Q2、Q3 与第 8.3 节（删失：IPCW 的设定与解读规则）

Q2：主要终点中删失的病人·时点用逆概率删失加权（IPCW）纳入。
    删失模型（8.3）：以该时点后 h 小时内是否删失为结局的 logistic 回归，变量 = 预测时点（0/24/48/72，分类）、
    首个单元类型、预测时点的病情状态（fstate，分类）、是否已确认达到转出条件、卒中类型、医院层面"离开去向为 SDU 的比例"
    （按医院分三档）；不放医院哑变量。24、48、72 小时窗分别建模。
    权重：未删失者 w = 1 / (1 − 预测删失概率)，第 99 百分位截尾；报告权重分布与有效样本量 (Σw)² / Σw²。
    加权 Brier = Σ w (p − y)² / Σ w（只含未删失者）。整群自助法 2,000 次（种子 20261111），自助法中权重不重新估计。
    解读规则：某时间窗删失 > 10%，或主分析、Q2、S1 三者结论方向（区间是否含 0、差值正负）不一致 → "对删失处理敏感"。
Q3：只分析首个单元为 Neuro ICU 的病人（主分析人群内），主要终点与主要比较，整群自助法同上。
不做新的模拟：使用 results/sim_A.pkl、baselines.pkl。输出：results/q2_q3_summary.csv、results/q2_ipcw_weights.csv
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch  # noqa: F401
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p5_frozen as PF  # noqa: E402,F401
import simlib as S  # noqa: E402

RES = HERE / "results"
T = S.load_tables(HERE / "work_eicu")
P, H = T["P"], T["H"]
SEED = 20261111
HOR = [24, 48, 72]

A = pd.read_pickle(RES / "sim_A.pkl")
bp = pickle.load(open(RES / "baselines.pkl", "rb"))
tasks = list(zip(A.stay_id, A.k))
assert tasks == list(map(tuple, bp["tasks"])), "模拟与基线的病人·时点不一致"

D = pd.DataFrame(tasks, columns=["stay_id", "k"]).join(P[["K", "died", "trunc", "censored", "hospitalid", "primary", "subtype"]],
                                                        on="stay_id")
for h in HOR:
    end_in = D.K <= D.k + h - 1
    D[f"y{h}"] = (~D.died & ~D.trunc & ~D.censored & end_in).astype(int)
    D[f"cens{h}"] = D.censored & end_in
    D[f"A{h}"] = np.stack(A[f"p{h}"])[:, 1]
    D[f"G{h}"] = np.asarray(bp["GBM"][h])[:, 1]
hk = H.set_index(["stay_id", "k"])
D = D.join(hk[["fstate", "ever_conf"]], on=["stay_id", "k"])
# 首个单元类型 = eICU 原始 unittype（第二篇队列表，按首个 patientunitstayid）；H.unit_type 是映射后的两类，不用
coh = pd.read_csv(HERE.parent / "07_paper2_eicu/cohort/patient_level_cohort.csv").set_index("patientunitstayid")
D["first_unit"] = D.stay_id.map(coh.unittype)
sdu = (P.exit_location == "Step-Down Unit (SDU)").groupby(P.hospitalid).mean()
prim_h = P.hospitalid[P.primary].unique()
D["sdu_tert"] = D.hospitalid.map(pd.qcut(sdu.loc[prim_h], 3, labels=False, duplicates="drop"))
D = D[D.primary & D.k.isin([0, 24, 48, 72])].reset_index(drop=True)
assert D[["fstate", "ever_conf", "first_unit", "sdu_tert"]].notna().all().all()


def boot_diff(d, w, sa, sg, seed=SEED):
    agg = pd.DataFrame({"h": d.hospitalid.to_numpy(), "a": w * sa, "g": w * sg, "w": w}).groupby("h").sum()
    rng = np.random.default_rng(seed)
    hs = agg.index.to_numpy()
    bb = []
    for _ in range(2000):
        pk = agg.loc[rng.choice(hs, len(hs), replace=True)]
        bb.append((pk.a.sum() - pk.g.sum()) / pk.w.sum())
    diff = float((w * sa).sum() / w.sum() - (w * sg).sum() / w.sum())
    lo, hi = np.percentile(bb, [2.5, 97.5])
    verdict = "模拟器 A 更好" if hi < 0 else ("模拟器 A 更差" if lo > 0 else "无法区分")
    return diff, float(lo), float(hi), verdict, len(hs)


rows, wrows = [], []
X = pd.get_dummies(D[["k", "fstate", "first_unit", "subtype", "sdu_tert"]].astype(str), drop_first=True)
X["ever_conf"] = D.ever_conf.astype(int)
for h in HOR:
    c = D[f"cens{h}"].to_numpy()
    lr = LogisticRegression(C=1e6, max_iter=5000).fit(X, c)
    pc = lr.predict_proba(X)[:, 1]
    ok = ~c
    w = 1 / (1 - pc[ok])
    cap = np.percentile(w, 99)
    w = np.minimum(w, cap)
    d = D[ok]
    y = d[f"y{h}"].to_numpy()
    sa, sg = (d[f"A{h}"].to_numpy() - y) ** 2, (d[f"G{h}"].to_numpy() - y) ** 2
    ess = w.sum() ** 2 / (w ** 2).sum()
    wrows.append({"window_h": h, "person_times": len(D), "censored": int(c.sum()), "censored_pct": round(100 * c.mean(), 2),
                  "w_min": w.min(), "w_median": np.median(w), "w_p99_cap": cap, "w_max_before_cap": float((1 / (1 - pc[ok])).max()),
                  "ESS": ess, "n_uncensored": int(ok.sum())})
    for lab, ww in [("主分析（排除删失，不加权）", np.ones(len(d))), ("Q2 IPCW", w)]:
        diff, lo, hi, v, nh = boot_diff(d, ww, sa, sg)
        rows.append({"analysis": lab, "window_h": h, "brier_A": float((ww * sa).sum() / ww.sum()),
                     "brier_GBM": float((ww * sg).sum() / ww.sum()), "diff": diff, "ci_lo": lo, "ci_hi": hi, "verdict": v,
                     "exit_bias_A": float((ww * (d[f"A{h}"] - y)).sum() / ww.sum()),
                     "exit_bias_GBM": float((ww * (d[f"G{h}"] - y)).sum() / ww.sum()), "n": int(ok.sum()), "hospitals": nh})

# Q3：首个单元为 Neuro ICU
q = D[(D.first_unit == "Neuro ICU") & ~D.cens24]
y = q.y24.to_numpy()
sa, sg = (q.A24.to_numpy() - y) ** 2, (q.G24.to_numpy() - y) ** 2
diff, lo, hi, v, nh = boot_diff(q, np.ones(len(q)), sa, sg)
rows.append({"analysis": "Q3 首个单元 Neuro ICU", "window_h": 24, "brier_A": sa.mean(), "brier_GBM": sg.mean(), "diff": diff,
             "ci_lo": lo, "ci_hi": hi, "verdict": v, "exit_bias_A": float((q.A24 - y).mean()),
             "exit_bias_GBM": float((q.G24 - y).mean()), "n": len(q), "hospitals": nh, "patients": q.stay_id.nunique()})

out = pd.DataFrame(rows)
out.to_csv(RES / "q2_q3_summary.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(wrows).to_csv(RES / "q2_ipcw_weights.csv", index=False, encoding="utf-8-sig")
print(pd.DataFrame(wrows).round(3).to_string(), flush=True)
print(out.round(5).to_string(), flush=True)
print("首个单元类型分布（主分析人群病人）：", D[D.k == 0].first_unit.value_counts().to_dict())
