"""
第五篇 · 分析方案 v1.0 第 8.1 节 S7：人群改为 39 家 GCS 合格医院中卒中类型明确的全部病人（不论是否在用 infusionDrug）。
扩展人群（类型明确，158 家）已全部模拟（results/sim_A.pkl），S7 只换评价人群，不重新模拟。
主要终点与主要比较同主分析（4.1、4.2）：24 小时存活离开 Brier，四个时点合并，排除 24 小时内删失，医院整群自助法 2,000 次。
输出：results/sens_S7.pkl，并追加到 results/sensitivity_summary.csv
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch  # noqa: F401

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p5_frozen as PF  # noqa: E402,F401
import simlib as S  # noqa: E402

RES = HERE / "results"
SEED = 20261111
P = S.load_tables(HERE / "work_eicu")["P"]
elig = pd.read_csv(HERE.parent / "07_paper2_eicu/cohort/hospital_eligibility_frozen.csv")
EH = set(elig.hospitalid[elig.eligible == 1])
assert len(EH) == 39
A = pd.read_pickle(RES / "sim_A.pkl")
bp = pickle.load(open(RES / "baselines.pkl", "rb"))
assert list(zip(A.stay_id, A.k)) == list(map(tuple, bp["tasks"]))
d = A[["stay_id", "k"]].join(P[["K", "died", "trunc", "censored", "hospitalid", "extended", "primary"]], on="stay_id")
d["pA"] = np.stack(A.p24)[:, 1]
d["pG"] = np.asarray(bp["GBM"][24])[:, 1]
end = d.K <= d.k + 23
d["y"] = (~d.died & ~d.trunc & ~d.censored & end).astype(int)
sel = d.extended & d.hospitalid.isin(EH) & d.k.isin([0, 24, 48, 72]) & ~(d.censored & end)
assert (d.primary & sel).sum() == (d.primary & d.k.isin([0, 24, 48, 72]) & ~(d.censored & end)).sum()   # 主分析人群全部在内
q = d[sel]
sa, sg = (q.pA - q.y) ** 2, (q.pG - q.y) ** 2
by = pd.DataFrame({"h": q.hospitalid, "a": sa, "g": sg, "n": 1}).groupby("h").sum()
rng = np.random.default_rng(SEED)
hs = by.index.to_numpy()
bb = [(lambda x: (x.a.sum() - x.g.sum()) / x.n.sum())(by.loc[rng.choice(hs, len(hs), replace=True)]) for _ in range(2000)]
lo, hi = np.percentile(bb, [2.5, 97.5])
r = {"brier_A": sa.mean(), "brier_GBM": sg.mean(), "diff": sa.mean() - sg.mean(), "ci_lo": lo, "ci_hi": hi,
     "verdict": "A 更好" if hi < 0 else ("A 更差" if lo > 0 else "无法区分"),
     "bias_A": float((q.pA - q.y).mean()), "bias_GBM": float((q.pG - q.y).mean()), "n": len(q), "variant": "S7", "seconds": 0,
     "hospitals": len(hs), "patients": q.stay_id.nunique()}
pd.to_pickle(r, RES / "sens_S7.pkl")
s = pd.read_csv(RES / "sensitivity_summary.csv")
s = pd.concat([s[s.variant != "S7"], pd.DataFrame([{k: r[k] for k in s.columns}])], ignore_index=True)
s.to_csv(RES / "sensitivity_summary.csv", index=False, encoding="utf-8-sig")
print(r)
