"""
第五篇 · 事后描述分析（非方案预设，2026-11-13 增加；不改变任何模型、规则或结论）：
转出条件未满足的原因分解。回答"患者没有满足转出条件，最常被哪一项挡住？与建模中心比如何？各医院是否一样？
与预测误差有什么关系？"

1 各组成条件未满足的小时比例：eICU 主分析人群（主分析编码、S13 编码）对 MIMIC 建模期（≤2016）与 2017–2019
  （第四篇 paper4_formal/work/hourly.pkl，同一 v0.3 定义）。先断言各组成的"或"等于 met03 的反面。
2 唯一阻挡：六项中只有一项未满足的小时，按条件分布。
3 医院间：主分析医院（病人数 ≥ 20）各医院的呼吸未满足、GCS 未知比例的中位数、四分位数、范围。
4 与预测误差：在尚未确认的病人·时点（24 小时窗，排除删失），按时点当时未满足的条件分组，观察离开比例与
  模拟器、GBM 的平均预测（一个病人·时点可属于多组）。
只输出汇总数。输出：results/posthoc_readiness_blockers.csv
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch  # noqa: F401

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p5_frozen as PF  # noqa: E402
import simlib as S  # noqa: E402

RES = HERE / "results"
T = S.load_tables(HERE / "work_eicu")
P, H = T["P"], T["H"]
E = H[H.stay_id.isin(set(P.index[P.primary]))].copy()

# eICU 组成
E["resp"], E["resp_S13"] = E.R, E.R_S13
E["pressor"], E["antihyp"], E["reperf"] = E.C, E.CBP, E.P
E["neuro"] = E.N_unk | E.N_drop | E.N_sed | E.N_rass | E.N_seiz
E["metab"] = E.M_lab | E.M_evt | E.M_ins
E["gcs_unknown"], E["gcs_decline"], E["sedation"] = E.N_unk, E.N_drop, E.N_sed
assert (~(E.resp | E.pressor | E.antihyp | E.reperf | E.neuro | E.metab) == E.met03).all(), "eICU 组成与 met03 不一致"

# MIMIC 组成（第四篇 v0.3：GCS 间隔 6 小时、下降 2 分）
M = pd.read_pickle(PF.P4.parent / "paper4_formal/work/hourly.pkl")
Mp = S.load_tables(PF.WORK)["P"]
M["era"] = M.stay_id.map(Mp.split)
M["resp"], M["pressor"], M["antihyp"], M["reperf"], M["metab"] = M.R, M.C, M.CBP, M.P, M.M
M["gcs_unknown"] = M.N_unk0 | M.N_gap6
M["gcs_decline"], M["sedation"] = M.N_drop2, M.N_sed
M["neuro"] = M.gcs_unknown | M.N_drop2 | M.N_sed | M.N_rass | M.N_seiz
M["met"] = ~(M.resp | M.pressor | M.antihyp | M.reperf | M.neuro | M.metab)
Hm = S.load_tables(PF.WORK)["H"][["stay_id", "k", "met03"]]
chk = M.merge(Hm, on=["stay_id", "k"])
agree = float((chk.met == chk.met03).mean())
assert agree > 0.999, f"MIMIC 组成与 met03 一致率只有 {agree}"

CRIT = [("resp", "Respiratory support"), ("neuro", "Neurological (any)"), ("gcs_unknown", "  GCS not recorded >6 h"),
        ("gcs_decline", "  Confirmed GCS decline"), ("sedation", "  Continuous sedation"), ("metab", "Metabolic"),
        ("pressor", "Vasopressor"), ("antihyp", "IV antihypertensive"), ("reperf", "Within 24 h of reperfusion")]
SIX = ["resp", "neuro", "metab", "pressor", "antihyp", "reperf"]
rows = []
groups = [("eICU primary", E, "resp"), ("eICU primary, S13 coding", E, "resp_S13"),
          ("MIMIC development ≤2016", M[M.era == "dev"], "resp"), ("MIMIC 2017–2019", M[M.era == "test"], "resp")]
for gname, d, rcol in groups:
    d = d.copy()
    d["resp"] = d[rcol]
    for c, lab in CRIT:
        rows.append({"part": "1 unmet share of hours (%)", "group": gname, "criterion": lab, "value": 100 * d[c].mean()})
    allmet = ~d[SIX].any(axis=1)
    rows.append({"part": "1 unmet share of hours (%)", "group": gname, "criterion": "All six met", "value": 100 * allmet.mean()})
    one = d[SIX].sum(axis=1) == 1
    for c in SIX:
        rows.append({"part": "2 sole blocker, % of hours with exactly one unmet", "group": gname, "criterion": dict(CRIT)[c].strip(),
                     "value": 100 * (d.loc[one, c]).mean()})
    rows.append({"part": "2 sole blocker, % of hours with exactly one unmet", "group": gname, "criterion": "Hours with exactly one unmet (% of all)",
                 "value": 100 * one.mean()})
    rows.append({"part": "0 hours", "group": gname, "criterion": "ICU hours, n", "value": len(d)})

# 3 医院间
E["hospitalid"] = E.stay_id.map(P.hospitalid)
big = P[P.primary].hospitalid.value_counts()
big = set(big.index[big >= 20])
hh = E[E.hospitalid.isin(big)].groupby("hospitalid")[["resp", "resp_S13", "gcs_unknown", "met03"]].mean() * 100
for c, lab in [("resp", "Respiratory unmet"), ("resp_S13", "Respiratory unmet, S13 coding"), ("gcs_unknown", "GCS not recorded >6 h"),
               ("met03", "All six met")]:
    q = hh[c]
    rows.append({"part": "3 between hospitals (% of hours), hospitals ≥20 patients", "group": f"{len(q)} hospitals", "criterion": lab,
                 "value": q.median(), "q1": q.quantile(.25), "q3": q.quantile(.75), "min": q.min(), "max": q.max()})

# 4 与预测误差
A = pd.read_pickle(RES / "sim_A.pkl")
bp = pickle.load(open(RES / "baselines.pkl", "rb"))
D = A[["stay_id", "k"]].join(P[["K", "died", "trunc", "censored", "primary"]], on="stay_id")
D["pA"], D["pG"] = np.stack(A.p24)[:, 1], np.asarray(bp["GBM"][24])[:, 1]
end = D.K <= D.k + 23
D["y"] = (~D.died & ~D.trunc & ~D.censored & end).astype(int)
D = D[D.primary & ~(D.censored & end)].merge(E[["stay_id", "k", "ever_conf", "met03"] + SIX], on=["stay_id", "k"])
U = D[~D.ever_conf]
for c, lab in [("met03", "All six met now (not yet confirmed)")] + [(c, f"{dict(CRIT)[c].strip()} unmet") for c in SIX]:
    g = U[U[c]] if c != "met03" else U[U.met03]
    rows.append({"part": "4 not-yet-confirmed patient-landmarks: 24-h alive exit", "group": f"n={len(g)}", "criterion": lab,
                 "value": g.y.mean(), "pred_sim": g.pA.mean(), "pred_gbm": g.pG.mean(), "n": len(g)})
out = pd.DataFrame(rows)
out.to_csv(RES / "posthoc_readiness_blockers.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 220)
print(f"MIMIC 组成与 met03 一致率 {agree:.5f}")
for part, g in out.groupby("part", sort=True):
    print("\n==", part)
    if part.startswith(("1", "2", "0")):
        print(g.pivot_table(index="criterion", columns="group", values="value", sort=False).round(1).to_string())
    else:
        print(g.drop(columns="part").round(3).to_string(index=False))
