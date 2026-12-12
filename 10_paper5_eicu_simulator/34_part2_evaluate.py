"""
第五篇第二部分 · 补充方案 v1.1 第 4、5 节：评价（在 33_part2_run.py 全部完成后运行）。
主要终点：24 小时存活离开 Brier，主分析病人·时点合并，24 小时内删失者不进入（与第一部分相同）。
区间：按医院整群自助法 2,000 次（种子 20261111），判断规则见方案第 5 节。
  唯一主要比较：U3 − GBM-local
  关键次要比较：U1 − 原样模拟器 A
  逐级（递进方案之间，不作因果解释）：U1a − A，U1 − U1a，U2 − U1，U3 − U2；U3 − A
  直接模型：GBM-U1 − 原样 GBM，GBM-local − 原样 GBM
  敏感性分析：U1a-12h − A，U1-GCS12 − A（以及与 U1a、U1 的差）
诊断指标：24 / 48 / 72 小时 Brier、校准斜率、C 统计量；24 小时离开偏差（全部 / 未确认 / 已确认，按各候选自己的输入）；
  从入 ICU 起的夜间离开比例（模拟路径）。
输出：results/part2_comparisons.csv、results/part2_metrics.csv
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import torch  # noqa: F401,E402
import p5_frozen as PF  # noqa: E402,F401
import simlib as S  # noqa: E402

RES, WV, WE = HERE / "results", HERE / "work_var", HERE / "work_eicu"
SEED = 20261111
T0 = S.load_tables(WE)
P = T0["P"]
A = pd.read_pickle(RES / "sim_A.pkl")
bp = pickle.load(open(RES / "baselines.pkl", "rb"))
prim = set(P.index[P.primary])
tasks = sorted((s, k) for s, k in zip(A.stay_id, A.k) if s in prim)
idx = pd.MultiIndex.from_tuples(tasks)


def sim_p(df, h):
    return np.stack(df.set_index(["stay_id", "k"]).loc[idx][f"p{h}"].to_numpy())


gi = pd.Series(range(len(bp["tasks"])), index=pd.MultiIndex.from_tuples([tuple(t) for t in bp["tasks"]]))
gpos = gi.loc[idx].to_numpy()
PRED = {"A": {h: sim_p(A, h) for h in (24, 48, 72)}, "GBM": {h: np.asarray(bp["GBM"][h])[gpos] for h in (24, 48, 72)}}
for nm in ["U1a", "U1a-12h", "U1", "U1-GCS12"]:
    d = pickle.load(open(RES / f"part2_{nm}.pkl", "rb"))
    assert list(map(tuple, d["tasks"])) == tasks
    PRED[nm] = {h: sim_p(d["sims"], h) for h in (24, 48, 72)}
    if nm == "U1":
        PRED["GBM-U1"] = {h: np.asarray(d["gbm"][h]) for h in (24, 48, 72)}
    if nm == "U1a":
        SIMS_U1a = d["sims"]
for nm in ["U2", "U3"]:
    d = pickle.load(open(RES / f"part2_{nm}.pkl", "rb"))
    assert list(map(tuple, d["tasks"])) == tasks
    PRED[nm] = {h: sim_p(d["sims"], h) for h in (24, 48, 72)}
d = pickle.load(open(RES / "part2_GBM-local.pkl", "rb"))
assert list(map(tuple, d["tasks"])) == tasks
PRED["GBM-local"] = d["gbm"]

D = pd.DataFrame(tasks, columns=["stay_id", "k"]).join(P[["K", "died", "trunc", "censored", "hospitalid"]], on="stay_id")
Y, OK = {}, {}
for h in (24, 48, 72):
    end = (D.K <= D.k + h - 1).to_numpy()
    Y[h] = np.select([(~D.died & ~D.trunc & ~D.censored).to_numpy() & end, D.died.to_numpy() & end], [1, 2], default=0)
    OK[h] = ~(D.censored.to_numpy() & end)


def boot(a, b, h=24):
    y, ok = (Y[h] == 1).astype(float), OK[h]
    sa, sb = ((PRED[a][h][:, 1] - y) ** 2)[ok], ((PRED[b][h][:, 1] - y) ** 2)[ok]
    by = pd.DataFrame({"h": D.hospitalid.to_numpy()[ok], "a": sa, "b": sb, "n": 1}).groupby("h").sum()
    rng = np.random.default_rng(SEED)
    hs = by.index.to_numpy()
    bb = [(lambda x: (x.a.sum() - x.b.sum()) / x.n.sum())(by.loc[rng.choice(hs, len(hs), replace=True)]) for _ in range(2000)]
    lo, hi = np.percentile(bb, [2.5, 97.5])
    v = "前者更好" if hi < 0 else ("前者较差" if lo > 0 else "未见明确差异")
    return {"comparison": f"{a} − {b}", "brier_a": sa.mean(), "brier_b": sb.mean(), "diff": sa.mean() - sb.mean(),
            "ci_lo": lo, "ci_hi": hi, "verdict": v, "n": int(ok.sum())}


comps = [("主要", "U3", "GBM-local"), ("关键次要", "U1", "A"),
         ("逐级", "U1a", "A"), ("逐级", "U1", "U1a"), ("逐级", "U2", "U1"), ("逐级", "U3", "U2"), ("逐级", "U3", "A"),
         ("直接模型", "GBM-U1", "GBM"), ("直接模型", "GBM-local", "GBM"), ("参照", "U1", "GBM-U1"),
         ("敏感性", "U1a-12h", "A"), ("敏感性", "U1a-12h", "U1a"), ("敏感性", "U1-GCS12", "A"), ("敏感性", "U1-GCS12", "U1")]
rows = [{"type": t, **boot(a, b)} for t, a, b in comps]
pd.DataFrame(rows).to_csv(RES / "part2_comparisons.csv", index=False, encoding="utf-8-sig")


def cal(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    lp = np.log(p / (1 - p))
    sl = LogisticRegression(penalty=None).fit(lp[:, None], y).coef_[0, 0]
    return float(sl), float(roc_auc_score(y, p))


# 各候选自己的“是否已确认”
CONF = {}
for nm, w in [("A", WE), ("GBM", WE), ("U1a", WV / "P2_U1a"), ("U1a-12h", WV / "P2_U1a-12h"), ("U1", WV / "P2_U1"),
              ("U1-GCS12", WV / "P2_U1-GCS12"), ("U2", WV / "P2_U1"), ("U3", WV / "P2_U1"), ("GBM-U1", WV / "P2_U1"),
              ("GBM-local", WV / "P2_U1")]:
    H = pd.read_pickle(w / "v1_hourly.pkl").set_index(["stay_id", "k"])
    CONF[nm] = H.loc[idx].ever_conf.astype(bool).to_numpy()
met = []
for nm in PRED:
    r = {"model": nm}
    for h in (24, 48, 72):
        y, ok = (Y[h] == 1).astype(int), OK[h]
        p = PRED[nm][h][:, 1]
        r[f"brier{h}"] = float(((p - y) ** 2)[ok].mean())
        r[f"slope{h}"], r[f"C{h}"] = cal(p[ok], y[ok])
    y, ok = (Y[24] == 1).astype(int), OK[24]
    p = PRED[nm][24][:, 1]
    for grp, g in [("all", ok), ("unconfirmed", ok & ~CONF[nm]), ("confirmed", ok & CONF[nm])]:
        r[f"bias24_{grp}"] = float(p[g].mean() - y[g].mean())
        r[f"obs24_{grp}"] = float(y[g].mean())
    met.append(r)
M = pd.DataFrame(met)


# 夜间离开（从入 ICU 起的模拟路径，存活离开的当地钟点在 19:00–07:00 的比例）
def night(sims):
    k0 = sims[sims.k == 0]
    k0 = k0[k0.stay_id.isin(prim)]
    lh = np.repeat(P.loc[k0.stay_id, "adm_local_h"].to_numpy(), [len(x) for x in k0.path_end])
    end = np.concatenate(k0.path_end.to_numpy())
    ek = np.concatenate(k0.path_end_k.to_numpy())
    hr = (np.floor(lh + ek + 1) % 24)[end == 1].astype(int)
    return float(np.isin(hr, list(range(19, 24)) + list(range(7))).mean())


NIGHT = {}
for nm in ["U1a", "U1a-12h", "U1", "U1-GCS12", "U2", "U3"]:
    NIGHT[nm] = night(pickle.load(open(RES / f"part2_{nm}.pkl", "rb"))["sims"])
M["night_exit_sim"] = M.model.map(NIGHT)
M.to_csv(RES / "part2_metrics.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 220)
print(pd.DataFrame(rows).round(4).to_string(index=False))
print(M.round(3).to_string(index=False))
