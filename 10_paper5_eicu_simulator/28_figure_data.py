"""
第五篇稿件图 2c、图 4a–b 的汇总数据（只输出汇总曲线和分组均值，不输出病人行）。
定义与 21_secondary.py 完全相同（复制其中的代码），并断言 24 / 48 / 72 小时的值与 secondary_readiness_population.csv 一致。
输出：results/fig2_deciles.csv、results/fig4_cif_ready.csv、results/fig4_cif_after.csv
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
T = S.load_tables(HERE / "work_eicu")
P, H = T["P"], T["H"]
PRIM = set(P.index[P.primary])
GRID = np.arange(0, 169)
A = pd.read_pickle(RES / "sim_A.pkl")
bp = pickle.load(open(RES / "baselines.pkl", "rb"))


def aj_curve(t, typ):
    """与 21_secondary.aj_cif 相同的 Aalen–Johansen 估计，返回 GRID 上的累积发生率。"""
    t, typ = np.asarray(t, float), np.asarray(typ, int)
    times = np.unique(t[typ > 0])
    s, cif, us, cs = 1.0, 0.0, [], []
    for u in times:
        at = (t >= u).sum()
        d1, d2 = ((t == u) & (typ == 1)).sum(), ((t == u) & (typ == 2)).sum()
        cif += s * d1 / at
        s *= 1 - (d1 + d2) / at
        us.append(u)
        cs.append(cif)
    us, cs = np.array(us), np.array(cs)
    return np.array([cs[us <= g][-1] if (us <= g).any() else 0.0 for g in GRID])


# 图 2c：24 小时存活离开，按预测十分位（主分析人群，24 小时内删失者不进入）
D = A[["stay_id", "k"]].join(P[["K", "died", "trunc", "censored", "primary"]], on="stay_id")
end = (D.K <= D.k + 23).to_numpy()
y = (~D.died & ~D.trunc & ~D.censored & end).to_numpy()
ok = D.primary.to_numpy() & ~(D.censored.to_numpy() & end)
rows = []
for nm, p in [("Simulator", np.stack(A.p24)[:, 1]), ("GBM", np.asarray(bp["GBM"][24])[:, 1])]:
    pp, yy = p[ok], y[ok]
    dec = pd.qcut(pd.Series(pp).rank(method="first"), 10, labels=False)
    g = pd.DataFrame({"p": pp, "y": yy, "d": dec}).groupby("d").agg(pred=("p", "mean"), obs=("y", "mean"), n=("y", "size"))
    rows.append(g.assign(model=nm).reset_index())
pd.concat(rows).to_csv(RES / "fig2_deciles.csv", index=False, encoding="utf-8-sig")

# 图 4a–b：与 21_secondary.py 相同的观察与模拟定义
Hp = H[H.stay_id.isin(PRIM)]
fc = Hp[Hp.confirmed_now].groupby("stay_id").k.min()
pp = P.loc[list(PRIM)]
obs_ready_T = pp["T"].reindex(fc.index) - fc
obs_type = np.where(pp.loc[fc.index].end_type.eq("exit") & ~pp.loc[fc.index].trunc, 1,
                    np.where(pp.loc[fc.index].died, 2, 0))
k0 = A[(A.k == 0) & A.stay_id.isin(PRIM)]
paths = {key: np.concatenate([p_[key] for p_ in k0.path]) for key in ["end_k", "end", "fck"]}
okp = np.isfinite(paths["fck"])
sim_T = paths["end_k"][okp] + 1 - paths["fck"][okp]
sim_type = np.select([paths["end"][okp] == 1, paths["end"][okp] == 0], [1, 2], default=0)
t_first = fc.reindex(pp.index)
obs_t = np.where(t_first.notna(), t_first, pp["T"])
obs_typ = np.where(t_first.notna(), 1, np.where(pp.died, 2, 0))
sim_first = np.where(okp, paths["fck"], paths["end_k"] + 1)
sim_typ = np.where(okp, 1, np.where(paths["end"] == 0, 2, 0))
ready = pd.DataFrame({"hour": GRID, "observed": aj_curve(obs_t, obs_typ), "simulated": aj_curve(sim_first, sim_typ)})
after = pd.DataFrame({"hour": GRID, "observed": aj_curve(obs_ready_T, obs_type), "simulated": aj_curve(sim_T, sim_type)})

ref = pd.read_csv(RES / "secondary_readiness_population.csv", index_col=0).iloc[:, 0]
for h in [24, 48, 72]:
    assert abs(ready.observed[h] - ref[f"观察：入 ICU 后 {h} 小时内首次确认"]) < 1e-12
    assert abs(ready.simulated[h] - ref[f"模拟：入 ICU 后 {h} 小时内首次确认"]) < 1e-12
    assert abs(after.observed[h] - ref[f"观察：确认后 {h} 小时内存活离开（死亡为竞争事件）"]) < 1e-12
    assert abs(after.simulated[h] - ref[f"模拟：确认后 {h} 小时内存活离开（死亡为竞争事件）"]) < 1e-12
ready.to_csv(RES / "fig4_cif_ready.csv", index=False, encoding="utf-8-sig")
after.to_csv(RES / "fig4_cif_after.csv", index=False, encoding="utf-8-sig")
print("图数据已写出；24/48/72 小时与 secondary_readiness_population.csv 一致")
