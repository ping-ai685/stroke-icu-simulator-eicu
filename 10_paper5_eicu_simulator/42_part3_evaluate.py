"""
第五篇第三部分（方案 v1.0 第 2.4、2.4a 节）评价。在 41_part3_run.py 全部完成后运行。
主要指标与第一部分相同：24 小时存活离开 Brier（病人·时点合并，24 小时内删失者不进入），按医院整群自助法 2,000 次（种子 20261111）。
  主要比较 1：模拟器（组 2a 100%）− 模拟器 R0
  主要比较 2：模拟器（组 2a 100%）− GBM（组 2a 100%）
  关键次要：相对学习收益 Δ = (B模拟器,全部 − B模拟器,R0) − (BGBM,全部 − BGBM,R0)，每次重抽样同时计算四个 Brier（配对）
  次要：学习曲线（每个训练点 Brier、校准斜率、C；24/48/72 小时）；组 2a 对 2b（25/50/75%）；组 3 − 组 2a 100%；组 1 各点之间
  参考：R0 − 冻结模型 A（U1 输入，第二部分 U1）；GBM R0 − GBM-U1
  诊断：入 ICU 后首次满足转出条件的累积发生率（模拟对观察，观察按 U1 输入）、夜间离开比例（模拟）、ICU 内死亡比例（模拟）
  敏感性：S-a（去掉 S-a 医院，参照 R0 取同一评价样本）；S-b（8 家医院偏移 −8，参照 R0 在 S-b 输入上重新评价）
输出：results/part3_comparisons.csv、results/part3_curves.csv、results/part3_paths.csv（只有汇总数）
"""
import json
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

RES, R3 = HERE / "results", HERE / "results/part3"
SEED = 20261111
T = S.load_tables(HERE / "work_var/P2_U1")
P = T["P"]
A = pd.read_pickle(RES / "sim_A.pkl")
prim = set(P.index[P.primary])
TASKS = sorted((s, k) for s, k in zip(A.stay_id, A.k) if s in prim)
IDX = pd.MultiIndex.from_tuples(TASKS)


def load_point(name, folded):
    files = [R3 / f"{name}_f{f}.pkl" for f in range(5)] if folded else [R3 / f"{name}.pkl"]
    sims, gbm, tasks = [], {h: [] for h in (24, 48, 72)}, []
    for fn in files:
        d = pickle.load(open(fn, "rb"))
        sims.append(d["sims"])
        tasks += list(map(tuple, d["tasks"]))
        for h in gbm:
            gbm[h].append(d["gbm"][h])
    sims = pd.concat(sims).set_index(["stay_id", "k"])
    g = pd.DataFrame({h: list(np.concatenate(gbm[h])) for h in gbm}, index=pd.MultiIndex.from_tuples(tasks))
    return sims, g


POINTS = {"R0": False, "G1_25": False, "G1_50": False, "R0_Sb": False}
POINTS.update({p: True for p in ["G2a_25", "G2a_50", "G2a_75", "G2a_100", "G2b_25", "G2b_50", "G2b_75", "G3", "Sa", "Sb"]})
FILE = {"R0": "R0_fall", "G1_25": "G1_25_fall", "G1_50": "G1_50_fall", "R0_Sb": "R0_Sb_fall"}
SIM, GBM = {}, {}
for p, folded in POINTS.items():
    s, g = load_point(FILE.get(p, p), folded)
    SIM[p], GBM[p] = s, g

D = pd.DataFrame(TASKS, columns=["stay_id", "k"]).join(P[["K", "died", "trunc", "censored", "hospitalid"]], on="stay_id")
Y, OK = {}, {}
for h in (24, 48, 72):
    end = (D.K <= D.k + h - 1).to_numpy()
    Y[h] = np.select([(~D.died & ~D.trunc & ~D.censored).to_numpy() & end, D.died.to_numpy() & end], [1, 2], default=0)
    OK[h] = ~(D.censored.to_numpy() & end)


def pexit(model, p, h=24, idx=IDX):
    """返回与 TASKS 对齐的存活离开概率；不在该点评价样本中的病人·时点为 NaN。"""
    if model == "sim":
        s = SIM[p][f"p{h}"].reindex(idx)
        return np.array([x[1] if isinstance(x, np.ndarray) else np.nan for x in s])
    g = GBM[p][h].reindex(idx)
    return np.array([x[1] if isinstance(x, (np.ndarray, list)) else np.nan for x in g])


U1 = pickle.load(open(RES / "part2_U1.pkl", "rb"))
U1s = U1["sims"].set_index(["stay_id", "k"])["p24"].reindex(IDX)
REF = {"A_U1": np.array([x[1] for x in U1s]), "GBM_U1": np.asarray(U1["gbm"][24])[:, 1]}


def vec(spec):
    kind, p = spec
    if kind == "ref":
        return REF[p]
    return pexit(kind, p)


def boot(terms, h=24, mask=None):
    """terms：[(系数, (类型, 训练点)), ...]；统计量 = Σ 系数 × Brier。按医院整群重抽样（配对）。"""
    y = (Y[h] == 1).astype(float)
    ok = OK[h].copy()
    vs = [vec(t) for _, t in terms]
    for v in vs:
        ok &= ~np.isnan(v)
    if mask is not None:
        ok &= mask
    se = [((v - y) ** 2) for v in vs]
    df = pd.DataFrame({f"s{i}": s[ok] for i, s in enumerate(se)})
    df["h"], df["n"] = D.hospitalid.to_numpy()[ok], 1
    by = df.groupby("h").sum()
    coef = np.array([c for c, _ in terms])
    est = float((coef * np.array([df[f"s{i}"].mean() for i in range(len(terms))])).sum())
    rng = np.random.default_rng(SEED)
    hs = by.index.to_numpy()
    bb = []
    for _ in range(2000):
        x = by.loc[rng.choice(hs, len(hs), replace=True)]
        bb.append(float((coef * np.array([x[f"s{i}"].sum() / x.n.sum() for i in range(len(terms))])).sum()))
    lo, hi = np.percentile(bb, [2.5, 97.5])
    v = "前者更好（或 Δ<0：模拟器获益更大）" if hi < 0 else ("前者较差（或 Δ>0：GBM 获益更大）" if lo > 0 else "未见明确差异")
    return {"estimate": est, "ci_lo": lo, "ci_hi": hi, "verdict": v, "n": int(ok.sum()),
            **{f"brier_{i}": float(df[f"s{i}"].mean()) for i in range(len(terms))}}


def diff(a, b, **kw):
    return boot([(1, a), (-1, b)], **kw)


comps = []
add = lambda typ, lab, r: comps.append({"type": typ, "comparison": lab, **r})  # noqa: E731
add("主要 1", "模拟器 G2a_100 − 模拟器 R0", diff(("sim", "G2a_100"), ("sim", "R0")))
add("主要 2", "模拟器 G2a_100 − GBM G2a_100", diff(("sim", "G2a_100"), ("gbm", "G2a_100")))
add("关键次要", "Δ = (模拟器 G2a_100 − R0) − (GBM G2a_100 − R0)",
    boot([(1, ("sim", "G2a_100")), (-1, ("sim", "R0")), (-1, ("gbm", "G2a_100")), (1, ("gbm", "R0"))]))
for p in (25, 50, 75):
    for m in ("sim", "gbm"):
        add("次要：2a 对 2b", f"{m} G2a_{p} − {m} G2b_{p}", diff((m, f"G2a_{p}"), (m, f"G2b_{p}")))
for m in ("sim", "gbm"):
    add("次要：组 3", f"{m} G3 − {m} G2a_100", diff((m, "G3"), (m, "G2a_100")))
    add("次要：组 1", f"{m} G1_50 − {m} G1_25", diff((m, "G1_50"), (m, "G1_25")))
    add("次要：组 1", f"{m} R0 − {m} G1_50", diff((m, "R0"), (m, "G1_50")))
add("参考", "模拟器 R0 − 冻结模型 A（U1 输入）", diff(("sim", "R0"), ("ref", "A_U1")))
add("参考", "GBM R0 − GBM-U1", diff(("gbm", "R0"), ("ref", "GBM_U1")))
# 敏感性
no_sa = (D.hospitalid != json.loads((HERE / "withheld_hospitals.json").read_text(encoding="utf-8"))["sa"]).to_numpy()
add("敏感性 S-a", "模拟器 Sa − 模拟器 R0（不含 S-a 医院）", diff(("sim", "Sa"), ("sim", "R0"), mask=no_sa))
add("敏感性 S-a", "模拟器 Sa − GBM Sa", diff(("sim", "Sa"), ("gbm", "Sa"), mask=no_sa))
add("敏感性 S-a", "Δ（S-a）", boot([(1, ("sim", "Sa")), (-1, ("sim", "R0")), (-1, ("gbm", "Sa")), (1, ("gbm", "R0"))], mask=no_sa))
add("敏感性 S-b", "模拟器 Sb − 模拟器 R0_Sb", diff(("sim", "Sb"), ("sim", "R0_Sb")))
add("敏感性 S-b", "模拟器 Sb − GBM Sb", diff(("sim", "Sb"), ("gbm", "Sb")))
add("敏感性 S-b", "Δ（S-b）", boot([(1, ("sim", "Sb")), (-1, ("sim", "R0_Sb")), (-1, ("gbm", "Sb")), (1, ("gbm", "R0_Sb"))]))
C = pd.DataFrame(comps)
C.to_csv(RES / "part3_comparisons.csv", index=False, encoding="utf-8-sig")


def cal(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    lp = np.log(p / (1 - p))
    return float(LogisticRegression(penalty=None).fit(lp[:, None], y).coef_[0, 0]), float(roc_auc_score(y, p))


qc = pd.read_csv(RES / "part3_qc_trainsets.csv")
curve = []
for p in POINTS:
    for m in ("sim", "gbm"):
        r = {"point": p, "model": m}
        for h in (24, 48, 72):
            v = pexit(m, p, h)
            ok = OK[h] & ~np.isnan(v)
            y = (Y[h] == 1).astype(int)
            r[f"brier{h}"] = float(((v - y) ** 2)[ok].mean())
            r[f"slope{h}"], r[f"C{h}"] = cal(v[ok], y[ok])
            if h == 24:
                r["bias24"] = float(v[ok].mean() - y[ok].mean())
                r["n24"] = int(ok.sum())
        q = qc[qc.point == p.replace("R0_Sb", "R0")]
        r["mimic_patients"], r["eicu_patients_mean"] = q.mimic_patients.mean(), q.eicu_patients.mean()
        r["eicu_hospitals_mean"] = q.eicu_hospitals.mean()
        curve.append(r)
pd.DataFrame(curve).to_csv(RES / "part3_curves.csv", index=False, encoding="utf-8-sig")


# 路径诊断（入 ICU 时点）
def aj_cif(t, typ, horizons=(24, 48, 72)):
    t, typ = np.asarray(t, float), np.asarray(typ, int)
    s, cif, curve_, out = 1.0, 0.0, [], {}
    for u in np.unique(t[typ > 0]):
        at = (t >= u).sum()
        d1, d2 = ((t == u) & (typ == 1)).sum(), ((t == u) & (typ == 2)).sum()
        cif += s * d1 / at
        s *= 1 - (d1 + d2) / at
        curve_.append((u, cif))
    for h in horizons:
        v = [c for u, c in curve_ if u <= h]
        out[h] = float(v[-1]) if v else 0.0
    return out


fr = pd.read_csv(RES / "part2_first_readiness.csv").set_index("model")
paths = []
for p in POINTS:
    k0 = SIM[p].reset_index()
    k0 = k0[k0.k == 0]
    fck = np.concatenate(k0.fck.to_numpy())
    end = np.concatenate(k0.path_end.to_numpy())
    ek = np.concatenate(k0.path_end_k.to_numpy())
    ok = np.isfinite(fck)
    cif = aj_cif(np.where(ok, fck, ek + 1), np.where(ok, 1, np.where(end == 0, 2, 0)))
    Tp = S.load_tables(HERE / ("work_var/P3_Sb" if p in ("Sb", "R0_Sb") else "work_var/P2_U1"))["P"]
    lh = np.repeat(Tp.loc[k0.stay_id, "adm_local_h"].to_numpy(), [len(x) for x in k0.path_end])
    hr = (np.floor(lh + ek + 1) % 24)[end == 1].astype(int)
    paths.append({"point": p, "n_stays": len(k0), **{f"sim_first_ready_{h}": cif[h] for h in cif},
                  **{f"obs_first_ready_{h}_U1": fr.loc["U1", f"obs_{h}"] for h in (24, 48, 72)},
                  "sim_night_exit": float(np.isin(hr, list(range(19, 24)) + list(range(7))).mean()),
                  "sim_icu_death": float((end == 0).mean())})
pd.DataFrame(paths).to_csv(RES / "part3_paths.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 240, "display.max_colwidth", 70)
print(C.round(4).to_string(index=False))
print(pd.DataFrame(curve).round(4).to_string(index=False))
print(pd.DataFrame(paths).round(3).to_string(index=False))
