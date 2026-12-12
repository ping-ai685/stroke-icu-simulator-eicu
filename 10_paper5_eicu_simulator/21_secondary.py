"""
第五篇 · 分析方案 v1.0 第 5.1 节（其余次要指标）、5.2 节（模块层面）、第 6 节第 6 项（与未纳入医院的比较）

只用主分析的模拟结果（results/sim_*.pkl、baselines.pkl）与观察数据；不重新模拟。
5.1
  1 三类结局（仍在 ICU / 存活离开 / ICU 内死亡）在 24 / 48 / 72 小时的 Brier、校准截距与斜率；存活离开与死亡的 C 统计量
  2 校准偏差（离开）按时点与是否已确认达到转出条件
  3 剩余 ICU 时间：预测中位数的平均绝对误差（按终止方式）；80% 预测区间覆盖率（删失、截断者不进入）
  4 达到转出条件后到离开的时间：观察（首次确认的病人，从确认时刻起）对模拟（入 ICU 起点模拟路径中首次确认者）；
    Kaplan–Meier 中位数（死亡与删失按删失，只供与第四篇对照）；以死亡为竞争事件的累积发生率（24 / 48 / 72 小时）
  5 人群层面：首次确认达到转出条件的累积发生率（死亡为竞争事件）；确认后再次失去的比例；离开 ICU 的当地钟点分布；
    ICU 内死亡比例；各时点病情状态占比（只有观察值：第四篇引擎不输出路径中途的状态，见实施记录）
5.2  各模块在主分析人群观察行上的校准与区分度（C1 的周末按 7 个起始星期平均）
6.6  主分析 36 家医院与其余 140 家医院的可观察特征
输出：results/secondary_*.csv
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch  # noqa: F401
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import p5_frozen as PF  # noqa: E402
import final_lib as F  # noqa: E402
import simlib as S  # noqa: E402

RES = HERE / "results"
T = S.load_tables(HERE / "work_eicu")
P, H = T["P"], T["H"]
PRIM = set(P.index[P.primary])
HOR = [24, 48, 72]
sims = {c: pd.read_pickle(RES / f"sim_{c}.pkl") for c in ["A", "B"]}
bp = pickle.load(open(RES / "baselines.pkl", "rb"))


def cal(p, y):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    y = np.asarray(y, int)
    lp = np.log(p / (1 - p))
    if y.sum() < 10 or (1 - y).sum() < 10:
        return np.nan, np.nan, np.nan
    try:
        sl = LogisticRegression(penalty=None).fit(lp[:, None], y).coef_[0, 0]
        from statsmodels.api import GLM, families
        it = GLM(y, np.ones((len(y), 1)), family=families.Binomial(), offset=lp).fit().params[0]
    except Exception:                                   # 完全分离等情形
        it, sl = np.nan, np.nan
    return float(it), float(sl), float(roc_auc_score(y, p))


# ---------------------------------------------------------------------------
# 5.1 第 1–3 项
# ---------------------------------------------------------------------------
D = sims["A"][["stay_id", "k"]].join(P[["K", "T", "died", "trunc", "censored", "primary"]], on="stay_id")
D = D.merge(H[["stay_id", "k", "ever_conf"]], on=["stay_id", "k"])
preds = {c: {h: np.stack(sims[c][f"p{h}"]) for h in HOR} for c in ["A", "B"]}
preds.update({nm: {h: np.asarray(bp[nm][h]) for h in HOR} for nm in ["GBM", "LR", "GRU"]})
m = D.primary.to_numpy()
rows = []
for h in HOR:
    end = (D.K <= D.k + h - 1).to_numpy()
    y = np.select([~D.died & ~D.trunc & ~D.censored & end, D.died & end], [1, 2], default=0)
    ok = m & ~(D.censored.to_numpy() & end)
    for nm, pr in preds.items():
        p = pr[h][ok]
        yy = y[ok]
        Y = np.eye(3)[yy]
        r = {"h": h, "model": nm, "n": int(ok.sum()), "brier_3class": float(((p - Y) ** 2).sum(1).mean())}
        for j, lab in [(0, "stay"), (1, "exit"), (2, "death")]:
            it, sl, c = cal(p[:, j], yy == j)
            r.update({f"{lab}_brier": float(((p[:, j] - (yy == j)) ** 2).mean()), f"{lab}_bias": float(p[:, j].mean() - (yy == j).mean()),
                      f"{lab}_cal_int": it, f"{lab}_cal_slope": sl, f"{lab}_C": c})
        rows.append(r)
pd.DataFrame(rows).to_csv(RES / "secondary_three_class.csv", index=False, encoding="utf-8-sig")
bias = []
for h in HOR:
    end = (D.K <= D.k + h - 1).to_numpy()
    y = (~D.died & ~D.trunc & ~D.censored & end).to_numpy()
    ok = m & ~(D.censored.to_numpy() & end)
    for grp, g in [("全部", ok), ("未确认", ok & ~D.ever_conf.to_numpy()), ("已确认", ok & D.ever_conf.to_numpy())]:
        for k in ["合并", 0, 24, 48, 72]:
            gg = g & ((D.k == k).to_numpy() if k != "合并" else True)
            bias.append({"h": h, "group": grp, "k": k, "n": int(gg.sum()), "observed": float(y[gg].mean()),
                         **{f"pred_{nm}": float(preds[nm][h][gg, 1].mean()) for nm in preds}})
pd.DataFrame(bias).to_csv(RES / "secondary_exit_bias.csv", index=False, encoding="utf-8-sig")
rem = []
for c in ["A", "B"]:
    q = np.stack(sims[c].rem_q)
    obs = (D["T"] - D.k).to_numpy()
    ok = m & ~D.censored.to_numpy() & ~D.trunc.to_numpy()
    for typ, tm in [("存活离开", ~D.died.to_numpy()), ("ICU 内死亡", D.died.to_numpy())]:
        g = ok & tm
        rem.append({"model": c, "termination": typ, "n": int(g.sum()),
                    "MAE_median_h": float(np.abs(q[g, 1] - obs[g]).mean()),
                    "coverage_80pct": float(((obs[g] >= q[g, 0]) & (obs[g] <= q[g, 2])).mean())})
pd.DataFrame(rem).to_csv(RES / "secondary_remaining_time.csv", index=False, encoding="utf-8-sig")


# ---------------------------------------------------------------------------
# 5.1 第 4–5 项：达到转出条件后到离开、人群层面
# ---------------------------------------------------------------------------
def km_median(t, ev):
    t, ev = np.asarray(t, float), np.asarray(ev, bool)
    order = np.argsort(t)
    t, ev = t[order], ev[order]
    s, n = 1.0, len(t)
    for i, ti in enumerate(t):
        if ev[i]:
            s *= 1 - 1 / (n - i)
            if s <= 0.5:
                return float(ti)
    return np.nan


def aj_cif(t, typ, horizons):
    """typ：1 = 关心的事件，2 = 竞争事件，0 = 删失。返回各时点累积发生率。"""
    t, typ = np.asarray(t, float), np.asarray(typ, int)
    times = np.unique(t[typ > 0])
    s, cif, out = 1.0, 0.0, {}
    curve = []
    for u in times:
        at = (t >= u).sum()
        d1, d2 = ((t == u) & (typ == 1)).sum(), ((t == u) & (typ == 2)).sum()
        cif += s * d1 / at
        s *= 1 - (d1 + d2) / at
        curve.append((u, cif))
    for h in horizons:
        v = [c for u, c in curve if u <= h]
        out[h] = float(v[-1]) if v else 0.0
    return out


Hp = H[H.stay_id.isin(PRIM)]
fc = Hp[Hp.confirmed_now].groupby("stay_id").k.min()
pp = P.loc[list(PRIM)]
obs_ready_T = pp["T"].reindex(fc.index) - fc
obs_type = np.where(pp.loc[fc.index].end_type.eq("exit") & ~pp.loc[fc.index].trunc, 1,
                    np.where(pp.loc[fc.index].died, 2, 0))
k0 = sims["A"][(sims["A"].k == 0) & sims["A"].stay_id.isin(PRIM)]
paths = {key: np.concatenate([p_[key] for p_ in k0.path]) for key in ["end_k", "end", "fck", "post"]}
okp = np.isfinite(paths["fck"])
sim_T = paths["end_k"][okp] + 1 - paths["fck"][okp]
sim_type = np.select([paths["end"][okp] == 1, paths["end"][okp] == 0], [1, 2], default=0)
r2e = {"观察：首次确认的病人数": int(len(fc)), "观察：KM 中位数（小时，第四篇口径）": km_median(obs_ready_T, obs_type == 1),
       "模拟：首次确认的路径比例": float(okp.mean()), "模拟：KM 中位数（小时，第四篇口径）": km_median(sim_T, sim_type == 1),
       **{f"观察：确认后 {h} 小时内存活离开（死亡为竞争事件）": v for h, v in aj_cif(obs_ready_T, obs_type, HOR).items()},
       **{f"模拟：确认后 {h} 小时内存活离开（死亡为竞争事件）": v for h, v in aj_cif(sim_T, sim_type, HOR).items()}}
# 首次确认达到转出条件的累积发生率（从入 ICU 起，死亡为竞争事件；离开而未确认、删失按删失）
t_first = fc.reindex(pp.index)
obs_t = np.where(t_first.notna(), t_first, pp["T"])
obs_typ = np.where(t_first.notna(), 1, np.where(pp.died, 2, 0))
sim_first = np.where(okp_all := np.isfinite(paths["fck"]), paths["fck"], paths["end_k"] + 1)
sim_typ = np.where(okp_all, 1, np.where(paths["end"] == 0, 2, 0))
pop = {**{f"观察：入 ICU 后 {h} 小时内首次确认": v for h, v in aj_cif(obs_t, obs_typ, HOR).items()},
       **{f"模拟：入 ICU 后 {h} 小时内首次确认": v for h, v in aj_cif(sim_first, sim_typ, HOR).items()}}
rel = np.array([r_ for r_ in k0.relapse])
g = Hp.groupby("stay_id")
obs_relapse = []
for sid, x in g:
    if not x.ever_conf.any():
        continue
    after = x[x.ever_conf]
    run = (~after.met03).astype(int).groupby((after.met03 != after.met03.shift()).cumsum()).cumsum()
    obs_relapse.append(bool((run >= 6).any()))
pop.update({"观察：确认后至少一次连续 ≥ 6 小时不满足的病人比例": float(np.mean(obs_relapse)),
            "模拟：同上（路径比例）": float(rel[:, 0].sum() / max(rel[:, 1].sum(), 1)),
            "观察：ICU 内死亡比例（入 ICU 时点，720 小时内）": float(pp.died.mean()),
            "模拟：ICU 内死亡比例": float((paths["end"] == 0).mean())})
obs_exit_h = ((pp.adm_local_h + pp["T"]) % 24)[(pp.end_type == "exit") & ~pp.trunc].astype(int)
lh = np.repeat(pp.loc[k0.stay_id, "adm_local_h"].to_numpy(), [len(p_["end_k"]) for p_ in k0.path])
sim_exit_h = (np.floor(lh + paths["end_k"] + 1) % 24)[paths["end"] == 1].astype(int)
clock = pd.DataFrame({"hour": range(24), "observed_pct": np.bincount(obs_exit_h, minlength=24) / len(obs_exit_h) * 100,
                      "simulated_pct": np.bincount(sim_exit_h, minlength=24) / len(sim_exit_h) * 100}).round(2)
clock.to_csv(RES / "secondary_exit_clock.csv", index=False, encoding="utf-8-sig")
pop["观察：晚 7 点至早 7 点离开的比例"] = float(obs_exit_h.isin(list(range(19, 24)) + list(range(7))).mean())
pop["模拟：晚 7 点至早 7 点离开的比例"] = float(np.isin(sim_exit_h, list(range(19, 24)) + list(range(7))).mean())
states = Hp[Hp.k.isin([6, 24, 48, 72])].groupby("k").fstate.value_counts(normalize=True).unstack().round(3)
states.to_csv(RES / "secondary_state_occupancy_observed.csv", encoding="utf-8-sig")
pd.Series({**r2e, **pop}).to_csv(RES / "secondary_readiness_population.csv", encoding="utf-8-sig")

# ---------------------------------------------------------------------------
# 5.2 模块层面（观察行，主分析人群）
# ---------------------------------------------------------------------------
fm, raw, rec, _ = PF.load("A")
units = F.units(T)
DROP = ["R", "C", "CBP", "P", "M_lab", "M_evt", "M_ins"] + [c for c in H.columns if "_S" in c or c.startswith("N_")]
mod_rows = []
for name, (pick, mod) in raw.items():
    if name == "P1b":
        df, y = T["PB"], T["PB"].y_post.to_numpy()
    else:
        df, y = units[name][0], np.asarray(units[name][1])
    sid = df.stay_id if "stay_id" in df else pd.Series(df.index, index=df.index)
    keep = sid.isin(PRIM).to_numpy()
    d = df[keep].drop(columns=[c for c in DROP if c in df.columns]).reset_index(drop=True)
    yy = y[keep]
    if "weekend" in getattr(mod, "formula", "") or name == "C1 去向":
        pr = 0
        for wd in range(7):
            d["weekend"] = ((wd + d.day_index) % 7) >= 5
            pr = pr + mod.proba(d) / 7
    else:
        pr = mod.proba(d)
    classes = list(mod.classes_)
    for j, c in enumerate(classes):
        if len(classes) == 2 and j == 0:
            continue
        it, sl, cc = cal(pr[:, j], yy == c)
        mod_rows.append({"module": name, "algorithm": pick, "class": c, "rows": int(len(yy)), "observed": float((yy == c).mean()),
                         "predicted": float(pr[:, j].mean()), "cal_intercept": it, "cal_slope": sl, "C": cc})
pd.DataFrame(mod_rows).to_csv(RES / "secondary_modules.csv", index=False, encoding="utf-8-sig")

# ---------------------------------------------------------------------------
# 6.6 主分析医院与未纳入医院
# ---------------------------------------------------------------------------
coh = pd.read_csv(ROOT / "07_paper2_eicu/cohort/patient_level_cohort.csv").set_index("patientunitstayid")
X = P.join(coh[["numbedscategory", "teachingstatus", "region", "unittype", "gender", "stroke_subtype"]])
X["group"] = np.where(X.hospitalid.isin(set(P.hospitalid[P.primary])), "主分析 36 家", "其余 140 家")
cmp = []
for grp, g in X.groupby("group"):
    r = {"group": grp, "hospitals": g.hospitalid.nunique(), "patients": len(g), "age_median": g.age_at_adm_capped.median(),
         "female_pct": 100 * (g.gender == "Female").mean(), "ICU_LOS_median_h": g["T"].median(),
         "ICU_death_pct": 100 * g.died.mean(), "reperf_in_AIS_pct": 100 * g.loc[g.subtype == "AIS", "reperfusion"].mean()}
    for col in ["stroke_subtype", "entry", "unittype", "numbedscategory", "teachingstatus", "region"]:
        for v, p_ in g[col].fillna("缺失").value_counts(normalize=True).items():
            r[f"{col}={v}"] = round(100 * p_, 1)
    cmp.append(r)
pd.DataFrame(cmp).set_index("group").T.to_csv(RES / "secondary_included_vs_excluded.csv", encoding="utf-8-sig")
print(pd.DataFrame(rows)[["h", "model", "exit_brier", "exit_bias", "exit_cal_slope", "exit_C", "death_C"]].round(3).to_string())
print(pd.DataFrame(rem).round(3).to_string())
print(pd.Series({**r2e, **pop}).round(3).to_string())
print(pd.DataFrame(mod_rows).round(3).to_string())
