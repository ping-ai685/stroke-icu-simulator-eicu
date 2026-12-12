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

# 4.3 停留时间分布
k0 = sims["A"].k == 0
grid = np.arange(721)


def km_cdf(Tobs, event, cens_time_cap=720):
    """Kaplan–Meier 的 F(t)，t = 0 … 720（整小时）。Tobs：整小时（向上取整，截断者为 720 且 event = False）。"""
    S_, F = 1.0, np.zeros(721)
    tt = np.asarray(Tobs)
    ev = np.asarray(event)
    for t in range(1, 721):
        at_risk = (tt >= t).sum()
        d = ((tt == t) & ev).sum()
        if at_risk > 0:
            S_ *= 1 - d / at_risk
        F[t] = 1 - S_
    return F


def wdist(pop_mask, cfg, upto=720):
    ids = set(P.index[pop_mask])
    s = sims[cfg][k0 & sims[cfg].stay_id.isin(ids)]
    end = np.concatenate([p["end_k"] for p in s.path]).astype(int) + 1
    typ = np.concatenate([p["end"] for p in s.path])
    Fs = np.array([((end <= t) & (typ != 2)).mean() for t in grid])
    pp = P.loc[list(ids)]
    Tobs = np.where(pp.trunc, 720, np.minimum(np.ceil(pp["T"]), 720)).astype(int)
    ev = (pp.died | (pp.end_type == "exit")) & ~pp.trunc
    Fo = km_cdf(Tobs, ev.to_numpy())
    return float(np.abs(Fs[:upto] - Fo[:upto]).sum()), Fs, Fo


W = {}
for pop, mask in [("主分析人群", P.primary), ("扩展人群", P.extended)]:
    for cfg in ["A", "B"]:
        W[f"{pop} 模拟器 {cfg}：0–720 小时"] = round(wdist(mask, cfg)[0], 2)
        W[f"{pop} 模拟器 {cfg}：0–72 小时"] = round(wdist(mask, cfg, 72)[0], 2)

# 基线 0–72 小时分布（入 ICU 时点，逐小时风险累积）
dev = BL.LMROW[BL.LMROW.isplit.isin(__import__("final_lib").DEV)].reset_index(drop=True)
base = PF.load_baselines(dev)
H2 = H.copy()
H2["resp"], H2["pressor"] = H2.R, H2.C
COLS = ["stay_id", "k", "K", "trunc", "died", "fstate", "met03", "run_h", "ever_conf", "h_since_conf", "conf_cat", "inter",
        "resp", "pressor", "clock_block", "day_index", "age10", "subtype"]
for pop, mask in [("主分析人群", P.primary), ("扩展人群", P.extended)]:
    ids = set(P.index[mask])
    lm = H2.loc[H2.k.eq(0) & H2.stay_id.isin(ids), COLS].reset_index(drop=True)
    pp = P.loc[lm.stay_id]
    Tobs = np.where(pp.trunc, 720, np.minimum(np.ceil(pp["T"]), 720)).astype(int)
    Fo = km_cdf(Tobs, ((pp.died | (pp.end_type == "exit")) & ~pp.trunc).to_numpy())
    for nm in ["GBM", "LR"]:
        acc = np.zeros(72)
        for d in range(7):
            lm["weekend"] = ((d + lm.day_index) % 7) >= 5
            Rp = BL.hazard_rows(lm, predict=True)
            hz = SL.expand(base[nm].proba(Rp), base[nm].classes_, [0, 1, 2]).reshape(len(lm), 72, 3)
            surv = np.cumprod(np.concatenate([np.ones((len(lm), 1)), hz[:, :-1, 0]], 1), 1)
            acc += (np.cumsum(surv * (hz[:, :, 1] + hz[:, :, 2]), 1)).mean(0) / 7
        W[f"{pop} 直接基线 {nm}：0–72 小时"] = round(float(np.abs(np.concatenate([[0], acc[:71]]) - Fo[:72]).sum()), 2)


# ---------------------------------------------------------------------------
# 6 跨医院异质性
# ---------------------------------------------------------------------------
def cal_int_slope(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    lp = np.log(p / (1 - p))
    if y.sum() < 10 or (1 - y).sum() < 10 or np.std(lp) < 1e-9:
        return np.nan, np.nan
    sl = LogisticRegression(penalty=None).fit(lp[:, None], y).coef_[0, 0]
    # 校准截距：以 logit(p) 为偏移量的截距（calibration-in-the-large，logit 尺度）
    from statsmodels.api import GLM, families
    it = GLM(y, np.ones((len(y), 1)), family=families.Binomial(), offset=lp).fit().params[0]
    return float(it), float(sl)


def hosp_metrics(q, rng):
    y = (q.y24 == 1).to_numpy().astype(int)
    pa, pg = q.A24_exit.to_numpy(), q.GBM24_exit.to_numpy()
    def stats(idx):
        return np.array([((pa[idx] - y[idx]) ** 2).mean() - ((pg[idx] - y[idx]) ** 2).mean(), pa[idx].mean() - y[idx].mean()])
    est = stats(np.arange(len(y)))
    groups = q.stay_id.to_numpy()
    u = np.unique(groups)
    pos = {g: np.where(groups == g)[0] for g in u}
    bs = np.array([stats(np.concatenate([pos[g] for g in rng.choice(u, len(u), replace=True)])) for _ in range(1000)])
    it, sl = cal_int_slope(pa, y)
    return {"n_patients": len(u), "n_person_times": len(y), "brier_A": float(((pa - y) ** 2).mean()),
            "diff_A_GBM": est[0], "var_diff": bs[:, 0].var(ddof=1), "cal_bias": est[1], "var_bias": bs[:, 1].var(ddof=1),
            "cal_intercept": it, "cal_slope": sl}


def reml(yi, vi):
    yi, vi = np.asarray(yi, float), np.asarray(vi, float)
    ok = np.isfinite(yi) & np.isfinite(vi) & (vi > 0)
    yi, vi = yi[ok], vi[ok]
    k = len(yi)
    def nll(tau2):
        w = 1 / (vi + tau2)
        mu = (w * yi).sum() / w.sum()
        return 0.5 * (np.log(vi + tau2).sum() + np.log(w.sum()) + (w * (yi - mu) ** 2).sum())
    tau2 = minimize_scalar(nll, bounds=(0, max(1e-12, 10 * np.var(yi) + 1e-6)), method="bounded").x
    w = 1 / (vi + tau2)
    mu, se = (w * yi).sum() / w.sum(), np.sqrt(1 / w.sum())
    q = tdist.ppf(0.975, max(k - 2, 1))
    return {"k": k, "pooled": mu, "ci": [mu - norm.ppf(0.975) * se, mu + norm.ppf(0.975) * se], "tau": np.sqrt(tau2),
            "pi": [mu - q * np.sqrt(tau2 + se ** 2), mu + q * np.sqrt(tau2 + se ** 2)]}


rng = np.random.default_rng(SEED)
HM = []
for h_, q in P1.groupby("hospitalid"):
    m = hosp_metrics(q, rng)
    m["hospitalid"] = h_
    HM.append(m)
HM = pd.DataFrame(HM)
HM["reported_individually"] = HM.n_patients >= 20
HM.to_csv(RES / "primary_hospital_metrics.csv", index=False, encoding="utf-8-sig")
META = {"A − GBM": reml(HM.diff_A_GBM, HM.var_diff), "校准偏差（模拟器 A）": reml(HM.cal_bias, HM.var_bias)}
for nm, col in [("校准截距", "cal_intercept"), ("校准斜率", "cal_slope")]:
    v = HM[col].to_numpy()
    rngb = np.random.default_rng(SEED + 7)
    var = []
    for h_, q in P1.groupby("hospitalid"):
        if not np.isfinite(HM.loc[HM.hospitalid == h_, col].iloc[0]):
            var.append(np.nan)
            continue
        u = q.stay_id.unique()
        vals = []
        for _ in range(200):
            qq = pd.concat([q[q.stay_id == g] for g in rngb.choice(u, len(u), replace=True)])
            vals.append(cal_int_slope(qq.A24_exit.to_numpy(), (qq.y24 == 1).to_numpy().astype(int))[0 if nm == "校准截距" else 1])
        var.append(np.nanvar(vals, ddof=1))
    META[f"{nm}（模拟器 A）"] = reml(v, var)
    META[f"{nm}（模拟器 A）"]["不可估计的医院数"] = int((~np.isfinite(v)).sum())

pd.DataFrame(R).to_csv(RES / "primary_endpoint.csv", index=False, encoding="utf-8-sig")
pickle.dump({"comparison": comp, "wasserstein": W, "meta": META}, open(RES / "primary_summary.pkl", "wb"))
pd.set_option("display.width", 200)
print(pd.DataFrame(R).pivot_table(index="model", columns="k", values="brier").round(4).to_string())
for k_, v in comp.items():
    print(k_, ":", v)
for k_, v in W.items():
    print(k_, ":", v)
for k_, v in META.items():
    print(k_, ":", {a: (np.round(b, 4).tolist() if isinstance(b, (list, np.ndarray)) else (round(b, 4) if isinstance(b, float) else b)) for a, b in v.items()})
