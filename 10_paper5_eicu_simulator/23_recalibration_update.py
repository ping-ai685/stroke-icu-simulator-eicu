"""
第五篇 · 分析方案 v1.0 第 7 节：模型更新（单独标注，在原样结果之后报告）

唯一事先规定的更新：每个模块的截距和斜率重新校准。
  - 二分类模块（D1、D3a、D3b、P1a）：logit(p′) = a + b · logit(p)
  - 多分类模块（D2-0、D2 各状态、C1、P1b）：对每个非参照类别 j，log(p′_j / p′_ref) = a_j + b_j · log(p_j / p_ref)，
    经 softmax 输出（概率非负、和为 1）；参照类别 = 训练行中最常见的类别；参数用多项似然最大化估计
折外流程：主分析人群按医院分 5 折（种子 20261111，按医院病人数分层）。每一折只用 4 个训练折医院的观察行估计全部
校准参数；对测试折医院的病人重新运行完整模拟（1,000 次）；合并 5 折的折外预测后计算第 4 节的指标。
事件不足：某模块在训练折中事件数少于 50（多分类按最少的一类计）时，该折不更新这一模块，保留冻结参数，并记录。
C1 的观察行周末按 7 个起始星期平均后再估计。
输出：results/update_folds.csv（每折每模块是否更新与参数）、results/update_sims.pkl、results/update_summary.csv
"""
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch  # noqa: F401
from joblib import Parallel, delayed
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p5_frozen as PF  # noqa: E402
import p5_engine as PE  # noqa: E402
import final_lib as F  # noqa: E402
import simlib as S  # noqa: E402

WE, RES = HERE / "work_eicu", HERE / "results"
NSIM, NJOB, SEED, MIN_EVENTS = 1000, 16, 20261111, 50
ENG = {"D1": "D1", "D2-0": "D20", "D3a 不满足→满足": "D3a", "D3b 满足→不满足": "D3b", "C1 去向": "C1", "P1a 离开后去向": "P1a",
       "P1b": "P1b"}
DROP = ["R", "C", "CBP", "P", "M_lab", "M_evt", "M_ins"]


class Recal:
    """包装一个模块：先算原概率，再做截距与斜率重新校准。接口与引擎模块相同（proba(feats, n)、classes_）。"""

    def __init__(self, base, par):
        self.base, self.par, self.classes_ = base, par, base.classes_

    def proba(self, feats, n):
        p = np.clip(self.base.proba(feats, n), 1e-12, 1)
        return apply_par(p, self.par)


def apply_par(p, par):
    if par["kind"] == "binary":
        lp = np.log(p[:, 1] / p[:, 0])
        q = 1 / (1 + np.exp(-(par["a"] + par["b"] * lp)))
        return np.column_stack([1 - q, q])
    r = par["ref"]
    lo = np.log(p / p[:, [r]])
    z = np.zeros_like(lo)
    for j in range(p.shape[1]):
        if j != r:
            z[:, j] = par["a"][j] + par["b"][j] * lo[:, j]
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def fit_par(p, y_idx):
    p = np.clip(p, 1e-12, 1)
    K = p.shape[1]
    counts = np.bincount(y_idx, minlength=K)
    if K == 2:
        if min(counts) < MIN_EVENTS:
            return None, int(min(counts))
        lp = np.log(p[:, 1] / p[:, 0])

        def nll(t):
            q = np.clip(1 / (1 + np.exp(-(t[0] + t[1] * lp))), 1e-12, 1 - 1e-12)
            return -(y_idx * np.log(q) + (1 - y_idx) * np.log(1 - q)).sum()
        t = minimize(nll, [0.0, 1.0], method="L-BFGS-B").x
        return {"kind": "binary", "a": float(t[0]), "b": float(t[1])}, int(min(counts))
    if counts.min() < MIN_EVENTS:
        return None, int(counts.min())
    r = int(np.argmax(counts))
    lo = np.log(p / p[:, [r]])
    js = [j for j in range(K) if j != r]

    def nll(t):
        z = np.zeros_like(lo)
        for i, j in enumerate(js):
            z[:, j] = t[2 * i] + t[2 * i + 1] * lo[:, j]
        z -= z.max(1, keepdims=True)
        ls = z - np.log(np.exp(z).sum(1, keepdims=True))
        return -ls[np.arange(len(y_idx)), y_idx].sum()
    t = minimize(nll, np.tile([0.0, 1.0], len(js)), method="L-BFGS-B").x
    a, b = np.zeros(K), np.ones(K)
    for i, j in enumerate(js):
        a[j], b[j] = t[2 * i], t[2 * i + 1]
    return {"kind": "multi", "ref": r, "a": a.tolist(), "b": b.tolist()}, int(counts.min())


def module_rows(T, raw, hospitals):
    """训练医院的观察行：每个模块的原预测概率与结局（类别下标）。"""
    P = T["P"]
    ids = set(P.index[P.primary & P.hospitalid.isin(hospitals)])
    U = F.units(T)
    out = {}
    for name, (pick, mod) in raw.items():
        df, y = (T["PB"], T["PB"].y_post.to_numpy()) if name == "P1b" else (U[name][0], np.asarray(U[name][1]))
        sid = df.stay_id if "stay_id" in df else pd.Series(df.index, index=df.index)
        keep = sid.isin(ids).to_numpy()
        d = df[keep].drop(columns=[c for c in DROP if c in df.columns]).reset_index(drop=True)
        if name == "C1 去向":
            pr = 0
            for wd in range(7):
                d["weekend"] = ((wd + d.day_index) % 7) >= 5
                pr = pr + mod.proba(d) / 7
        else:
            pr = mod.proba(d)
        cl = list(mod.classes_)
        out[name] = (pr, np.array([cl.index(v) for v in y[keep]]))
    return out


def run_chunk(pars, tasks):
    fm, _, _, _ = PF.load("A")
    fm = dict(fm)
    fm["D2"] = dict(fm["D2"])
    for name, par in pars.items():
        if par is None:
            continue
        if name.startswith("D2（"):
            s = int(name[-2])
            fm["D2"][s] = Recal(fm["D2"][s], par)
        else:
            fm[ENG[name]] = Recal(fm[ENG[name]], par)
    T = S.load_tables(WE)
    P, H = T["P"], T["H"].set_index(["stay_id", "k"])
    out = []
    for sid, k in tasks:
        p, r = P.loc[sid], H.loc[(sid, k)]
        pat = {"age10": p.age10, "subtype": p.subtype, "reperf": p.reperf, "entry": p.entry, "intime": p.intime}
        start = {"k": k, "fstate": int(r.fstate), "met03": bool(r.met03), "run_h": int(r.run_h),
                 "ever_conf": bool(r.ever_conf), "first_conf_k": (k - r.h_since_conf) if bool(r.ever_conf) else np.nan,
                 "inter": bool(r.inter)}
        wd0 = np.random.default_rng([int(sid), int(k), 7]).integers(0, 7, NSIM)
        res = PE.simulate_fast_wk(pat, start, fm, NSIM, np.random.default_rng(int(sid) * 100 + k),
                                  skip_first_update=k > 0, wd0=wd0)
        o = {"stay_id": sid, "k": k}
        for h in [24, 48, 72]:
            pe = float(((res.end_type == "exit") & (res.end_k <= k + h - 1)).mean())
            pdd = float(((res.end_type == "death") & (res.end_k <= k + h - 1)).mean())
            o[f"p{h}"] = np.array([1 - pe - pdd, pe, pdd])
        out.append(o)
    return out


if __name__ == "__main__":
    t0 = time.time()
    T = S.load_tables(WE)
    P = T["P"]
    _, raw, _, _ = PF.load("A")
    hs = P[P.primary].groupby("hospitalid").size().sort_values(ascending=False)
    rng = np.random.default_rng(SEED)
    fold = {}
    for i in range(0, len(hs), 5):                       # 按病人数排序，每 5 家随机分到 5 折（按大小分层）
        block = hs.index[i:i + 5].to_numpy()
        for f, h in zip(rng.permutation(5)[:len(block)], block):
            fold[h] = int(f)
    A = pd.read_pickle(RES / "sim_A.pkl")
    prim = set(P.index[P.primary])
    all_tasks = [(s, k) for s, k in zip(A.stay_id, A.k) if s in prim]
    frows, sims = [], []
    for f in range(5):
        train_h = [h for h, v in fold.items() if v != f]
        test_ids = set(P.index[P.primary & P.hospitalid.isin([h for h, v in fold.items() if v == f])])
        rows = module_rows(T, raw, train_h)
        pars = {}
        for name, (pr, yi) in rows.items():
            par, nmin = fit_par(pr, yi)
            pars[name] = par
            frows.append({"fold": f, "module": name, "updated": par is not None, "min_class_events": nmin,
                          "params": None if par is None else {k: v for k, v in par.items() if k != "kind"}})
        tasks = [t for t in all_tasks if t[0] in test_ids]
        chunks = [tasks[i::NJOB] for i in range(NJOB)]
        r = Parallel(n_jobs=NJOB)(delayed(run_chunk)(pars, ch) for ch in chunks)
        sims += [o for ch in r for o in ch]
        print(f"第 {f + 1} 折：测试医院 {sum(v == f for v in fold.values())} 家，病人·时点 {len(tasks)}，"
              f"更新的模块 {sum(p is not None for p in pars.values())}/{len(pars)}，累计 {round(time.time() - t0)} 秒", flush=True)
    pd.DataFrame(frows).to_csv(RES / "update_folds.csv", index=False, encoding="utf-8-sig")
    U = pd.DataFrame(sims).set_index(["stay_id", "k"]).loc[all_tasks].reset_index()
    U.to_pickle(RES / "update_sims.pkl")
    bp = pickle.load(open(RES / "baselines.pkl", "rb"))
    gi = pd.Series(range(len(bp["tasks"])), index=pd.MultiIndex.from_tuples([tuple(t) for t in bp["tasks"]]))
    g24 = np.asarray(bp["GBM"][24])[gi.loc[all_tasks].to_numpy(), 1]
    a24 = A.set_index(["stay_id", "k"]).loc[all_tasks].p24.map(lambda v: v[1]).to_numpy()
    d = U[["stay_id", "k"]].join(P[["K", "died", "trunc", "censored", "hospitalid"]], on="stay_id")
    end = d.K <= d.k + 23
    y = (~d.died & ~d.trunc & ~d.censored & end).astype(int).to_numpy()
    ok = ~(d.censored & end).to_numpy()
    u24 = np.stack(U.p24)[:, 1]
    res = {}
    for nm, other in [("更新后 A − GBM", g24), ("更新后 A − 原样 A", a24)]:
        sa, sb = ((u24 - y) ** 2)[ok], ((other - y) ** 2)[ok]
        by = pd.DataFrame({"h": d.hospitalid[ok], "a": sa, "b": sb, "n": 1}).groupby("h").sum()
        rr = np.random.default_rng(SEED)
        hh = by.index.to_numpy()
        bb = [(lambda x: (x.a.sum() - x.b.sum()) / x.n.sum())(by.loc[rr.choice(hh, len(hh), replace=True)]) for _ in range(2000)]
        res[nm] = {"diff": sa.mean() - sb.mean(), "ci": np.percentile(bb, [2.5, 97.5]).tolist()}
    res["更新后 A 的 Brier"] = float(((u24 - y) ** 2)[ok].mean())
    res["更新后 A 的离开偏差"] = float(u24[ok].mean() - y[ok].mean())
    pd.Series(res).to_csv(RES / "update_summary.csv", encoding="utf-8-sig")
    print(res, flush=True)
