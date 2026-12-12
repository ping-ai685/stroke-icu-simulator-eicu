"""
第五篇 · 分析方案 v1.0 第 2.2 节（简化方案的重建）与第 5.3 节（次要比较：模拟器 A 对简化 A / B / C）

重建：与第四篇 54_ablations.py 的 build_abl 相同——用第四篇保存的算法选择结果（abl_sel_*.pkl），只重新拟合变化了的
模块；不变的模块用 p5_frozen 同样的方式取得（弹性网写回冻结参数，其余与冻结文件核对）。不重新选择算法。
核对（方案 2.2：简化方案没有冻结文件，重建两次预测一致）：每个简化方案重建两次，在 MIMIC 时间验证集观察行上，
变化了的 ICU 内模块（C1、D3a、D3b）预测最大差 ≤ 1e-6。简化 A 的 P1a 为弹性网（saga 未固定种子），只影响离开后阶段，
单独报告其差，不影响 ICU 内终点。
eICU：主分析人群四个时点，模拟 1,000 次；简化 C 的起始状态按第四篇规则处理（确认后 met03 记为满足，never_lose）。
次要比较：主要终点与关键次要终点，A − 简化方案，按医院整群自助法 2,000 次。
输出：results/abl_{A,B,C}.pkl、results/ablation_summary.csv
"""
import importlib.util
import pickle
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch  # noqa: F401
from joblib import Parallel, delayed

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p5_frozen as PF  # noqa: E402
import p5_engine as PE  # noqa: E402
import final_lib as F  # noqa: E402
import simlib as S  # noqa: E402

_sp = importlib.util.spec_from_file_location("abl54", PF.P4 / "54_ablations.py")
A54 = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(A54)
WE, RES = HERE / "work_eicu", HERE / "results"
NSIM, NJOB, SEED = 1000, 16, 20261111
_C = {}


def build(abl):
    T = A54.tables(abl)
    fm, raw = F.build("A", T)
    keep = {n: v for n, v in raw.items() if n not in A54.ABL[abl]["units"]}   # 要重新拟合的模块不与冻结文件核对
    PF._restore_and_check(keep, tempfile.mkdtemp(prefix="p5abl_"))     # 不变的模块：冻结参数
    sel = pickle.load(open(PF.WORK / f"abl_sel_{abl}.pkl", "rb"))
    split = T["P"].int_split
    U = A54.units(T)
    for name, (formula, extra) in A54.ABL[abl]["units"].items():
        if name == "P1b":
            d = T["PB"][T["PB"].stay_id.map(split).isin(F.DEV)].reset_index(drop=True)
            spec = {"L2": sel["P1b"]["mode_params"]["L2"], "L3": sel["P1b"]["mode_params"]["L3"]}
            fm["P1b"] = A54.fit_changed(sel["P1b"]["pick"], spec, formula, extra, False, d, d.y_post.to_numpy())
            continue
        df, y, _, mono = U[name]
        s = df.stay_id.map(split) if "stay_id" in df else df.index.map(split)
        m = np.asarray(pd.Series(np.asarray(s)).isin(F.DEV))
        fm[F.ENGINE_KEY[name]] = A54.fit_changed(sel[name]["pick"], sel[name]["spec"], formula, extra, mono,
                                                 df[m].reset_index(drop=True), np.asarray(y)[m])
    return fm, T


def eicu_tables(abl):
    T = S.load_tables(WE)
    if abl == "C":
        H = T["H"]
        H.loc[H.ever_conf.astype(bool), "met03"] = True
    return T


def run_chunk(abl, tasks):
    if abl not in _C:
        _C[abl] = (build(abl)[0], eicu_tables(abl))
    fm, T = _C[abl]
    P, H = T["P"], T["H"].set_index(["stay_id", "k"])
    out = []
    for sid, k in tasks:
        p, r = P.loc[sid], H.loc[(sid, k)]
        pat = {"age10": p.age10, "subtype": p.subtype, "reperf": p.reperf, "entry": p.entry, "intime": p.intime}
        start = {"k": k, "fstate": int(r.fstate), "met03": bool(r.met03), "run_h": int(r.run_h),
                 "ever_conf": bool(r.ever_conf), "first_conf_k": (k - r.h_since_conf) if bool(r.ever_conf) else np.nan,
                 "inter": bool(r.inter)}
        wd0 = np.random.default_rng([int(sid), int(k), 7]).integers(0, 7, NSIM)
        res = PE.simulate_fast_wk(pat, start, fm, NSIM, np.random.default_rng(int(sid) * 100 + k), skip_first_update=k > 0,
                                  never_lose=A54.ABL[abl]["never_lose"], wd0=wd0)
        o = {"stay_id": sid, "k": k}
        for h in [24, 48, 72]:
            pe = float(((res.end_type == "exit") & (res.end_k <= k + h - 1)).mean())
            pdd = float(((res.end_type == "death") & (res.end_k <= k + h - 1)).mean())
            o[f"p{h}"] = np.array([1 - pe - pdd, pe, pdd])
        if k == 0:
            o["los"] = np.bincount(np.minimum(res.end_k.to_numpy() + 1, 720), minlength=721)
            o["path_end"] = res.end_type.map({"death": 0, "exit": 1, "censor": 2}).to_numpy().astype(np.int8)
            o["path_end_k"] = res.end_k.to_numpy().astype(np.int16)
        out.append(o)
    return out


def check_twice(abl):
    """重建两次，变化了的 ICU 内模块在 MIMIC 时间验证集观察行上预测相同。"""
    a, T = build(abl)
    b, _ = build(abl)
    Hd = T["H"][T["H"].stay_id.map(T["P"].int_split) == "test"].head(20000)
    feats = {c: Hd[c].to_numpy() for c in Hd.columns}
    feats["conf_cat#idx"] = np.where(Hd.h_since_conf.isna(), 0, 1 + np.digitize(Hd.h_since_conf.fillna(0), [6, 24, 72]))
    out = {}
    for key in ["C1", "D3a", "D3b", "D1"]:
        out[key] = float(np.abs(a[key].proba(feats, len(Hd)) - b[key].proba(feats, len(Hd))).max())
    return out


if __name__ == "__main__":
    T0 = S.load_tables(WE)
    P = T0["P"]
    A = pd.read_pickle(RES / "sim_A.pkl")
    prim = set(P.index[P.primary])
    tasks = [(s, k) for s, k in zip(A.stay_id, A.k) if s in prim]
    import os
    rows = []
    for abl in os.environ.get("ABLS", "A,B,C").split(","):
        t0 = time.time()
        chk = check_twice(abl)
        print(abl, "重建两次 ICU 内模块预测最大差", chk, flush=True)
        if max(chk.values()) > 1e-6:
            raise SystemExit(f"简化 {abl} 两次重建不一致，停止")
        chunks = [tasks[i::NJOB] for i in range(NJOB)]
        r = Parallel(n_jobs=NJOB)(delayed(run_chunk)(abl, ch) for ch in chunks)
        sims = pd.DataFrame([o for ch in r for o in ch]).set_index(["stay_id", "k"]).loc[tasks].reset_index()
        sims.to_pickle(RES / f"abl_{abl}.pkl")
        d = sims[["stay_id", "k"]].join(P[["K", "died", "trunc", "censored", "hospitalid"]], on="stay_id")
        end = d.K <= d.k + 23
        y = (~d.died & ~d.trunc & ~d.censored & end).astype(int)
        ok = ~(d.censored & end)
        pa = A.set_index(["stay_id", "k"]).loc[tasks].p24.map(lambda v: v[1]).to_numpy()
        pb = np.stack(sims.p24)[:, 1]
        sa, sb = ((pa - y) ** 2)[ok], ((pb - y) ** 2)[ok]
        by = pd.DataFrame({"h": d.hospitalid[ok], "a": sa, "b": sb, "n": 1}).groupby("h").sum()
        rng = np.random.default_rng(SEED)
        hs = by.index.to_numpy()
        bb = [(lambda x: (x.a.sum() - x.b.sum()) / x.n.sum())(by.loc[rng.choice(hs, len(hs), replace=True)]) for _ in range(2000)]
        rows.append({"ablation": A54.ABL[abl]["label"], "brier_A": sa.mean(), "brier_ablation": sb.mean(),
                     "A_minus_ablation": sa.mean() - sb.mean(), "ci_lo": np.percentile(bb, 2.5), "ci_hi": np.percentile(bb, 97.5),
                     "rebuild_check": chk, "seconds": round(time.time() - t0)})
        print(rows[-1], flush=True)
        pd.to_pickle(rows[-1], RES / f"abl_row_{abl}.pkl")
    allrows = [pd.read_pickle(RES / f"abl_row_{a}.pkl") for a in "ABC" if (RES / f"abl_row_{a}.pkl").exists()]
    pd.DataFrame(allrows).to_csv(RES / "ablation_summary.csv", index=False, encoding="utf-8-sig")
