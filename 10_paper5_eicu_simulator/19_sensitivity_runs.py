"""
第五篇 · 分析方案 v1.0 第 8.1 节：映射相关的敏感性分析（S2–S13；S1 另见 20_s1_no_sdu_chaining.py）

每项敏感性分析：在主分析的数据表上只改映射表第 11 节规定的那一处，重新推导受影响的输入，再对主分析人群
（0 / 24 / 48 / 72 小时）重新模拟模拟器 A（1,000 次）并重算直接基线 GBM。报告（方案 8.1）：
主要终点（24 小时存活离开 Brier，A 与 GBM）、主要比较之差及按医院整群自助法 95% 区间、24 小时离开的校准偏差。
不改变主分析结论。

变体：
  S2p / S2m  钟点偏移 +1 / −1 小时（clock_block、day_index、合成入科时刻）
  S3wd / S3we  周末全部按工作日 / 全部按周末（引擎 wk_const；基线同样取常数）
  S4  N_unk → N_unk_S4         S5  N_drop → N_drop_S5
  S6  C、CBP、N_sed、M_ins → *_S6（桥接 12 小时）
  S8  M_evt → M_evt_S8         S9  R、M_evt、M_ins → *_S9          S10 R、M_evt、M_ins → *_S10
  S11 / S12  P → P_S11 / P_S12，同时再灌注（固定输入）→ reperf_S11 / reperf_S12
  S13 R → R_S13（锁定后、看结果前增加，见实施记录）
转出条件改变时，met03 及其派生输入（run_h、confirmed_now、ever_conf、h_since_conf）用 p5lib.derive_readiness 重新推导。
用法：.venv/bin/python 10_paper5_eicu_simulator/19_sensitivity_runs.py S13 S2p ...（不给参数则全部按顺序运行）
输出：work_var/<变体>/（个体层面）；results/sens_<变体>.pkl；results/sensitivity_summary.csv（追加）
"""
import os
import pickle
import shutil
import sys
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
import p5lib as L5  # noqa: E402
import baseline_lib as BL  # noqa: E402
import final_lib as F  # noqa: E402
import simlib as S  # noqa: E402

WE, WV, RES = HERE / "work_eicu", HERE / "work_var", HERE / "results"
NSIM, NJOB, SEED = 1000, 16, 20261111
ORDER = ["S13", "S2p", "S2m", "S3wd", "S3we", "S4", "S5", "S6", "S8", "S9", "S10", "S11", "S12"]
SPEC = {
    "S2p": {"offset": 1}, "S2m": {"offset": -1}, "S3wd": {"wk": False}, "S3we": {"wk": True},
    "S4": {"cols": {"N_unk": "N_unk_S4"}}, "S5": {"cols": {"N_drop": "N_drop_S5"}},
    "S6": {"cols": {"C": "C_S6", "CBP": "CBP_S6", "N_sed": "N_sed_S6", "M_ins": "M_ins_S6"}},
    "S8": {"cols": {"M_evt": "M_evt_S8"}},
    "S9": {"cols": {"R": "R_S9", "M_evt": "M_evt_S9", "M_ins": "M_ins_S9"}},
    "S10": {"cols": {"R": "R_S10", "M_evt": "M_evt_S10", "M_ins": "M_ins_S10"}},
    "S11": {"cols": {"P": "P_S11"}, "reperf": "reperf_S11"}, "S12": {"cols": {"P": "P_S12"}, "reperf": "reperf_S12"},
    "S13": {"cols": {"R": "R_S13"}},
}
_C = {}


def build_variant(name):
    sp = SPEC[name]
    P = pd.read_pickle(WE / "v1_patients.pkl")
    H = pd.read_pickle(WE / "v1_hourly.pkl")
    if "cols" in sp:
        for a, b in sp["cols"].items():
            H[a] = H[b]
        N = H.N_unk | H.N_drop | H.N_sed | H.N_rass | H.N_seiz
        M = H.M_lab | H.M_evt | H.M_ins
        H["met03"] = ~(H.R | H.C | N | M | H.CBP | H.P)
        parts = []
        for sid, g in H.groupby("stay_id", sort=False):
            d = L5.derive_readiness(g.met03.to_numpy())
            parts.append(pd.DataFrame({k: d[k] for k in ["run_h", "confirmed_now", "ever_conf", "h_since_conf"]}, index=g.index))
        pp = pd.concat(parts)
        for c in pp.columns:
            H[c] = pp[c]
        H["y_met_next"] = H.groupby("stay_id").met03.shift(-1)
    if "reperf" in sp:
        P["reperfusion"] = P[sp["reperf"]].astype(bool)
        H["reperfusion"] = H.stay_id.map(P.reperfusion)
    if "offset" in sp:
        P["offset_h"] = P.offset_h + sp["offset"]
        P["adm_local_h"] = (P.adm_utc_h + P.offset_h) % 24
        P["intime"] = pd.Timestamp("2000-01-03") + pd.to_timedelta(P.adm_local_h, unit="h")
        lt = H.stay_id.map(P.adm_local_h) + H.k
        H["clock_block"] = (np.floor(lt) % 24 // 4).astype(int)
        H["day_index"] = (np.floor(lt) // 24).astype(int)
    out = WV / name
    out.mkdir(parents=True, exist_ok=True)
    P.to_pickle(out / "v1_patients.pkl")
    H.to_pickle(out / "v1_hourly.pkl")
    for f in ["v1_d20.pkl", "v1_d2.pkl", "v1_p1a.pkl", "v1_p1b.pkl"]:
        shutil.copy(WE / f, out / f)
    return out


def run_chunk(wdir, wk, tasks):
    key = str(wdir)
    if key not in _C:
        _C[key] = (PF.load("A")[0], S.load_tables(Path(wdir)))
    fm, T = _C[key]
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
                                  skip_first_update=k > 0, wd0=wd0, wk_const=wk)
        o = {"stay_id": sid, "k": k}
        for h in [24, 48, 72]:
            pe = float(((res.end_type == "exit") & (res.end_k <= k + h - 1)).mean())
            pdd = float(((res.end_type == "death") & (res.end_k <= k + h - 1)).mean())
            o[f"p{h}"] = np.array([1 - pe - pdd, pe, pdd])
        out.append(o)
    return out


def gbm_pred(T, tasks, wk):
    dev = BL.LMROW[BL.LMROW.isplit.isin(F.DEV)].reset_index(drop=True)
    base = PF.load_baselines(dev)
    H = T["H"].copy()
    H["resp"], H["pressor"] = H.R, H.C
    COLS = ["stay_id", "k", "K", "trunc", "died", "fstate", "met03", "run_h", "ever_conf", "h_since_conf", "conf_cat",
            "inter", "resp", "pressor", "clock_block", "day_index", "age10", "subtype"]
    lm = H[COLS].set_index(["stay_id", "k"]).loc[tasks].reset_index()
    days = [None] if wk is not None else range(7)
    acc = 0
    for d in days:
        lm["weekend"] = wk if wk is not None else (((d + lm.day_index) % 7) >= 5)
        Rp = BL.hazard_rows(lm, predict=True)
        hz = __import__("selection_lib").expand(base["GBM"].proba(Rp), base["GBM"].classes_, [0, 1, 2])
        acc = acc + BL.cif_from_hazard(hz, len(lm))[24] / len(days)
    return acc


def metrics(T, sims, gbm):
    P = T["P"]
    d = sims[["stay_id", "k"]].join(P[["K", "died", "trunc", "censored", "hospitalid"]], on="stay_id")
    end = d.K <= d.k + 23
    d["y"] = (~d.died & ~d.trunc & ~d.censored & end).astype(int)
    d["A"], d["G"] = np.stack(sims.p24)[:, 1], np.asarray(gbm)[:, 1]
    d = d[~(d.censored & end)]
    a, g = (d.A - d.y) ** 2, (d.G - d.y) ** 2
    by = pd.DataFrame({"h": d.hospitalid, "a": a, "g": g, "n": 1}).groupby("h").sum()
    rng = np.random.default_rng(SEED)
    hs = by.index.to_numpy()
    bb = [(lambda x: (x.a.sum() - x.g.sum()) / x.n.sum())(by.loc[rng.choice(hs, len(hs), replace=True)]) for _ in range(2000)]
    lo, hi = np.percentile(bb, [2.5, 97.5])
    return {"brier_A": a.mean(), "brier_GBM": g.mean(), "diff": a.mean() - g.mean(), "ci_lo": lo, "ci_hi": hi,
            "verdict": "A 更好" if hi < 0 else ("A 更差" if lo > 0 else "无法区分"),
            "bias_A": d.A.mean() - d.y.mean(), "bias_GBM": d.G.mean() - d.y.mean(), "n": len(d)}


if __name__ == "__main__":
    names = [a for a in sys.argv[1:] if a in SPEC] or ORDER
    for name in names:
        t0 = time.time()
        wdir = build_variant(name)
        T = S.load_tables(wdir)
        P = T["P"]
        prim = set(P.index[P.primary])
        tasks = sorted((s, k) for s, k in zip(T["H"].stay_id, T["H"].k) if s in prim and k in (0, 24, 48, 72))
        wk = SPEC[name].get("wk")
        gbm = gbm_pred(T, tasks, wk)
        chunks = [tasks[i::NJOB] for i in range(NJOB)]
        r = Parallel(n_jobs=NJOB)(delayed(run_chunk)(str(wdir), wk, ch) for ch in chunks)
        sims = pd.DataFrame([o for ch in r for o in ch]).set_index(["stay_id", "k"]).loc[tasks].reset_index()
        m = metrics(T, sims, gbm)
        m.update({"variant": name, "seconds": round(time.time() - t0)})
        pickle.dump({"sims": sims, "gbm24": gbm, "metrics": m}, open(RES / f"sens_{name}.pkl", "wb"))
        f = RES / "sensitivity_summary.csv"
        pd.DataFrame([m]).to_csv(f, mode="a", header=not f.exists(), index=False, encoding="utf-8-sig")
        print(f"{name} 完成 {m['seconds']} 秒：A {m['brier_A']:.4f}，GBM {m['brier_GBM']:.4f}，差 {m['diff']:+.4f}"
              f"（{m['ci_lo']:+.4f} 至 {m['ci_hi']:+.4f}）{m['verdict']}；离开偏差 A {m['bias_A']:+.3f}、GBM {m['bias_GBM']:+.3f}",
              flush=True)
