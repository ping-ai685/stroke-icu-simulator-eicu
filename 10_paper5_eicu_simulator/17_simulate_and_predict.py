"""
第五篇 · 分析方案 v1.0 第 10 节第 4 步：模拟与直接基线预测（主分析）

模型：p5_frozen.load（第四篇冻结模型，弹性网读取冻结参数，载入时自动核对）。
引擎：p5_engine.simulate_fast_wk（第四篇引擎，只把周末改为逐次模拟各自的起始星期）。
人群与时点（方案第 1、3 节）：
  主分析人群：0 / 24 / 48 / 72 小时中，该时点仍在 ICU 段且存活的病人；从实际状态出发
  扩展人群：只做入 ICU 时点（与主分析人群重复的病人·时点不重复模拟）
每个病人·时点模拟 1,000 次：主随机数流 default_rng(sid × 100 + k)（与第四篇相同）；起始星期另用
default_rng([sid, k, 7]) 抽取，7 天等概率，不占用主随机数流。
直接基线（GBM、LR、GRU）：同一组病人·时点，输入取观察值；周末未知，按 7 个起始星期分别预测后取平均。
配置：模拟器 A、B。敏感性分析与简化方案另行运行。

用法：
  --check   只做等价性核对（MIMIC）：起始星期全部取实际入院日的星期时，新引擎与第四篇原引擎逐位相同
  （无参数）正式运行
输出（个体层面，仅本机）：results/sim_{A,B}.pkl、results/baselines.pkl；日志 17_run.log
"""
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch  # noqa: F401  先于 LightGBM
from joblib import Parallel, delayed

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p5_frozen as PF  # noqa: E402
import p5_engine as PE  # noqa: E402
import baseline_lib as BL  # noqa: E402
import final_lib as F  # noqa: E402
import simlib as S  # noqa: E402

NSIM, HOR = 1000, [24, 48, 72]
NJOB = 16
WE = HERE / "work_eicu"
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)
END = {"death": 0, "exit": 1, "censor": 2}
POST = {"na": 0, "direct_leave": 1, "none72": 2, "readmit": 3, "death": 4, "discharge": 5}
_C = {}


def tasks_of(T):
    P, H = T["P"], T["H"]
    prim = set(P.index[P.primary])
    ext = set(P.index[P.extended]) - prim
    t = [(s, k) for s, k in zip(H.stay_id, H.k) if (s in prim and k in (0, 24, 48, 72)) or (s in ext and k == 0)]
    return sorted(t)


def run_chunk(config, tasks):
    if config not in _C:
        fm = PF.load(config)[0]
        T = S.load_tables(WE)
        _C[config] = (fm, T)
    fm, T = _C[config]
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
        rem = (res.end_k + 1 - k).to_numpy()
        o = {"stay_id": sid, "k": k, "rem_q": np.percentile(rem, [10, 50, 90]),
             "term_death": float((res.end_type == "death").mean()),
             "viol": int((~res.end_type.isin(["death", "exit", "censor"])).sum()
                         + ((res.end_type == "censor") & (res.end_k != 719)).sum()
                         + (res.ever_conf & (res.first_conf_k > res.end_k + 1)).sum()
                         + ((res.end_type != "exit") & (res.post != "na")).sum()
                         + ((res.end_type == "exit") & (res.post == "na")).sum())}
        for h in HOR:
            pe = float(((res.end_type == "exit") & (res.end_k <= k + h - 1)).mean())
            pdd = float(((res.end_type == "death") & (res.end_k <= k + h - 1)).mean())
            o[f"p{h}"] = np.array([1 - pe - pdd, pe, pdd])
        if k == 0:
            o["los"] = np.bincount(np.minimum(res.end_k.to_numpy() + 1, 720), minlength=721)
            o["relapse"] = (int((res.relapse6 & res.ever_conf).sum()), int(res.ever_conf.sum()))
            o["path"] = {"end_k": res.end_k.to_numpy().astype(np.int16), "end": res.end_type.map(END).to_numpy().astype(np.int8),
                         "fck": res.first_conf_k.to_numpy().astype(np.float32), "post": res.post.map(POST).to_numpy().astype(np.int8)}
        out.append(o)
    return out


def check_equivalence():
    """MIMIC 时间验证集 60 个病人·时点：原引擎 vs 新引擎（起始星期 = 实际入院日的星期）逐位相同。"""
    fm, _, _, T = PF.load("A")
    te = BL.LMROW[BL.LMROW.isplit == "test"].reset_index(drop=True)
    P, H = T["P"], T["H"].set_index(["stay_id", "k"])
    worst = 0
    for sid, k in list(zip(te.stay_id, te.k))[::90][:60]:
        p, r = P.loc[sid], H.loc[(sid, k)]
        pat = {"age10": p.age10, "subtype": p.subtype, "reperf": p.reperf, "entry": p.entry, "intime": p.intime}
        start = {"k": k, "fstate": int(r.fstate), "met03": bool(r.met03), "run_h": int(r.run_h),
                 "ever_conf": bool(r.ever_conf), "first_conf_k": (k - r.h_since_conf) if bool(r.ever_conf) else np.nan,
                 "inter": bool(r.inter)}
        a = S.simulate_fast(pat, start, fm, NSIM, np.random.default_rng(int(sid) * 100 + k), skip_first_update=k > 0)
        b = PE.simulate_fast_wk(pat, start, fm, NSIM, np.random.default_rng(int(sid) * 100 + k), skip_first_update=k > 0,
                                wd0=np.full(NSIM, pd.Timestamp(p.intime).dayofweek))
        c = PE.simulate_fast_wk(pat, start, fm, NSIM, np.random.default_rng(int(sid) * 100 + k), skip_first_update=k > 0)
        for x in (b, c):
            if not a.equals(x):
                worst += 1
    print(f"等价性核对：60 个病人·时点 × 2 种调用，不一致 {worst} 次", flush=True)
    return worst == 0


def baseline_predictions(T, tasks):
    """三个直接基线；周末按 7 个起始星期展开后平均。"""
    dev = BL.LMROW[BL.LMROW.isplit.isin(F.DEV)].reset_index(drop=True)
    base = PF.load_baselines(dev)
    H = T["H"].copy()
    H["resp"], H["pressor"] = H.R, H.C
    # 只把基线需要的列交给基线模型：逐小时表中的组成部分列（如 C = 升压药条件）会与公式中的 C(...) 重名
    COLS = ["stay_id", "k", "K", "trunc", "died", "fstate", "met03", "run_h", "ever_conf", "h_since_conf", "conf_cat",
            "inter", "resp", "pressor", "clock_block", "day_index", "age10", "subtype"]
    H = H[COLS]
    lm = H.set_index(["stay_id", "k"]).loc[tasks].reset_index()
    acc = {nm: {h: 0 for h in HOR} for nm in ["LR", "GBM", "GRU"]}
    for d in range(7):
        H["weekend"] = ((d + H.day_index) % 7) >= 5
        BL.Hs = H[H.stay_id.isin(set(lm.stay_id))].set_index(["stay_id", "k"], drop=False).sort_index()
        lm["weekend"] = ((d + lm.day_index) % 7) >= 5
        pr = BL.predict_baselines(base, lm)
        for nm in acc:
            for h in HOR:
                acc[nm][h] = acc[nm][h] + np.asarray(pr[nm][h]) / 7
    return {"tasks": tasks, **acc}


if __name__ == "__main__":
    t0 = time.time()
    if not check_equivalence():
        raise SystemExit("新引擎与第四篇引擎不一致，停止")
    if "--check" in sys.argv:
        raise SystemExit(0)
    T = S.load_tables(WE)
    tasks = tasks_of(T)
    print(f"病人·时点 {len(tasks):,}（主分析 + 扩展人群入 ICU 时点）", flush=True)
    bp = baseline_predictions(T, tasks)
    pickle.dump(bp, open(OUT / "baselines.pkl", "wb"))
    print("直接基线完成", round(time.time() - t0), "秒", flush=True)
    for cfg in ["B", "A"]:
        t1 = time.time()
        chunks = [tasks[i::NJOB] for i in range(NJOB)]
        r = Parallel(n_jobs=NJOB)(delayed(run_chunk)(cfg, ch) for ch in chunks)
        sims = pd.DataFrame([o for ch in r for o in ch]).set_index(["stay_id", "k"]).loc[tasks].reset_index()
        sims.to_pickle(OUT / f"sim_{cfg}.pkl")
        print(f"模拟器 {cfg} 完成", round(time.time() - t1), "秒；逻辑违规", int(sims.viol.sum()), flush=True)
    print("全部完成", round(time.time() - t0), "秒", flush=True)
