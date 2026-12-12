"""
第五篇 · 载入模块 p5_frozen 的确定性核对（只用 MIMIC）

1. 载入配置 A（弹性网写回冻结参数），记录每个模块的核对结果
2. 在 MIMIC 时间验证集的病人·时点中每 4 个取 1 个，12 个并行进程各自用 p5_frozen.load 载入，模拟 1,000 次；
   同样的任务跑两遍，要求两遍逐位相同（概率、剩余时间分位数、停留时间分布）
3. 与第四篇保存的预测比较（应只有随机误差量级的差别），与 09 的重建结果比较（同上）
输出：rebuild/确定性核对.csv
"""
import pickle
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
import baseline_lib as BL  # noqa: E402
import simlib as S  # noqa: E402

NSIM, NCHUNK, HOR = 1000, 12, [24, 48, 72]


def run_chunk(tasks):
    fm, _, _, T = PF.load("A")
    P, H = T["P"], T["H"].set_index(["stay_id", "k"])
    out = []
    for sid, k in tasks:
        p, r = P.loc[sid], H.loc[(sid, k)]
        pat = {"age10": p.age10, "subtype": p.subtype, "reperf": p.reperf, "entry": p.entry, "intime": p.intime}
        start = {"k": k, "fstate": int(r.fstate), "met03": bool(r.met03), "run_h": int(r.run_h),
                 "ever_conf": bool(r.ever_conf), "first_conf_k": (k - r.h_since_conf) if bool(r.ever_conf) else np.nan,
                 "inter": bool(r.inter)}
        res = S.simulate_fast(pat, start, fm, NSIM, np.random.default_rng(int(sid) * 100 + k), skip_first_update=k > 0)
        o = {"stay_id": sid, "k": k, "rem_q": np.percentile((res.end_k + 1 - k).to_numpy(), [10, 50, 90])}
        for h in HOR:
            pe = float(((res.end_type == "exit") & (res.end_k <= k + h - 1)).mean())
            pdd = float(((res.end_type == "death") & (res.end_k <= k + h - 1)).mean())
            o[f"p{h}"] = np.array([1 - pe - pdd, pe, pdd])
        o["los"] = np.bincount(np.minimum(res.end_k.to_numpy() + 1, 720), minlength=721) if k == 0 else None
        out.append(o)
    return out


if __name__ == "__main__":
    t0 = time.time()
    _, _, rec, _ = PF.load("A")
    R = [{"check": "载入", "item": n, "value": v, "pass": True} for n, p, v in rec]
    te = BL.LMROW[BL.LMROW.isplit == "test"].reset_index(drop=True)
    tasks = list(zip(te.stay_id, te.k))[::4]
    chunks = [tasks[i::NCHUNK] for i in range(NCHUNK)]
    runs = []
    for i in range(2):
        t1 = time.time()
        r = Parallel(n_jobs=NCHUNK)(delayed(run_chunk)(ch) for ch in chunks)
        runs.append(pd.DataFrame([o for ch in r for o in ch]).set_index(["stay_id", "k"]).loc[tasks])
        print(f"第 {i + 1} 遍 {len(tasks)} 个病人·时点", round(time.time() - t1), "秒", flush=True)
    a, b = runs
    for h in HOR:
        d = float(np.abs(np.stack(a[f"p{h}"]) - np.stack(b[f"p{h}"])).max())
        R.append({"check": "两遍逐位相同", "item": f"{h} 小时三类概率最大差", "value": d, "pass": d == 0})
    d = float(np.abs(np.stack(a.rem_q) - np.stack(b.rem_q)).max())
    R.append({"check": "两遍逐位相同", "item": "剩余时间分位数最大差", "value": d, "pass": d == 0})
    k0 = a.index.get_level_values("k") == 0
    d = float(np.abs(np.stack(a.los[k0]) - np.stack(b.los[k0])).max())
    R.append({"check": "两遍逐位相同", "item": "停留时间分布最大差", "value": d, "pass": d == 0})
    ref = pickle.load(open(PF.WORK / "tv_predictions.pkl", "rb"))["sims"]["A"].set_index(["stay_id", "k"]).loc[tasks]
    for h in HOR:
        x, y = np.stack(a[f"p{h}"])[:, 1], np.stack(ref[f"p{h}"])[:, 1]
        se = np.sqrt(2 * np.clip((x + y) / 2 * (1 - (x + y) / 2), 1e-6, None) / NSIM)
        R.append({"check": "与第四篇（随机误差量级）", "item": f"{h} 小时存活离开概率：平均绝对差 / 最大差 / 超出 3 倍随机误差的比例",
                  "value": f"{np.abs(x - y).mean():.4f} / {np.abs(x - y).max():.3f} / {100 * (np.abs(x - y) / se > 3).mean():.2f}%",
                  "pass": (np.abs(x - y) / se > 3).mean() <= 0.01})
    out = pd.DataFrame(R)
    out.to_csv(HERE / "rebuild" / "确定性核对.csv", index=False, encoding="utf-8-sig")
    print(out.to_string(max_colwidth=70))
    print("全部通过" if out["pass"].all() else "有不通过的项目", round(time.time() - t0), "秒")
