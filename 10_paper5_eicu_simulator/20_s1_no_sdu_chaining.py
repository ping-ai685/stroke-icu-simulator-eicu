"""
第五篇 · 敏感性分析 S1（映射表 v1.0 第 11 节）：离开去向为 SDU 者直接算作离开 ICU，不串接 stepdown/other 记录

数据表由 11–14 步以 P5_VARIANT=S1 重新生成（work_S1/、work_eicu_S1/；段的构建用 build_segments(sdu_is_exit=True)），
主分析人群与医院名单不变。模拟与指标与 19_sensitivity_runs.py 完全相同（函数直接复用）。
输出：results/sens_S1.pkl；results/sensitivity_summary.csv（追加）
"""
import importlib.util
import pickle
import sys
import time
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
_sp = importlib.util.spec_from_file_location("s19", HERE / "19_sensitivity_runs.py")
M = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(M)

if __name__ == "__main__":
    t0 = time.time()
    wdir = HERE / "work_eicu_S1"
    T = M.S.load_tables(wdir)
    P = T["P"]
    prim = set(P.index[P.primary])
    tasks = sorted((s, k) for s, k in zip(T["H"].stay_id, T["H"].k) if s in prim and k in (0, 24, 48, 72))
    gbm = M.gbm_pred(T, tasks, None)
    chunks = [tasks[i::M.NJOB] for i in range(M.NJOB)]
    r = Parallel(n_jobs=M.NJOB)(delayed(M.run_chunk)(str(wdir), None, ch) for ch in chunks)
    sims = pd.DataFrame([o for ch in r for o in ch]).set_index(["stay_id", "k"]).loc[tasks].reset_index()
    m = M.metrics(T, sims, gbm)
    m.update({"variant": "S1", "seconds": round(time.time() - t0)})
    pickle.dump({"sims": sims, "gbm24": gbm, "metrics": m}, open(M.RES / "sens_S1.pkl", "wb"))
    f = M.RES / "sensitivity_summary.csv"
    pd.DataFrame([m]).to_csv(f, mode="a", header=not f.exists(), index=False, encoding="utf-8-sig")
    print("S1 完成", m, flush=True)
