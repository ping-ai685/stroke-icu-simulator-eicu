"""
第五篇第三部分（方案 v1.0）运行：各训练点（逐折）重新估计模拟器全部模块与 GBM，在留出医院模拟与预测。
必须在 40_part3_qc.py 通过之后运行（使用其保存的 R0 参数快照）。可中断续跑：已完成的训练点·折跳过。
顺序：R0 → 组 1 → 组 2a（25→100）→ 组 2b → 组 3 → S-a → S-b（含 R0 在 S-b 输入上的评价）。
继承（方案 2.3）：被继承的模块沿用来源训练点保存的参数快照（不在本点重新估计参数）。
用法：python 41_part3_run.py [训练点 ...]      环境变量 P3_LIMIT=n 时只跑每点前 n 个病人·时点，写到 results/part3_smoke/
输出：results/part3/<训练点>_f<折>.pkl（模拟概率、入 ICU 时点的路径、GBM 预测、继承记录）；work_p3/snap/
"""
import importlib.util
import os
import pickle
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sp = importlib.util.spec_from_file_location("p3", HERE / "39_part3_lib.py")
L3 = importlib.util.module_from_spec(sp)
sp.loader.exec_module(L3)
import numpy as np  # noqa: E402

LIMIT = int(os.environ.get("P3_LIMIT", 0))
OUT = HERE / ("results/part3_smoke" if LIMIT else "results/part3")
SNAP = HERE / ("work_p3/snap_smoke" if LIMIT else "work_p3/snap")
OUT.mkdir(parents=True, exist_ok=True)
SNAP.mkdir(parents=True, exist_ok=True)


def log(msg):
    print(f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}", flush=True)


def tag(p, f):
    return f"{p}_f{'all' if f is None else f}"


def load_snap(p, f):
    if p == "R0":
        return pickle.load(open(HERE / "work_p3/snap/R0.pkl", "rb"))["snap"]
    return pickle.load(open(SNAP / f"{tag(p, f)}.pkl", "rb"))


def get_snap(p, f, res, variant):
    if p == "R0":
        d = pickle.load(open(HERE / "work_p3/snap/R0.pkl", "rb"))
        assert {k: (v[0], list(v[1]), list(v[2])) for k, v in d["res"].items()} == \
               {k: (v[0], list(v[1]), list(v[2])) for k, v in res.items()}, "R0 训练数据与质量控制时不同"
        return d["snap"]
    _, raw = L3.build_point(res, variant)
    snap = L3.snapshot(raw)
    for name, (src, _, _, _) in res.items():
        if src != p:
            snap[name] = load_snap(src, None if src in L3.UNFOLDED else f)[name]
    L3.apply_snapshot(raw, snap)          # 继承的 L1 / L3 必须与来源完全相同
    pickle.dump(snap, open(SNAP / f"{tag(p, f)}.pkl", "wb"))
    return snap


def run(p, f, variant="main", name=None):
    name = name or tag(p, f)
    fo = OUT / f"{name}.pkl"
    if fo.exists():
        log(f"{name} 已完成，跳过")
        return
    t0 = time.time()
    res = L3.resolve(p, f)
    snap = get_snap(p, f, res, variant) if not (p == "R0" and variant == "Sb") else load_snap("R0", None)
    tasks = L3.eval_tasks()
    if f is not None:
        te = L3.test_ids(f)
        tasks = [t for t in tasks if t[0] in te]
    if p == "Sa":
        P = L3.eicu_tables()["P"]
        assert L3.HOSP_SA is not None, "S-a 需要 withheld_hospitals.json（见 README）"
        tasks = [t for t in tasks if P.loc[t[0], "hospitalid"] != L3.HOSP_SA]
    if LIMIT:
        tasks = tasks[:LIMIT]
    sims = L3.simulate((name, variant), res, snap, variant, tasks)
    m_ids, e_ids = L3.point_ids(p, f)
    g = L3.gbm_predict(L3.gbm_fit(m_ids, e_ids, variant), tasks, variant)
    inh = {k: (v[0], v[3]) for k, v in res.items()}
    pickle.dump({"point": p, "fold": f, "variant": variant, "tasks": tasks, "sims": sims,
                 "gbm": {h: np.asarray(g[h]) for h in (24, 48, 72)}, "inherit": inh,
                 "n_train": (len(m_ids), len(e_ids))}, open(fo, "wb"))
    log(f"{name} 完成：{len(tasks)} 个病人·时点，{round(time.time() - t0)} 秒；继承 "
        f"{sum(v[0] != p for v in res.values())} 个模块")


ORDER = [("R0", None)] + [("G1_25", None), ("G1_50", None)] + \
        [(p, f) for p in ["G2a_25", "G2a_50", "G2a_75", "G2a_100", "G2b_25", "G2b_50", "G2b_75", "G3", "Sa", "Sb"]
         for f in range(5)]

if __name__ == "__main__":
    want = set(sys.argv[1:])
    if not (L3.eicu_dir("Sb") / "v1_hourly.pkl").exists():
        L3.build_sb_dir()
    for p, f in ORDER:
        if want and p not in want:
            continue
        run(p, f, "Sb" if p == "Sb" else "main")
    if not want or "R0_Sb" in want:
        run("R0", None, "Sb", name="R0_Sb_fall")
    log("全部完成" if not want else "所选训练点完成")
