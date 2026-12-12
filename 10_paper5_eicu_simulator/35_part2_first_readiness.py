"""
第五篇第二部分 · 补充方案 v1.1 第 6 节诊断指标补跑：入 ICU 后 24 / 48 / 72 小时内首次确认达到转出条件的累积发生率
（死亡为竞争事件），观察与模拟。33_part2_run.py 没有保存模拟路径中首次确认的时间，本脚本只对入 ICU 时点（k = 0）补跑。
补跑与 33 完全相同：同一模块规格（冻结 / 各折更新后）、同一随机种子、同一起始星期。程序先核对补跑的 p24 / p48 / p72 和
路径结局与 results/part2_<名称>.pkl 逐项相同，不同则停止。
观察值按各候选自己的输入（U2、U3 用 U1 的输入）计算，算法与 21_secondary.py 相同（aj_cif）。
不涉及任何新的比较，不改变主要比较和关键次要比较。
用法：python 35_part2_first_readiness.py [名称 ...]   默认全部（U1a U1a-12h U1 U1-GCS12 U2 U3）
输出：results/part2_first_readiness.csv（只有汇总数）
"""
import importlib.util
import os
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
import p5_frozen as PF  # noqa: E402,F401  （设置第四篇代码路径）
import simlib as S  # noqa: E402

RES, WV = HERE / "results", HERE / "work_var"
HOR = [24, 48, 72]
NSIM, NJOB = 1000, 16
_W = {}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def m33():
    if "m" not in _W:
        sp = importlib.util.spec_from_file_location("m33", HERE / "33_part2_run.py")
        m = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(m)
        _W["m"] = m
    return _W["m"]


def sim_chunk_fck(spec, wdir, tasks):
    """与 33.sim_chunk 相同（同样的种子），另外返回首次确认时间。"""
    import p5_engine as PE
    M = m33()
    key = (M.spec_tag(spec), wdir)
    if _W.get("key") != key:
        T = S.load_tables(Path(wdir))
        _W["key"], _W["fmT"] = key, (M.make_fm(spec, T), T)
    fm, T = _W["fmT"]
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
        for h in HOR:
            pe = float(((res.end_type == "exit") & (res.end_k <= k + h - 1)).mean())
            pdd = float(((res.end_type == "death") & (res.end_k <= k + h - 1)).mean())
            o[f"p{h}"] = np.array([1 - pe - pdd, pe, pdd])
        o["path_end"] = res.end_type.map({"death": 0, "exit": 1, "censor": 2}).to_numpy().astype(np.int8)
        o["path_end_k"] = res.end_k.to_numpy().astype(np.int16)
        o["fck"] = res.first_conf_k.to_numpy().astype(np.float32)
        out.append(o)
    return out


def run(spec, wdir, tasks):
    chunks = [tasks[i::NJOB] for i in range(NJOB)]
    r = Parallel(n_jobs=NJOB)(delayed(sim_chunk_fck)(spec, str(wdir), ch) for ch in chunks)
    return [o for ch in r for o in ch]


def aj_cif(t, typ, horizons):
    """与 21_secondary.py 相同。typ：1 = 关心的事件，2 = 竞争事件，0 = 删失。"""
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


def main(names):
    M = m33()
    rows = []
    for name in names:
        t0 = time.time()
        wdir = WV / ("P2_U1" if name in ("U2", "U3") else f"P2_{name}")
        T = S.load_tables(wdir)
        P, H = T["P"], T["H"]
        prim = set(P.index[P.primary])
        tasks_all = M.primary_tasks(T)
        k0 = [t for t in tasks_all if t[1] == 0]
        if os.environ.get("P2FR_LIMIT"):   # 仅用于冒烟测试
            k0 = k0[:int(os.environ["P2FR_LIMIT"])]
        if name in ("U2", "U3"):
            fold = M.folds(P)
            raw0 = M.PF.load("A")[1]
            recs = []
            for f in range(5):
                train_h = [h for h, v in fold.items() if v != f]
                train_ids = sorted(P.index[P.primary & P.hospitalid.isin(train_h)])
                test_ids = set(P.index[P.primary & P.hospitalid.isin([h for h, v in fold.items() if v == f])])
                spec = {"fold": f, "candidate": name, "train_ids": train_ids}
                if name == "U3":
                    rws = M.U23.module_rows(T, {k: v for k, v in raw0.items() if k not in M.REFIT_U3}, train_h)
                    spec["pars"] = {n: M.U23.fit_par(pr, yi)[0] for n, (pr, yi) in rws.items()}
                recs += run(spec, wdir, [t for t in k0 if t[0] in test_ids])
        else:
            recs = run("frozen", wdir, k0)
        new = pd.DataFrame(recs).set_index(["stay_id", "k"]).loc[pd.MultiIndex.from_tuples(k0)].reset_index()
        # 与 33 的结果逐项核对
        old = pickle.load(open(RES / f"part2_{name}.pkl", "rb"))["sims"]
        old = old[old.k == 0].set_index(["stay_id", "k"]).loc[pd.MultiIndex.from_tuples(k0)].reset_index()
        same = all(np.array_equal(np.stack(new[f"p{h}"]), np.stack(old[f"p{h}"])) for h in HOR) and \
            all(np.array_equal(a, b) for a, b in zip(new.path_end, old.path_end)) and \
            all(np.array_equal(a, b) for a, b in zip(new.path_end_k, old.path_end_k))
        assert same, f"{name}：补跑与 33 的结果不同，停止"
        # 模拟：首次确认（未确认者：存活离开 / 删失按删失，死亡为竞争事件）
        fck = np.concatenate(new.fck.to_numpy())
        end = np.concatenate(new.path_end.to_numpy())
        ek = np.concatenate(new.path_end_k.to_numpy())
        ok = np.isfinite(fck)
        sim = aj_cif(np.where(ok, fck, ek + 1), np.where(ok, 1, np.where(end == 0, 2, 0)), HOR)
        # 观察：按本候选自己的输入
        Hp = H[H.stay_id.isin(prim)]
        fc = Hp[Hp.confirmed_now].groupby("stay_id").k.min()
        pp = P.loc[sorted(prim)]
        tf = fc.reindex(pp.index)
        obs = aj_cif(np.where(tf.notna(), tf, pp["T"]), np.where(tf.notna(), 1, np.where(pp.died, 2, 0)), HOR)
        r = {"model": name, "n_stays": len(k0), "check_identical_to_33": True}
        r.update({f"obs_{h}": obs[h] for h in HOR})
        r.update({f"sim_{h}": sim[h] for h in HOR})
        rows.append(r)
        log(f"{name} 完成 {round(time.time() - t0)} 秒（与 33 逐项相同）")
        if not os.environ.get("P2FR_LIMIT"):
            pd.DataFrame(rows).to_csv(RES / "part2_first_readiness.csv", index=False, encoding="utf-8-sig")
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1:] or ["U1a", "U1a-12h", "U1", "U1-GCS12", "U2", "U3"])
