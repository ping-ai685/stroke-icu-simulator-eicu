"""
第五篇第二部分 · 补充方案 v1.1：基于误差诊断的模型更新（运行）。
质量控制（32_part2_qc.py）已通过后才运行。只改方案规定之处，其余沿用第一部分已验证的代码：
  19_sensitivity_runs.py 的 build_variant 思路 / run_chunk / gbm_pred；23_recalibration_update.py 的分折、
  module_rows、fit_par、Recal；第四篇 final_lib.fit_unit（冻结时的算法、超参数和迭代次数，只重新估计参数）。

阶段一（只改输入，不重新估计）：U1a（R→R_U1a）、U1a-12h（R→R_U1a_12h）、U1（R→R_U1a，N_unk→N_unk_U1）、
  U1-GCS12（R→R_U1a，N_unk→N_unk_G12）。每项：冻结模拟器 A 重新模拟 + 冻结 GBM 重新预测（U1 的 GBM 即 GBM-U1）。
阶段二（U1 输入上按医院 5 折，折外）：
  U2 = U1 + 在训练医院重新估计 D3a、D3b；
  U3 = U2 + 重新估计 C1 + 其余模块（D1、D2-0、D2 各状态、P1a、P1b）截距与斜率重新校准（方案 v1.0 第 7 节方法）；
  GBM-local = GBM 用 U1 输入在训练医院重新估计（冻结时的超参数和迭代次数）。
  某模块训练行中最少一类事件 < 50：该折不更新，保留上一级参数，并记录。
评价样本：第一部分主分析人群的全部病人·时点（含 24 小时内删失者，评价时排除，与第一部分相同）；程序核对与
  results/sim_A.pkl 完全相同，不同则停止。
用法：python 33_part2_run.py stage1 | stage2 | all
输出：work_var/P2_<名称>/（个体层面，仅本机）；results/part2_<名称>.pkl；results/part2_folds.csv；日志打印进度
"""
import importlib.util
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
import p5_engine as PE  # noqa: E402
import p5lib as L5  # noqa: E402
import final_lib as F  # noqa: E402
import simlib as S  # noqa: E402


def _mod(name, fn):
    sp = importlib.util.spec_from_file_location(name, HERE / fn)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


S19 = _mod("s19", "19_sensitivity_runs.py")
U23 = _mod("u23", "23_recalibration_update.py")
BL = S19.BL
import selection_lib as SL  # noqa: E402

WE, WV, RES, W = HERE / "work_eicu", HERE / "work_var", HERE / "results", HERE / "work"
NSIM, NJOB, SEED, MIN_EVENTS = 1000, 16, 20261111, 50
STAGE1 = {"U1a": {"R": "R_U1a"}, "U1a-12h": {"R": "R_U1a_12h"},
          "U1": {"R": "R_U1a", "N_unk": "N_unk_U1"}, "U1-GCS12": {"R": "R_U1a", "N_unk": "N_unk_G12"}}
REFIT_U2 = ["D3a 不满足→满足", "D3b 满足→不满足"]
REFIT_U3 = REFIT_U2 + ["C1 去向"]
SEL = pickle.load(open(F.WORK / "sel_fitted.pkl", "rb"))


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# 输入变体（与 19 的 build_variant 相同，只是新列来自 work/hourly_components.pkl）
# ---------------------------------------------------------------------------
def spec_tag(spec):
    return "frozen" if spec == "frozen" else f"{spec['candidate']}_{spec['fold']}"


def build_variant(name, cols):
    P = pd.read_pickle(WE / "v1_patients.pkl")
    H = pd.read_pickle(WE / "v1_hourly.pkl")
    comp = pd.read_pickle(W / "hourly_components.pkl")[["sid", "k"] + sorted(set(cols.values()))].rename(columns={"sid": "stay_id"})
    n0 = len(H)
    H = H.merge(comp, on=["stay_id", "k"], how="left", validate="one_to_one")
    assert len(H) == n0 and H[list(cols.values())].notna().all().all(), "新列与逐小时表对不上"
    for a, b in cols.items():
        H[a] = H[b].astype(bool)
    H = H.drop(columns=sorted(set(cols.values())))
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
    out = WV / f"P2_{name}"
    out.mkdir(parents=True, exist_ok=True)
    P.to_pickle(out / "v1_patients.pkl")
    H.to_pickle(out / "v1_hourly.pkl")
    import shutil
    for f in ["v1_d20.pkl", "v1_d2.pkl", "v1_p1a.pkl", "v1_p1b.pkl"]:
        shutil.copy(WE / f, out / f)
    return out


def primary_tasks(T):
    prim = set(T["P"].index[T["P"].primary])
    tasks = sorted((s, k) for s, k in zip(T["H"].stay_id, T["H"].k) if s in prim and k in (0, 24, 48, 72))
    A = pd.read_pickle(RES / "sim_A.pkl")
    ref = sorted((s, k) for s, k in zip(A.stay_id, A.k) if s in prim)
    assert tasks == ref, "评价病人·时点与第一部分不同，停止"
    return tasks


def simulate(spec, wdir, tasks):
    chunks = [tasks[i::NJOB] for i in range(NJOB)]
    r = Parallel(n_jobs=NJOB)(delayed(sim_chunk)(spec, str(wdir), ch) for ch in chunks)
    return pd.DataFrame([o for ch in r for o in ch]).set_index(["stay_id", "k"]).loc[tasks].reset_index()


_C = {}


def make_fm(spec, T):
    """spec：'frozen'，或 {'fold', 'candidate', 'train_ids', 'pars'}。重新估计的模块在进程内按同样的数据和种子
    确定性地重新拟合（patsy 对象不能 pickle）；重新校准参数是普通字典。"""
    fm0 = PF.load("A")[0]
    if spec == "frozen":
        return fm0
    fm = dict(fm0)
    fm["D2"] = dict(fm0["D2"])
    names = REFIT_U2 if spec["candidate"] == "U2" else REFIT_U3
    for name, (eng, _) in refit_units(T, names, set(spec["train_ids"])).items():
        if eng is not None:
            fm[F.ENGINE_KEY[name]] = eng
    for name, par in (spec.get("pars") or {}).items():
        if par is None:
            continue
        if name.startswith("D2（"):
            fm["D2"][int(name[-2])] = U23.Recal(fm["D2"][int(name[-2])], par)
        else:
            fm[U23.ENG[name]] = U23.Recal(fm[U23.ENG[name]], par)
    return fm


def sim_chunk(spec, wdir, tasks):
    """与 19.run_chunk 相同，只是模块字典按规格建立（冻结或更新后的）。"""
    key = (spec_tag(spec), wdir)
    if key not in _C:
        T = S.load_tables(Path(wdir))
        _C.clear()
        _C[key] = (make_fm(spec, T), T)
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
                                  skip_first_update=k > 0, wd0=wd0)
        o = {"stay_id": sid, "k": k}
        for h in [24, 48, 72]:
            pe = float(((res.end_type == "exit") & (res.end_k <= k + h - 1)).mean())
            pdd = float(((res.end_type == "death") & (res.end_k <= k + h - 1)).mean())
            o[f"p{h}"] = np.array([1 - pe - pdd, pe, pdd])
        if k == 0:
            o["path_end"] = res.end_type.map({"death": 0, "exit": 1, "censor": 2}).to_numpy().astype(np.int8)
            o["path_end_k"] = res.end_k.to_numpy().astype(np.int16)
        out.append(o)
    return out


# ---------------------------------------------------------------------------
# GBM：冻结 / 当地重新估计
# ---------------------------------------------------------------------------
LMCOLS = ["stay_id", "k", "K", "trunc", "died", "fstate", "met03", "run_h", "ever_conf", "h_since_conf", "conf_cat",
          "inter", "resp", "pressor", "clock_block", "day_index", "age10", "subtype"]


def lm_rows(T, tasks):
    H = T["H"].copy()
    H["resp"], H["pressor"] = H.R, H.C
    return H[LMCOLS].set_index(["stay_id", "k"]).loc[tasks].reset_index()


def gbm_predict(model, T, tasks):
    """与 19.gbm_pred 相同（7 个起始星期平均），模型可替换。"""
    lm = lm_rows(T, tasks)
    acc = {h: 0 for h in (24, 48, 72)}
    for d in range(7):
        lm["weekend"] = ((d + lm.day_index) % 7) >= 5
        Rp = BL.hazard_rows(lm, predict=True)
        hz = SL.expand(model.proba(Rp), model.classes_, [0, 1, 2])
        c = BL.cif_from_hazard(hz, len(lm))
        for h in acc:
            acc[h] = acc[h] + c[h] / 7
    return acc


def frozen_gbm():
    dev = BL.LMROW[BL.LMROW.isplit.isin(F.DEV)].reset_index(drop=True)
    return PF.load_baselines(dev)["GBM"]


def fit_gbm_local(T, train_tasks):
    """GBM 用 U1 输入在训练医院重新估计：与冻结 GBM 相同的公式、超参数和迭代次数。
    eICU 没有星期几：每个训练病人·时点按种子固定随机抽取起始星期（与模拟中的处理一致）。"""
    lm = lm_rows(T, train_tasks)
    for h in (24, 48, 72):
        ex = ~lm.died & ~lm.trunc & (lm.K <= lm.k + h - 1)
        de = lm.died & (lm.K <= lm.k + h - 1)
        lm[f"y{h}"] = np.select([ex, de], [1, 2], default=0)
    wd = np.array([np.random.default_rng([int(s), int(k), 11]).integers(0, 7) for s, k in zip(lm.stay_id, lm.k)])
    lm["weekend"] = ((wd + lm.day_index) % 7) >= 5
    spec_b = pickle.load(open(PF.WORK / "baselines_spec.pkl", "rb"))
    nl, mc, it = spec_b["GBM"]
    R = BL.hazard_rows(lm)
    return SL.L3("j + " + BL.FEAT).fit_fixed(R, R.yh.to_numpy(), R.stay_id.to_numpy(), nl, mc, it)


# ---------------------------------------------------------------------------
# 阶段一
# ---------------------------------------------------------------------------
def stage1():
    gbm0 = frozen_gbm()
    for name, cols in STAGE1.items():
        t0 = time.time()
        wdir = build_variant(name, cols)
        T = S.load_tables(wdir)
        tasks = primary_tasks(T)
        g = gbm_predict(gbm0, T, tasks)
        sims = simulate("frozen", wdir, tasks)
        pickle.dump({"sims": sims, "gbm": g, "tasks": tasks}, open(RES / f"part2_{name}.pkl", "wb"))
        log(f"{name} 完成 {round(time.time() - t0)} 秒")


# ---------------------------------------------------------------------------
# 阶段二
# ---------------------------------------------------------------------------
def folds(P):
    """与 23_recalibration_update.py 完全相同的 5 折医院划分。"""
    hs = P[P.primary].groupby("hospitalid").size().sort_values(ascending=False)
    rng = np.random.default_rng(SEED)
    fold = {}
    for i in range(0, len(hs), 5):
        block = hs.index[i:i + 5].to_numpy()
        for f, h in zip(rng.permutation(5)[:len(block)], block):
            fold[h] = int(f)
    return fold


def refit_units(T, names, train_ids):
    """在训练医院的行上重新估计指定模块：冻结时的算法与超参数（final_lib.fit_unit）。返回 {名称: (引擎模块, 最少一类事件数)}。"""
    U = F.units(T)
    out = {}
    for name in names:
        df, y, fkey, mono = U[name]
        sid = df.stay_id if "stay_id" in df else pd.Series(df.index, index=df.index)
        m = sid.isin(train_ids).to_numpy()
        d, yy = df[m].reset_index(drop=True), np.asarray(y)[m]
        d = d.drop(columns=[c for c in U23.DROP if c in d.columns])   # 与 patsy 的 C() 等同名的列（第一部分同样处理）
        nmin = int(pd.Series(yy).value_counts().min()) if len(set(yy)) > 1 else 0
        if nmin < MIN_EVENTS:
            out[name] = (None, nmin)
            continue
        eng, _ = F.fit_unit(SEL[name]["pick"], SEL[name]["spec"], fkey, mono, d, yy)
        out[name] = (eng, nmin)
    return out


def stage2():
    wdir = WV / "P2_U1"
    T = S.load_tables(wdir)
    P = T["P"]
    tasks_all = primary_tasks(T)
    fold = folds(P)
    fm0, raw0, _, _ = PF.load("A")
    frows, s2, s3, gl = [], [], [], []
    for f in range(5):
        t0 = time.time()
        train_h = [h for h, v in fold.items() if v != f]
        train_ids = set(P.index[P.primary & P.hospitalid.isin(train_h)])
        test_ids = set(P.index[P.primary & P.hospitalid.isin([h for h, v in fold.items() if v == f])])
        tasks = [t for t in tasks_all if t[0] in test_ids]
        # U2 / U3：主进程估计一次以记录事件数与重新校准参数；模拟进程按同样规格重建
        ref = refit_units(T, REFIT_U3, train_ids)
        for name in REFIT_U3:
            eng, nmin = ref[name]
            frows.append({"fold": f, "candidate": "U2" if name in REFIT_U2 else "U3", "module": name,
                          "refit": eng is not None, "min_class_events": nmin})
        rows = U23.module_rows(T, {k: v for k, v in raw0.items() if k not in REFIT_U3}, train_h)
        pars = {}
        for name, (pr, yi) in rows.items():
            par, nmin = U23.fit_par(pr, yi)
            pars[name] = par
            frows.append({"fold": f, "candidate": "U3", "module": name, "refit": False, "recalibrated": par is not None,
                          "min_class_events": nmin, "params": None if par is None else {k: v for k, v in par.items() if k != "kind"}})
        tid = sorted(train_ids)
        s2 += simulate({"fold": f, "candidate": "U2", "train_ids": tid}, wdir, tasks).to_dict("records")
        s3 += simulate({"fold": f, "candidate": "U3", "train_ids": tid, "pars": pars}, wdir, tasks).to_dict("records")
        # GBM-local
        train_tasks = [t for t in tasks_all if t[0] in train_ids]
        gm = fit_gbm_local(T, train_tasks)
        g = gbm_predict(gm, T, tasks)
        gl += [{"stay_id": s, "k": k, "g24": g[24][i], "g48": g[48][i], "g72": g[72][i]} for i, (s, k) in enumerate(tasks)]
        log(f"第 {f + 1} 折完成：测试病人·时点 {len(tasks)}，{round(time.time() - t0)} 秒")
    pd.DataFrame(frows).to_csv(RES / "part2_folds.csv", index=False, encoding="utf-8-sig")
    order = pd.MultiIndex.from_tuples(tasks_all)
    for nm, recs in [("U2", s2), ("U3", s3)]:
        df = pd.DataFrame(recs).set_index(["stay_id", "k"]).loc[order].reset_index()
        pickle.dump({"sims": df, "tasks": tasks_all}, open(RES / f"part2_{nm}.pkl", "wb"))
    G = pd.DataFrame(gl).set_index(["stay_id", "k"]).loc[order].reset_index()
    pickle.dump({"gbm": {h: np.stack(G[f"g{h}"]) for h in (24, 48, 72)}, "tasks": tasks_all},
                open(RES / "part2_GBM-local.pkl", "wb"))
    log("阶段二完成")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("stage1", "all"):
        stage1()
    if what in ("stage2", "all"):
        stage2()
