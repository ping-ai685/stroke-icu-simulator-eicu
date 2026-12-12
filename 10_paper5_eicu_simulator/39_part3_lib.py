"""
第五篇第三部分（方案 v1.0，已锁定）共用函数：训练点定义、MIMIC + eICU 合并训练、参数继承、跨进程参数一致、模拟与 GBM。
供 40_part3_qc.py（运行前质量控制）、41_part3_run.py（运行）、42_part3_evaluate.py（评价）使用。

要点（对应方案节号）：
  2.1 测试医院：与第一、二部分相同的 5 个 eICU 医院分折（33_part2_run.folds）。评价样本 = 第一部分 8,340 个病人·时点。
  2.2 训练点：R0；组 1（MIMIC 25%、50%）；组 2a（MIMIC 100% + 训练医院 25/50/75/100%，按医院、顺序固定、嵌套）；
      组 2b（MIMIC 100% + 全部训练医院、每院按病人 25/50/75%，分层、嵌套）；组 3（训练医院 100%，不含 MIMIC）。
      MIMIC = 建模数据（int_split 为 internal_train / internal_val，即冻结模型的训练数据）。eICU = 主分析人群。
  2.2a R0 = 同一流程在 MIMIC 建模数据上重训；与冻结模型比较见 40_part3_qc.py。
  2.3 全部模块按 sel_fitted 的算法与超参数重新估计；病情状态（隐马尔可夫模型）冻结。最少一类事件 < 50 的模块按继承表继承。
      eICU 没有星期几：模块训练行按住院固定种子随机分配起始星期（种子 [stay_id, 11]）；GBM 训练行与第二部分相同（[stay_id, k, 11]）。
  2.4a S-a：组 2a 100% 去掉 S-a 医院（训练与评价）；S-b：8 家医院偏移 −8（训练与评价输入统一）。
跨进程一致：模型对象（patsy）不能 pickle，每个进程按同一规格重新拟合。弹性网（L2，saga 无种子）在主进程拟合一次，
  参数快照写回各进程；逻辑回归（L1）与 LightGBM（L3）在各进程核对与快照完全相同，不同则停止。
"""
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch  # noqa: F401  先于 LightGBM

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p5_frozen as PF  # noqa: E402
import final_lib as F  # noqa: E402
import simlib as S  # noqa: E402
import selection_lib as SL  # noqa: E402

WV, RES, WE = HERE / "work_var", HERE / "results", HERE / "work_eicu"
SEED, MIN_EVENTS, NSIM = 20261111, 50, 1000
NJOB = int(os.environ.get("P3_NJOB", 16))
_WHF = HERE / "withheld_hospitals.json"   # 医院编号不公开（见 README）：{"sa": 编号, "sb": [8 个编号]}
_WH = json.loads(_WHF.read_text(encoding="utf-8")) if _WHF.exists() else {"sa": None, "sb": []}
HOSP_SA = _WH["sa"]                  # S-a：GCS 条目几乎没有数值的医院（方案 v1.0 第 1.1 节）
SB_HOSP = _WH["sb"]                   # S-b：西部 7 家 + 地区不明 1 家（3a 报告第 1 节）
SB_OFFSET = -8


def _mod(name, fn):
    sp = importlib.util.spec_from_file_location(name, HERE / fn)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


_M = {}


def m33():
    if "m33" not in _M:
        _M["m33"] = _mod("m33", "33_part2_run.py")
    return _M["m33"]


NAMES = ["D1", "D2-0"] + [f"D2（当前状态 {s}）" for s in range(4)] + ["D3a 不满足→满足", "D3b 满足→不满足", "C1 去向",
                                                                  "P1a 离开后去向", "P1b"]


# ---------------------------------------------------------------------------
# 数据
# ---------------------------------------------------------------------------
def mimic_tables():
    if "TM" not in _M:
        _M["TM"] = S.load_tables(PF.WORK)
    return _M["TM"]


def eicu_dir(variant="main"):
    return WV / ("P2_U1" if variant == "main" else "P3_Sb")


def eicu_tables(variant="main"):
    """第二部分 v1.1 输入（U1）。模块训练用的周末按住院随机起始星期赋值（评价不用这一列）。"""
    key = f"TE_{variant}"
    if key not in _M:
        T = S.load_tables(eicu_dir(variant))
        H = T["H"]
        wd = {s: int(np.random.default_rng([int(s), 11]).integers(0, 7)) for s in H.stay_id.unique()}
        H["weekend"] = ((H.stay_id.map(wd) + H.day_index) % 7) >= 5
        _M[key] = T
    return _M[key]


def build_sb_dir():
    """S-b：8 家医院偏移改为 −8，重算入科当地钟点、逐小时钟点段与 day_index（与 14_assemble_tables.py 同一公式）。"""
    import shutil
    src, out = eicu_dir("main"), eicu_dir("Sb")
    out.mkdir(parents=True, exist_ok=True)
    P = pd.read_pickle(src / "v1_patients.pkl")
    H = pd.read_pickle(src / "v1_hourly.pkl")
    m = P.hospitalid.isin(SB_HOSP)
    P.loc[m, "offset_h"] = SB_OFFSET
    P["adm_local_h"] = (P.adm_utc_h + P.offset_h) % 24
    P["intime"] = pd.Timestamp("2000-01-03") + pd.to_timedelta(P.adm_local_h, unit="h")
    lt = H.stay_id.map(P.adm_local_h) + H.k
    H["clock_block"] = ((np.floor(lt) % 24) // 4).astype(int)
    H["day_index"] = (np.floor(lt) // 24).astype(int)
    P.to_pickle(out / "v1_patients.pkl")
    H.to_pickle(out / "v1_hourly.pkl")
    for f in ["v1_d20.pkl", "v1_d2.pkl", "v1_p1a.pkl", "v1_p1b.pkl"]:
        shutil.copy(src / f, out / f)
    return out


def pooled(TM, TE, m_ids, e_ids):
    """合并 MIMIC 与 eICU 的训练表（共同列）；所有纳入的住院 int_split 记为 internal_train。保留各表原有行序。"""
    m_ids, e_ids = set(m_ids), set(e_ids)
    out = {}
    for k in ["P", "H", "D20", "D2", "A", "PB"]:
        a, b = TM[k], TE[k]
        cols = [c for c in a.columns if c in b.columns]
        if k in ("P", "A"):
            parts = [a.loc[a.index.isin(m_ids), cols], b.loc[b.index.isin(e_ids), cols]]
        else:
            parts = [a.loc[a.stay_id.isin(m_ids), cols], b.loc[b.stay_id.isin(e_ids), cols]]
        out[k] = pd.concat(parts)
    assert out["P"].index.is_unique, "合并后住院编号重复"
    out["P"]["int_split"] = "internal_train"
    return out


# ---------------------------------------------------------------------------
# 训练点
# ---------------------------------------------------------------------------
def mimic_dev_ids():
    P = mimic_tables()["P"]
    return sorted(P.index[P.int_split.isin(F.DEV)])


def eicu_primary():
    P = eicu_tables()["P"]
    return P[P.primary]


def fold_of():
    return m33().folds(eicu_primary())


def train_hospitals(f):
    return sorted(h for h, v in fold_of().items() if v != f)


def test_ids(f):
    Pp = eicu_primary()
    return set(Pp.index[Pp.hospitalid.isin([h for h, v in fold_of().items() if v == f])])


def frac_n(n, p):
    return int(np.ceil(n * p / 100))


def point_ids(point, f=None):
    """返回 (MIMIC 住院, eICU 住院)。嵌套抽样：顺序由固定种子一次确定。"""
    dev = mimic_dev_ids()
    Pp = eicu_primary()
    if point == "R0":
        return dev, []
    if point.startswith("G1_"):
        order = list(np.random.default_rng(SEED).permutation(dev))
        return sorted(order[:frac_n(len(dev), int(point[3:]))]), []
    hs = train_hospitals(f)
    if point == "Sa":
        assert HOSP_SA is not None, "S-a 需要 withheld_hospitals.json（见 README）"
        hs = [h for h in hs if h != HOSP_SA]
        return dev, sorted(Pp.index[Pp.hospitalid.isin(hs)])
    if point == "Sb" or point == "G2a_100":
        return dev, sorted(Pp.index[Pp.hospitalid.isin(hs)])
    if point.startswith("G2a_"):
        order = list(np.random.default_rng([SEED, f, 1]).permutation(hs))
        keep = order[:frac_n(len(hs), int(point[4:]))]
        return dev, sorted(Pp.index[Pp.hospitalid.isin(keep)])
    if point.startswith("G2b_"):
        p = int(point[4:])
        e = []
        for h in hs:
            ids = sorted(Pp.index[Pp.hospitalid == h])
            order = list(np.random.default_rng([SEED, f, int(h), 2]).permutation(ids))
            e += order[:frac_n(len(ids), p)]
        return dev, sorted(e)
    if point == "G3":
        return [], sorted(Pp.index[Pp.hospitalid.isin(hs)])
    raise ValueError(point)


INHERIT_FROM = {"G1_25": "R0", "G1_50": "G1_25", "G2a_25": "R0", "G2a_50": "G2a_25", "G2a_75": "G2a_50",
                "G2a_100": "G2a_75", "G2b_25": "R0", "G2b_50": "G2b_25", "G2b_75": "G2b_50", "G3": "R0",
                "Sa": "G2a_100", "Sb": "G2a_100"}
FOLDED = ["G2a_25", "G2a_50", "G2a_75", "G2a_100", "G2b_25", "G2b_50", "G2b_75", "G3", "Sa", "Sb"]
UNFOLDED = ["R0", "G1_25", "G1_50"]


def module_rows(T, U, name, ids):
    """U = F.units(T)（每个合并表只算一次）。"""
    ids = set(ids)
    if name == "P1b":
        d = T["PB"][T["PB"].stay_id.isin(ids)].reset_index(drop=True)
        return d, d.y_post.to_numpy(), "P1b", False
    df, y, fkey, mono = U[name]
    sid = df.stay_id if "stay_id" in df else pd.Series(df.index, index=df.index)
    m = sid.isin(ids).to_numpy()
    return df[m].reset_index(drop=True), np.asarray(y)[m], fkey, mono


def min_events(y):
    vc = pd.Series(y).value_counts()
    return int(vc.min()) if len(vc) > 1 else 0


def resolve(point, f, variant_T=None, _cache={}):
    """逐模块确定实际训练数据（考虑继承）。返回 {模块: (来源训练点, MIMIC 住院, eICU 住院, 最少一类事件数)}。"""
    key = (point, f)
    if key in _cache:
        return _cache[key]
    TM, TE = mimic_tables(), eicu_tables("Sb" if point == "Sb" else "main")
    m_ids, e_ids = point_ids(point, f)
    T = pooled(TM, TE, m_ids, e_ids)
    U = F.units(T)
    out = {}
    for name in NAMES:
        nmin = min_events(module_rows(T, U, name, set(m_ids) | set(e_ids))[1])
        if nmin >= MIN_EVENTS:
            out[name] = (point, m_ids, e_ids, nmin)
        elif point == "R0":
            raise RuntimeError(f"R0 的 {name} 最少一类事件 {nmin} < 50，停止（方案 2.3）")
        else:
            src = INHERIT_FROM[point]
            s = resolve(src, None if src in UNFOLDED else f)[name]
            out[name] = (s[0], s[1], s[2], nmin)
    _cache[key] = out
    return out


# ---------------------------------------------------------------------------
# 拟合与跨进程一致
# ---------------------------------------------------------------------------
SEL = None


def _sel():
    global SEL
    if SEL is None:
        import pickle
        SEL = pickle.load(open(F.WORK / "sel_fitted.pkl", "rb"))
    return SEL


def fit_module(name, d, y, fkey, mono):
    sel = _sel()
    if name == "P1b":
        pick = sel["P1b"]["pick"]
        spec = {k: sel["P1b"]["mode_params"][k] for k in ("L2", "L3") if k in sel["P1b"].get("mode_params", {})}
        return pick, F.fit_unit(pick, spec, "P1b", False, d, y)
    pick = sel[name]["pick"]
    return pick, F.fit_unit(pick, sel[name]["spec"], fkey, mono, d, y)


def _lr(mod):
    return mod.mod.m if hasattr(mod, "mod") else mod.m


def snapshot(raw):
    snap = {}
    for name, (pick, mod) in raw.items():
        if pick == "L3":
            snap[name] = ("L3", mod.b.model_to_string())
        else:
            m = _lr(mod)
            s = {"coef": m.coef_.copy(), "intercept": m.intercept_.copy()}
            if pick == "L2":
                s.update(mu=np.array(mod.mu).copy(), sd=np.array(mod.sd).copy())
            snap[name] = (pick, s)
    return snap


def apply_snapshot(raw, snap):
    """L2 写回主进程的参数；L1、L3 必须与主进程完全相同。返回 L2 写回前的最大差（记录用）。"""
    d2 = 0.0
    for name, (pick, mod) in raw.items():
        kind, s = snap[name]
        assert kind == pick, name
        if pick == "L3":
            if mod.b.model_to_string() != s:
                raise RuntimeError(f"{name}：LightGBM 与主进程不同")
            continue
        m = _lr(mod)
        if pick == "L2":
            d2 = max(d2, float(np.abs(m.coef_ - s["coef"]).max()))
            m.coef_, m.intercept_ = s["coef"].copy(), s["intercept"].copy()
            mod.mu, mod.sd = s["mu"].copy(), s["sd"].copy()
        elif float(np.abs(m.coef_ - s["coef"]).max()) != 0 or float(np.abs(m.intercept_ - s["intercept"]).max()) != 0:
            raise RuntimeError(f"{name}：逻辑回归参数与主进程不同")
    return d2


def build_point(res, variant="main", snap=None):
    """res = resolve(...) 的结果。返回 (引擎模块字典, 原始模型字典)。"""
    TM, TE = mimic_tables(), eicu_tables(variant)
    allm = set().union(*[set(v[1]) for v in res.values()])
    alle = set().union(*[set(v[2]) for v in res.values()])
    T = pooled(TM, TE, allm, alle)
    U = F.units(T)
    fm, raw = {"D2": {}}, {}
    for name in NAMES:
        _, mi, ei, _ = res[name]
        d, y, fkey, mono = module_rows(T, U, name, set(mi) | set(ei))
        pick, (eng, mod) = fit_module(name, d, y, fkey, mono)
        raw[name] = (pick, mod)
        if name.startswith("D2（"):
            fm["D2"][int(name[-2])] = eng
        elif name == "P1b":
            fm["P1b"] = eng
        else:
            fm[F.ENGINE_KEY[name]] = eng
    if snap is not None:
        apply_snapshot(raw, snap)
    return fm, raw


# ---------------------------------------------------------------------------
# 模拟（与 33 / 35 的 sim_chunk 相同的种子）
# ---------------------------------------------------------------------------
_W = {}


def sim_chunk(job_key, res, snap, variant, tasks):
    import p5_engine as PE
    if _W.get("key") != job_key:
        _W.clear()
        fm, _ = build_point(res, variant, snap)
        _W["key"], _W["fm"] = job_key, fm
        _W["T"] = S.load_tables(eicu_dir(variant))
    fm, T = _W["fm"], _W["T"]
    P, H = T["P"], T["H"].set_index(["stay_id", "k"])
    out = []
    for sid, k in tasks:
        p, r = P.loc[sid], H.loc[(sid, k)]
        pat = {"age10": p.age10, "subtype": p.subtype, "reperf": p.reperf, "entry": p.entry, "intime": p.intime}
        start = {"k": k, "fstate": int(r.fstate), "met03": bool(r.met03), "run_h": int(r.run_h),
                 "ever_conf": bool(r.ever_conf), "first_conf_k": (k - r.h_since_conf) if bool(r.ever_conf) else np.nan,
                 "inter": bool(r.inter)}
        wd0 = np.random.default_rng([int(sid), int(k), 7]).integers(0, 7, NSIM)
        rs = PE.simulate_fast_wk(pat, start, fm, NSIM, np.random.default_rng(int(sid) * 100 + k),
                                 skip_first_update=k > 0, wd0=wd0)
        o = {"stay_id": sid, "k": k}
        for h in (24, 48, 72):
            pe = float(((rs.end_type == "exit") & (rs.end_k <= k + h - 1)).mean())
            pdd = float(((rs.end_type == "death") & (rs.end_k <= k + h - 1)).mean())
            o[f"p{h}"] = np.array([1 - pe - pdd, pe, pdd])
        if k == 0:
            o["path_end"] = rs.end_type.map({"death": 0, "exit": 1, "censor": 2}).to_numpy().astype(np.int8)
            o["path_end_k"] = rs.end_k.to_numpy().astype(np.int16)
            o["fck"] = rs.first_conf_k.to_numpy().astype(np.float32)
        out.append(o)
    return out


def simulate(job_key, res, snap, variant, tasks):
    from joblib import Parallel, delayed
    chunks = [tasks[i::NJOB] for i in range(NJOB)]
    r = Parallel(n_jobs=NJOB)(delayed(sim_chunk)(job_key, res, snap, variant, ch) for ch in chunks if ch)
    return pd.DataFrame([o for ch in r for o in ch]).set_index(["stay_id", "k"]).loc[tasks].reset_index()


# ---------------------------------------------------------------------------
# GBM
# ---------------------------------------------------------------------------
def gbm_fit(m_ids, e_ids, variant="main"):
    """与冻结 GBM 相同的公式、超参数和迭代次数。MIMIC 行 = 第四篇 LMROW（真实星期）；eICU 行同第二部分 fit_gbm_local。"""
    import pickle
    M = m33()
    BL = M.BL
    parts = []
    if len(m_ids):
        dev = BL.LMROW[BL.LMROW.isplit.isin(F.DEV)].reset_index(drop=True)
        parts.append(dev[dev.stay_id.isin(set(m_ids))])
    if len(e_ids):
        T = S.load_tables(eicu_dir(variant))
        es = set(e_ids)
        tasks = sorted((s, k) for s, k in zip(T["H"].stay_id, T["H"].k) if s in es and k in (0, 24, 48, 72))
        lm = M.lm_rows(T, tasks)
        for h in (24, 48, 72):
            ex = ~lm.died & ~lm.trunc & (lm.K <= lm.k + h - 1)
            de = lm.died & (lm.K <= lm.k + h - 1)
            lm[f"y{h}"] = np.select([ex, de], [1, 2], default=0)
        wd = np.array([np.random.default_rng([int(s), int(k), 11]).integers(0, 7) for s, k in zip(lm.stay_id, lm.k)])
        lm["weekend"] = ((wd + lm.day_index) % 7) >= 5
        parts.append(lm)
    cols = [c for c in parts[0].columns if all(c in p.columns for p in parts)]
    lm = pd.concat([p[cols] for p in parts]).reset_index(drop=True)
    spec_b = pickle.load(open(PF.WORK / "baselines_spec.pkl", "rb"))
    nl, mc, it = spec_b["GBM"]
    R = BL.hazard_rows(lm)
    return SL.L3("j + " + BL.FEAT).fit_fixed(R, R.yh.to_numpy(), R.stay_id.to_numpy(), nl, mc, it)


def gbm_predict(model, tasks, variant="main"):
    return m33().gbm_predict(model, S.load_tables(eicu_dir(variant)), tasks)


def eval_tasks():
    """第一部分主分析人群的 8,340 个病人·时点。"""
    return m33().primary_tasks(eicu_tables())
