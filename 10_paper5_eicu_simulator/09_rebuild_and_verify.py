"""
第五篇 · 分析方案 v1.0 第 2.2 节：在 MIMIC 上重建第四篇冻结模型并核对（只用 MIMIC，不接触 eICU）

重建 = 用第四篇代码（final_lib、baseline_lib、simlib）、同一设定和随机种子，在同一建模集上确定性地重新估计参数；
不重新选择结构、变量、超参数或迭代次数（第四篇模块选择结果 sel_fitted.pkl、基线设定 baselines_spec.pkl 原样读入）。

核对（任何一项不通过 → 不保存 frozen_full，不进入 eICU）：
  C0 确定性：同一设定重建两次，模块预测最大差 = 0
  C1 参数：L1 / L2 系数、截距（L2 另含标准化参数）与冻结文件最大差 ≤ 1e-6；LightGBM 模型文件逐字节相同；GRU 参数逐位相同
  C2 模块层面：MIMIC 时间验证集观察行上，重建模块的预测，与把冻结文件参数代入后的预测，最大差 ≤ 1e-6
  C3 系统层面：重新模拟 MIMIC 时间验证集（模拟器 A、B，四个时点，1,000 次），与第四篇 tv_predictions.pkl 中
     24 / 48 / 72 小时三类结局概率、剩余时间分位数、停留时间分布逐项比较，最大差 ≤ 1e-6；三个直接基线同样比较
  C4 环境：软件版本与第四篇 manifest 相同
只读第四篇的文件；结果写入本目录 rebuild/（核对表、报告）与 frozen_full/（通过后才写）。
"""
import copy
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

# 载入顺序与第四篇 51_temporal_validation.py 相同：先 torch 再 LightGBM。
# 反过来会让两套 OpenMP 库在同一进程中互相等待（2026-11-12 实测死锁在 GRU 建张量处）。
import numpy as np
import pandas as pd
import torch
import lightgbm as lgb  # noqa: E402
import sklearn  # noqa: E402
from joblib import Parallel, delayed

HERE = Path(__file__).resolve().parent
P4 = HERE.parent / "09_icu_simulator" / "simulator"
sys.path.insert(0, str(P4))
import baseline_lib as BL  # noqa: E402
import final_lib as F  # noqa: E402
import selection_lib as L  # noqa: E402
import simlib as S  # noqa: E402

WORK = P4 / "work"
FROZEN = WORK / "frozen"
OUT = HERE / "rebuild"
OUT.mkdir(exist_ok=True)
FULL = HERE / "frozen_full"
NSIM, NCHUNK, HOR = 1000, 12, [24, 48, 72]
TOL = 1e-6
ROWS = []
_C = {}


def record(check, item, value, passed, note=""):
    ROWS.append({"check": check, "item": item, "value": value, "pass": bool(passed), "note": note})
    print(f"[{'通过' if passed else '不通过'}] {check} {item}: {value} {note}", flush=True)


def tag_of(name):          # 与 51_temporal_validation.py 的冻结文件命名规则相同
    return name.split("（")[0].split(" ")[0] + (name[name.find("状态"):-1].replace(" ", "") if "状态" in name else "")


def lr_of(mod):
    m = mod.mod.m if hasattr(mod, "mod") else mod.m
    return m


def param_copy(mod):
    """浅复制模型对象，只深复制参数部分（patsy 的设计信息不能复制，原样共用）。"""
    alt = copy.copy(mod)
    if hasattr(mod, "mod"):                     # selection_lib.L1 包着 simlib.L1Module
        alt.mod = copy.copy(mod.mod)
        alt.mod.m = copy.deepcopy(mod.mod.m)
    elif hasattr(mod, "m"):
        alt.m = copy.deepcopy(mod.m)
    return alt


# ---------------------------------------------------------------------------
# 模拟（与 51_temporal_validation.py 的 run_chunk 逐行相同）
# ---------------------------------------------------------------------------
def run_chunk(config, tasks):
    if config not in _C:
        T = S.load_tables(WORK)
        _C[config] = (F.build(config, T)[0], T)
    fm, T = _C[config]
    P, H = T["P"], T["H"].set_index(["stay_id", "k"])
    out = []
    for sid, k in tasks:
        p, r = P.loc[sid], H.loc[(sid, k)]
        pat = {"age10": p.age10, "subtype": p.subtype, "reperf": p.reperf, "entry": p.entry, "intime": p.intime}
        start = {"k": k, "fstate": int(r.fstate), "met03": bool(r.met03), "run_h": int(r.run_h),
                 "ever_conf": bool(r.ever_conf), "first_conf_k": (k - r.h_since_conf) if bool(r.ever_conf) else np.nan,
                 "inter": bool(r.inter)}
        res = S.simulate_fast(pat, start, fm, NSIM, np.random.default_rng(int(sid) * 100 + k), skip_first_update=k > 0)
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
        out.append(o)
    return out


if __name__ == "__main__":
    t0 = time.time()
    man = json.load(open(FROZEN / "manifest.json"))
    env = {"lightgbm": lgb.__version__, "sklearn": sklearn.__version__, "torch": torch.__version__,
           "python": sys.version.split()[0]}
    for k, v in env.items():
        record("C4 环境", k, v, v == man["软件"][k], f"第四篇 {man['软件'][k]}")

    T = S.load_tables(WORK)
    P = T["P"]
    LM = BL.LMROW
    dev_lm = LM[LM.isplit.isin(F.DEV)].reset_index(drop=True)
    te_lm = LM[LM.isplit == "test"].reset_index(drop=True)
    record("C0 人数", "建模集病人数", int(P.int_split.isin(F.DEV).sum()),
           int(P.int_split.isin(F.DEV).sum()) == man["建模集病人数"], f"第四篇 {man['建模集病人数']}")
    record("C0 人数", "时间验证集病人数", int((P.int_split == "test").sum()),
           int((P.int_split == "test").sum()) == man["时间验证集病人数"], f"第四篇 {man['时间验证集病人数']}")

    # C0 确定性 + 构建 A、B
    built = {}
    for cfg in ["A", "B"]:
        fm1, raw1 = F.build(cfg, T)
        fm2, raw2 = F.build(cfg, T)
        Hd = T["H"][T["H"].stay_id.map(P.int_split) == "test"].head(20000)
        feats = {c: Hd[c].to_numpy() for c in Hd.columns}
        feats["conf_cat#idx"] = np.where(Hd.h_since_conf.isna(), 0, 1 + np.digitize(Hd.h_since_conf.fillna(0), [6, 24, 72]))
        d = max(float(np.abs(fm1[k].proba(feats, len(Hd)) - fm2[k].proba(feats, len(Hd))).max())
                for k in ["D1", "D3a", "D3b", "C1"])
        record("C0 确定性", f"配置 {cfg} 两次重建的引擎预测最大差", d, d == 0)
        built[cfg] = (fm1, raw1)
    fmA, rawA = built["A"]
    picks = {k: v[0] for k, v in rawA.items()}
    record("C0 结构", "配置 A 各模块算法与 manifest 相同", json.dumps(picks, ensure_ascii=False)[:80],
           list(picks.values()) == list(man["模块"].values()))

    # C1 参数 与 C2 模块层面
    units = F.units(T)
    split = P.int_split
    for name, (pick, mod) in rawA.items():
        tag = tag_of(name)
        if name == "P1b":
            d = T["PB"]
            te = d[d.stay_id.map(split) == "test"].reset_index(drop=True)
        else:
            df = units[name][0]
            s = df.stay_id.map(split) if "stay_id" in df else df.index.map(split)
            te = df[np.asarray(pd.Series(s) == "test")].reset_index(drop=True)
        p_rebuilt = mod.proba(te)
        alt = param_copy(mod)
        if pick == "L3":
            fz = FROZEN / f"{tag}_lightgbm.txt"
            tmp = OUT / f"_rebuilt_{tag}.txt"
            mod.b.save_model(str(tmp))
            same = tmp.read_bytes() == fz.read_bytes()
            record("C1 参数", f"{name}（L3）LightGBM 文件逐字节相同", same, same)
            tmp.unlink()
            alt.b = lgb.Booster(model_file=str(fz))
        else:
            z = np.load(FROZEN / f"{tag}_{'elasticnet' if pick == 'L2' else 'logistic'}.npz")
            m, ma = lr_of(mod), lr_of(alt)
            dc = float(max(np.abs(m.coef_ - z["coef"]).max(), np.abs(m.intercept_ - z["intercept"]).max()))
            if pick == "L2":
                dc = max(dc, float(np.abs(mod.mu - z["mu"]).max()), float(np.abs(mod.sd - z["sd"]).max()))
            record("C1 参数", f"{name}（{pick}）系数最大差", dc, dc <= TOL)
            ma.coef_, ma.intercept_ = z["coef"].copy(), z["intercept"].copy()
            if pick == "L2":
                alt.mu, alt.sd = z["mu"].copy(), z["sd"].copy()
        dp = float(np.abs(p_rebuilt - alt.proba(te)).max())
        record("C2 模块层面", f"{name}：时间验证集 {len(te):,} 行，重建 vs 冻结参数 预测最大差", dp, dp <= TOL)

    # 直接基线
    spec_b = pickle.load(open(WORK / "baselines_spec.pkl", "rb"))
    torch.manual_seed(L.SEED1)
    base = BL.fit_baselines(dev_lm, spec_b)
    tmp = OUT / "_rebuilt_gbm.txt"
    base["GBM"].b.save_model(str(tmp))
    same = tmp.read_bytes() == (FROZEN / "baseline_GBM_lightgbm.txt").read_bytes()
    tmp.unlink()
    record("C1 参数", "直接基线 GBM 文件逐字节相同", same, same)
    sd_new, sd_old = base["GRU"][0].state_dict(), torch.load(FROZEN / "baseline_GRU.pt")
    same = all(torch.equal(sd_new[k], sd_old[k]) for k in sd_old) and set(sd_new) == set(sd_old)
    record("C1 参数", "直接基线 GRU 参数逐位相同", same, same)

    # C3 系统层面
    ref = pickle.load(open(WORK / "tv_predictions.pkl", "rb"))
    bp = BL.predict_baselines(base, te_lm)
    for nm in ref["baselines"]:
        for h in HOR:
            d = float(np.abs(np.asarray(bp[nm][h]) - np.asarray(ref["baselines"][nm][h])).max())
            record("C3 系统层面", f"直接基线 {nm} {h} 小时三类概率最大差", d, d <= TOL)
    tasks = list(zip(te_lm.stay_id, te_lm.k))
    assert tasks == list(zip(ref["te_lm"].stay_id, ref["te_lm"].k)), "时间验证集病人·时点与第四篇不同"
    chunks = [tasks[i::NCHUNK] for i in range(NCHUNK)]
    sims = {}
    for cfg in ["A", "B"]:
        t1 = time.time()
        r = Parallel(n_jobs=NCHUNK)(delayed(run_chunk)(cfg, ch) for ch in chunks)
        sims[cfg] = pd.DataFrame([o for ch in r for o in ch]).set_index(["stay_id", "k"]).loc[tasks].reset_index()
        old = ref["sims"][cfg]
        for h in HOR:
            d = float(np.abs(np.stack(sims[cfg][f"p{h}"]) - np.stack(old[f"p{h}"])).max())
            record("C3 系统层面", f"模拟器 {cfg} {h} 小时三类概率最大差（{len(tasks):,} 个病人·时点）", d, d <= TOL)
        d = float(np.abs(np.stack(sims[cfg].rem_q) - np.stack(old.rem_q)).max())
        record("C3 系统层面", f"模拟器 {cfg} 剩余时间分位数最大差（小时）", d, d <= TOL)
        k0 = sims[cfg].k == 0
        d = float(np.abs(np.stack(sims[cfg].los[k0]) - np.stack(old.los[old.k == 0])).max())
        record("C3 系统层面", f"模拟器 {cfg} 入 ICU 起点停留时间分布（计数）最大差", d, d <= TOL)
        record("C3 系统层面", f"模拟器 {cfg} 逻辑违规数", int(sims[cfg].viol.sum()), int(sims[cfg].viol.sum()) == 0)
        print(cfg, "模拟", round(time.time() - t1), "秒", flush=True)

    tab = pd.DataFrame(ROWS)
    tab.to_csv(OUT / "重建核对表.csv", index=False, encoding="utf-8-sig")
    ok = bool(tab["pass"].all())
    pickle.dump({"sims": sims, "baselines": bp}, open(OUT / "rebuilt_tv_predictions.pkl", "wb"))  # 个体层面，仅本机
    if ok:
        FULL.mkdir(exist_ok=True)
        objs = {"config_A_engine": built["A"][0], "config_A_models": built["A"][1],
                "config_B_engine": built["B"][0], "config_B_models": built["B"][1], "baselines": base,
                "baselines_spec": spec_b}
        hashes, unpicklable = {}, {}
        for k, v in objs.items():
            f = FULL / f"{k}.pkl"
            try:
                with open(f, "wb") as fh:
                    pickle.dump(v, fh)
                hashes[k] = hashlib.sha256(f.read_bytes()).hexdigest()
            except Exception as e:                   # patsy 设计信息不能序列化
                if f.exists():
                    f.unlink()
                unpicklable[k] = f"{type(e).__name__}: {str(e)[:80]}"
        record("C5 保存", "可序列化保存的对象", ", ".join(hashes) or "无", True, "不能保存的：" + "; ".join(unpicklable))
        json.dump({"date": time.strftime("%Y-%m-%d"), "source": "第四篇代码确定性重建，核对通过", "env": env,
                   "sha256": hashes, "not_serializable": unpicklable}, open(FULL / "MANIFEST.json", "w"), ensure_ascii=False, indent=2)
        tab = pd.DataFrame(ROWS)
        tab.to_csv(OUT / "重建核对表.csv", index=False, encoding="utf-8-sig")
        for f in FULL.iterdir():
            f.chmod(0o444)
    print("全部通过" if ok else "有不通过的项目，未保存 frozen_full", round(time.time() - t0), "秒", flush=True)
