"""
第五篇第三部分（方案 v1.0）运行前质量控制。不计算任何第三部分评价指标，不用测试医院的结局。
  1 R0 复现检查（方案 2.2a）：同一流程在 MIMIC 建模数据上重训 R0，与冻结文件逐模块比较参数，并在 MIMIC 时间验证集
    观察行上比较模块预测；GBM 与冻结文件比较。任一模块预测最大差 > 1e-4 → 停止。通过后保存 R0 参数快照（运行时沿用）。
  2 预期继承位置（方案 2.3）：逐训练点、逐折、逐模块，用训练数据的事件计数确定。
  3 训练集规模与病例构成（方案第 3 节）：病人数、医院数、年龄、卒中类型、首个单元为神经 ICU 的比例、医院规模。
  4 断言：测试医院不在对应训练集中；评价样本与第一部分相同；S-b 只改变 8 家医院的钟点输入。
输出：results/part3_qc_r0.csv、results/part3_qc_inheritance.csv、results/part3_qc_trainsets.csv；work_p3/snap/R0.pkl
"""
import copy
import importlib.util
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sp = importlib.util.spec_from_file_location("p3", HERE / "39_part3_lib.py")
L3 = importlib.util.module_from_spec(sp)
sp.loader.exec_module(L3)
PF, F, S = L3.PF, L3.F, L3.S

RES, W3 = HERE / "results", HERE / "work_p3"
(W3 / "snap").mkdir(parents=True, exist_ok=True)
TOL = 1e-4

# ---------------------------------------------------------------------------
# 1 R0 复现检查
# ---------------------------------------------------------------------------
TM = L3.mimic_tables()
res0 = L3.resolve("R0", None)
fm0, raw0 = L3.build_point(res0)
snap0 = L3.snapshot(raw0)
U = F.units(TM)
split = TM["P"].int_split
rows = []
for name, (pick, mod) in raw0.items():
    tag = PF.tag_of(name)
    if name == "P1b":
        te = TM["PB"][TM["PB"].stay_id.map(split) == "test"].reset_index(drop=True)
    else:
        df = U[name][0]
        s = df.stay_id.map(split) if "stay_id" in df else df.index.map(split)
        te = df[np.asarray(pd.Series(s) == "test")].reset_index(drop=True)
    alt = copy.copy(mod)
    if pick == "L3":
        import lightgbm as lgb
        fz = PF.FROZEN / f"{tag}_lightgbm.txt"
        tmp = W3 / f"_r0_{tag}.txt"
        mod.b.save_model(str(tmp))
        same = tmp.read_bytes() == fz.read_bytes()
        tmp.unlink()
        alt.b = lgb.Booster(model_file=str(fz))
        par = "逐字节相同" if same else "不同"
    else:
        z = np.load(PF.FROZEN / f"{tag}_{'elasticnet' if pick == 'L2' else 'logistic'}.npz")
        if hasattr(mod, "mod"):
            alt.mod = copy.copy(mod.mod)
            alt.mod.m = copy.deepcopy(mod.mod.m)
        else:
            alt.m = copy.deepcopy(mod.m)
        m, ma = L3._lr(mod), L3._lr(alt)
        dc = float(max(np.abs(m.coef_ - z["coef"]).max(), np.abs(m.intercept_ - z["intercept"]).max()))
        ma.coef_, ma.intercept_ = z["coef"].copy(), z["intercept"].copy()
        if pick == "L2":
            dc = max(dc, float(np.abs(np.asarray(mod.mu) - z["mu"]).max()), float(np.abs(np.asarray(mod.sd) - z["sd"]).max()))
            alt.mu, alt.sd = z["mu"].copy(), z["sd"].copy()
        par = f"{dc:.2e}"
    dp = float(np.abs(mod.proba(te) - alt.proba(te)).max())
    rows.append({"module": name, "pick": pick, "param_diff": par, "test_rows": len(te), "max_pred_diff": dp, "pass": dp <= TOL})
g0 = L3.gbm_fit(L3.mimic_dev_ids(), [])
tmp = W3 / "_r0_gbm.txt"
g0.b.save_model(str(tmp))
gsame = tmp.read_bytes() == (PF.FROZEN / "baseline_GBM_lightgbm.txt").read_bytes()
tmp.unlink()
rows.append({"module": "GBM", "pick": "L3", "param_diff": "逐字节相同" if gsame else "不同", "pass": gsame})
R0 = pd.DataFrame(rows)
R0.to_csv(RES / "part3_qc_r0.csv", index=False, encoding="utf-8-sig")
print(R0.to_string(index=False), flush=True)
if not R0["pass"].all():
    sys.exit("R0 复现检查未通过：停止（方案 2.2a）")
pickle.dump({"snap": snap0, "res": res0}, open(W3 / "snap/R0.pkl", "wb"))

# ---------------------------------------------------------------------------
# 2 预期继承位置；3 训练集；4 断言
# ---------------------------------------------------------------------------
L3.build_sb_dir()   # S-b 的输入（resolve 需要）
coh = pd.read_csv(HERE.parent / "07_paper2_eicu/cohort/patient_level_cohort.csv").set_index("patientunitstayid")
TE = L3.eicu_tables()
PM, PE = TM["P"], TE["P"]
inh, ts = [], []
pts = [("R0", None), ("G1_25", None), ("G1_50", None)] + [(p, f) for p in L3.FOLDED for f in range(5)]
for p, f in pts:
    r = L3.resolve(p, f)
    for name, (src, mi, ei, nmin) in r.items():
        inh.append({"point": p, "fold": f, "module": name, "min_class_events": nmin, "inherits": src != p, "source": src})
    m_ids, e_ids = L3.point_ids(p, f)
    if f is not None:
        assert not (set(e_ids) & L3.test_ids(f)), f"{p} 第 {f} 折：测试医院进入训练集"
    pm, pe = PM.loc[m_ids], PE.loc[e_ids]
    age = pd.concat([pm.age_at_adm_capped, pe.age_at_adm_capped])
    sub = pd.concat([pm.subtype, pe.subtype]).value_counts(normalize=True).mul(100)
    neuro = pd.concat([pm.first_careunit.str.contains("Neuro", na=False), pe.index.to_series().map(coh.unittype).eq("Neuro ICU")])
    hs = pe.groupby("hospitalid").size()
    ts.append({"point": p, "fold": f, "mimic_patients": len(pm), "eicu_patients": len(pe), "eicu_hospitals": len(hs),
               "age_median": age.median(), "age_q1": age.quantile(.25), "age_q3": age.quantile(.75),
               "AIS_pct": round(sub.get("AIS", 0), 1), "ICH_pct": round(sub.get("ICH", 0), 1), "SAH_pct": round(sub.get("SAH", 0), 1),
               "neuro_icu_pct": round(100 * neuro.mean(), 1),
               "eicu_hosp_size_median": hs.median() if len(hs) else None, "eicu_hosp_size_min": hs.min() if len(hs) else None,
               "eicu_hosp_size_max": hs.max() if len(hs) else None})
I = pd.DataFrame(inh)
I.to_csv(RES / "part3_qc_inheritance.csv", index=False, encoding="utf-8-sig")
TS = pd.DataFrame(ts)
TS.to_csv(RES / "part3_qc_trainsets.csv", index=False, encoding="utf-8-sig")
tasks = L3.eval_tasks()
assert len(tasks) == 8340
# S-b 输入
out = L3.eicu_dir("Sb")
H0 = pd.read_pickle(L3.eicu_dir("main") / "v1_hourly.pkl")
H1 = pd.read_pickle(out / "v1_hourly.pkl")
chg = H0.stay_id[(H0.clock_block != H1.clock_block) | (H0.day_index != H1.day_index)].map(PE.hospitalid).unique()
assert set(chg) <= set(L3.SB_HOSP), f"S-b 改变了其他医院：{set(chg) - set(L3.SB_HOSP)}"
pd.set_option("display.width", 220)
print(I[I.inherits].to_string(index=False))
print(f"预期继承：{int(I.inherits.sum())} 个 训练点·折·模块")
print(TS.round(1).to_string(index=False))
print("S-b 改变钟点输入的医院：", sorted(chg))
print("运行前质量控制通过")
