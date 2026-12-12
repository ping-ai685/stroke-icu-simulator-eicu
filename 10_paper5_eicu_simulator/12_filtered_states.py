"""
第五篇 · 第 2 步提取：整段停留的病情状态过滤态（映射表 v1.0 第 4 节）

计算方法与第四篇 simulator/20_build_training_table.py 第 2 部分逐行相同：
  - 预处理：第二篇 A1 冻结参数（前向填补上限、MIMIC 训练集中位数、z 分数参数），frozen_params/
  - 模型：第一篇 .model_k4.pt，分类发射概率加 1e-4 下限
  - 过滤态：每个窗口用前向算法（只用该窗口及以前的窗口），取后验最大者；按 canonical_state 编号 0–3
核对（只用 MIMIC，不涉及 eICU 结局）：同一函数作用于第四篇的 MIMIC 整段窗口表，必须与第四篇保存的过滤态
（work/windows_train.pkl）逐窗口相同。通过后才计算 eICU。
输出（个体层面，仅本机）：work/windows_fstate.pkl；核对：extract/12_核对.csv
"""
import copy
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "03_code"))
from pomegranate_patches import CategoricalMixed  # noqa: E402,F401

FP = ROOT / "07_paper2_eicu/frozen_params"
T1 = ROOT / "04_outputs/tables"
SIM = ROOT / "09_icu_simulator"
VAR = os.environ.get("P5_VARIANT", "")                 # "S1"：敏感性分析 S1，输出到单独的文件夹
SUF = f"_{VAR}" if VAR else ""
WORKD = HERE / f"work{SUF}"
OUTD = HERE / f"extract{SUF}"
OUTD.mkdir(exist_ok=True)
EPS = 1e-4
torch.set_grad_enabled(False)

FEATS = pd.read_csv(FP / "feature_order.csv").feature.tolist()
imp = pd.read_csv(FP / "imputation_medians_train.csv").set_index("variable")
zp = pd.read_csv(FP / "zscore_params_train.csv", index_col=0)
ff = pd.read_csv(FP / "ffill_limits.csv").set_index("variable").ffill_limit_windows
lbl = pd.read_csv(T1 / "state_label_mapping.csv").set_index("raw_state")["canonical_state"].to_dict()
CONT = [f[:-2] for f in FEATS if f.endswith("_z")]
assert all(int(imp.loc[v, "ffill_limit_windows"]) == int(ff[v]) for v in CONT), "两处前向填补上限不一致"


def load_model():
    model = torch.load(ROOT / ".model_k4.pt", weights_only=False)
    for dist in model.distributions:
        for sub in dist.distributions[-4:]:
            p = torch.clamp(sub.probs.detach().clone(), EPS, 1 - EPS)
            p = p / p.sum(dim=-1, keepdim=True)
            sub.probs = torch.nn.Parameter(p, requires_grad=False)
            sub._log_probs = torch.log(p)
    return model


def filtered_states(raw, sid_col, model):
    """raw：每个（住院, 窗口）一行，含 17 个连续变量原值和 4 个器官支持标记。返回同顺序的过滤态（0–3）。"""
    raw = raw.sort_values([sid_col, "window_idx"]).reset_index(drop=True).copy()
    for v in CONT:
        raw[v] = raw.groupby(sid_col)[v].ffill(limit=int(imp.loc[v, "ffill_limit_windows"]))
        raw[v] = raw[v].fillna(imp.loc[v, "train_median_post_ffill"])
        raw[f"{v}_z"] = (raw[v] - zp.loc[v, "mean"]) / zp.loc[v, "std"]
    fs = []
    for _, g in raw.groupby(sid_col, sort=False):
        X = torch.tensor(g[FEATS].to_numpy(dtype=np.float32))
        if len(X) == 1:
            la = (torch.stack([d.log_probability(X) for d in model.distributions], 1) + model.starts).numpy()
        else:
            la = model.forward(X.unsqueeze(0))[0].numpy()
        fs.append(la.argmax(1))
    raw["fstate"] = pd.Series(np.concatenate(fs), index=raw.index).map(lbl)
    return raw[[sid_col, "window_idx", "fstate"]]


if __name__ == "__main__":
    model = load_model()
    R = []
    # 核对：MIMIC
    mraw = pd.read_csv(SIM / "work/timewindow_raw_full_stay.csv")
    ref = pd.read_pickle(SIM / "simulator/work/windows_train.pkl")[["stay_id", "window_idx", "fstate"]]
    mraw = mraw[mraw.stay_id.isin(set(ref.stay_id))]
    mine = filtered_states(mraw, "stay_id", copy.deepcopy(model))
    m = ref.merge(mine, on=["stay_id", "window_idx"], how="outer", suffixes=("_p4", "_p5"), indicator=True)
    R.append({"check": "MIMIC：窗口集合相同", "value": int((m._merge != "both").sum()), "pass": bool((m._merge == "both").all())})
    diff = int((m.fstate_p4 != m.fstate_p5).sum())
    R.append({"check": f"MIMIC：{len(m):,} 个窗口的过滤态与第四篇不同的个数", "value": diff, "pass": diff == 0})
    print(pd.DataFrame(R).to_string(), flush=True)
    if not all(r["pass"] for r in R):
        pd.DataFrame(R).to_csv(OUTD / "12_核对.csv", index=False, encoding="utf-8-sig")
        raise SystemExit("MIMIC 核对不通过，不计算 eICU")
    if "--mimic-only" in sys.argv:
        raise SystemExit("只做了 MIMIC 核对")
    # eICU
    raw = pd.read_pickle(WORKD / "windows_raw_fullstay.pkl").merge(
        pd.read_pickle(WORKD / "windows_ctier_fullstay.pkl"), on=["patientunitstayid", "window_idx"])
    est = filtered_states(raw, "patientunitstayid", model)
    est.to_pickle(WORKD / "windows_fstate.pkl")
    R.append({"check": "eICU：计算过滤态的窗口数", "value": len(est), "pass": bool(est.fstate.notna().all())})
    pd.DataFrame(R).to_csv(OUTD / "12_核对.csv", index=False, encoding="utf-8-sig")
    print(pd.DataFrame(R).to_string())
