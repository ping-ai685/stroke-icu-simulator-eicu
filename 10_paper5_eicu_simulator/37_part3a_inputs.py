"""
第五篇第三部分 a（方案 v0.3 第 1 节）：其余转出条件与去向模块输入的核实。不看任何结局。
只用逐小时组成（第二部分 v1.1 输入，即 U1 的输入）、病人固定输入和 MIMIC 建模期（≤2016）的同一定义，输出汇总数。
  1 各组成条件未满足的 ICU 小时比例：eICU 主分析人群对 MIMIC 建模期；eICU 各医院（病人 ≥ 20）的中位数、四分位数、范围。
    MIMIC 的 GCS 无记录给出 6 小时与 8 小时两种口径（U1 用 8 小时）。
  2 代谢条件的组成（eICU：检验 / 事件 / 胰岛素泵入）。
  3 去向模块的输入：单元类型（逐小时）、是否在中间监护（inter）、入科来源、钟点段分布，eICU 对 MIMIC 建模期。
  4 筛查标记（事先写定，只用于提示临床审核人重点看哪些，不据此修改任何规则）：
    eICU 与 MIMIC 之比 > 1.5 或 < 0.67，且绝对差 ≥ 2 个百分点。
输出：audit/t37_components.csv、audit/t37_destination_inputs.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch  # noqa: F401

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p5_frozen as PF  # noqa: E402
import simlib as S  # noqa: E402

AUD = HERE / "audit"
T = S.load_tables(HERE / "work_var/P2_U1")
P, H = T["P"], T["H"]
prim = set(P.index[P.primary])
comp = pd.read_pickle(HERE / "work/hourly_components.pkl").rename(columns={"sid": "stay_id"})
E = H[H.stay_id.isin(prim)][["stay_id", "k", "unit_type", "inter", "clock_block", "met03"]].merge(
    comp, on=["stay_id", "k"], how="left", validate="one_to_one")
E["hospitalid"] = E.stay_id.map(P.hospitalid)
E["R1"], E["N1"] = E.R_U1a, E.N_unk_U1
E["M"] = E.M_lab | E.M_evt | E.M_ins
E["neuro"] = E.N1 | E.N_drop | E.N_sed | E.N_rass | E.N_seiz
assert (~(E.R1 | E.C | E.CBP | E.P | E.M | E.neuro) == E.met03).all(), "组成与 U1 的 met03 不一致"

Mh = pd.read_pickle(PF.P4.parent / "paper4_formal/work/hourly.pkl")
Mp = S.load_tables(PF.WORK)["P"]
Hm = S.load_tables(PF.WORK)["H"]
Mh = Mh[Mh.stay_id.map(Mp.split) == "dev"]
Mh["N6"], Mh["N8"] = Mh.N_unk0 | Mh.N_gap6, Mh.N_unk0 | Mh.N_gap8

CRIT = [("呼吸支持（U1）", "R1", "R"), ("升压药泵入", "C", "C"), ("静脉降压药泵入", "CBP", "CBP"),
        ("再灌注后 24 小时内", "P", "P"), ("代谢异常或治疗", "M", "M"), ("持续镇静", "N_sed", "N_sed"),
        ("RASS 深镇静", "N_rass", "N_rass"), ("癫痫发作", "N_seiz", "N_seiz"), ("GCS 确认下降", "N_drop", "N_drop2"),
        ("GCS 无记录（eICU 8 小时，计只有总分；MIMIC 6 小时）", "N1", "N6"),
        ("GCS 无记录（eICU 8 小时，计只有总分；MIMIC 8 小时）", "N1", "N8")]
big = P[P.primary].groupby("hospitalid").size()
big = set(big.index[big >= 20])
rows = []
for lab, ce, cm in CRIT:
    e, m = 100 * E[ce].mean(), 100 * Mh[cm].mean()
    hv = 100 * E[E.hospitalid.isin(big)].groupby("hospitalid")[ce].mean()
    ratio = e / m if m > 0 else np.nan
    flag = bool((ratio > 1.5 or ratio < 1 / 1.5) and abs(e - m) >= 2) if m > 0 else e >= 2
    rows.append({"criterion": lab, "eICU_pct": round(e, 1), "MIMIC_dev_pct": round(m, 1), "ratio": round(ratio, 2),
                 "hosp_median": round(hv.median(), 1), "hosp_q1": round(hv.quantile(.25), 1),
                 "hosp_q3": round(hv.quantile(.75), 1), "hosp_min": round(hv.min(), 1), "hosp_max": round(hv.max(), 1),
                 "n_hospitals": len(hv), "screen_flag": flag})
for lab, c in [("代谢：检验异常", "M_lab"), ("代谢：事件（如输血、高渗盐水、甘露醇）", "M_evt"), ("代谢：胰岛素泵入", "M_ins")]:
    rows.append({"criterion": lab, "eICU_pct": round(100 * E[c].mean(), 1), "MIMIC_dev_pct": None,
                 "note": "MIMIC 只有合并的代谢条件"})
rows.append({"criterion": "六项全部满足（U1）", "eICU_pct": round(100 * E.met03.mean(), 1),
             "MIMIC_dev_pct": round(100 * Hm[Hm.stay_id.map(Mp.split) == "dev"].met03.mean(), 1)})
rows.append({"criterion": "ICU 小时数", "eICU_pct": len(E), "MIMIC_dev_pct": len(Mh)})
C = pd.DataFrame(rows)
C.to_csv(AUD / "t37_components.csv", index=False, encoding="utf-8-sig")

# 3 去向模块的输入
Hd = Hm[Hm.stay_id.map(Mp.split) == "dev"]
dest = []
for var in ["unit_type", "inter", "clock_block"]:
    a = E[var].value_counts(normalize=True).mul(100).round(1)
    b = Hd[var].value_counts(normalize=True).mul(100).round(1)
    for v in sorted(set(a.index) | set(b.index), key=str):
        dest.append({"input": var + "（逐小时）", "value": v, "eICU_pct": a.get(v, 0.0), "MIMIC_dev_pct": b.get(v, 0.0)})
a = P[P.primary].entry.value_counts(normalize=True).mul(100).round(1)
b = Mp[Mp.split == "dev"].entry.value_counts(normalize=True).mul(100).round(1)
for v in sorted(set(a.index) | set(b.index), key=str):
    dest.append({"input": "entry（每位病人）", "value": v, "eICU_pct": a.get(v, 0.0), "MIMIC_dev_pct": b.get(v, 0.0)})
D = pd.DataFrame(dest)
D["screen_flag"] = [bool(((e / m > 1.5) or (e / m < 1 / 1.5)) and abs(e - m) >= 2) if m > 0 else e >= 2
                    for e, m in zip(D.eICU_pct, D.MIMIC_dev_pct)]
D.to_csv(AUD / "t37_destination_inputs.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 220, "display.max_colwidth", 60)
print(C.to_string(index=False))
print(D.to_string(index=False))
