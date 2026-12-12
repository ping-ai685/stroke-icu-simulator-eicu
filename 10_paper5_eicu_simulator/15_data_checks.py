"""
第五篇 · 分析方案 v1.0 第 10 节第 3 步：数据检查（结果出来前，先确认数据管道本身）

1. 格式：用第四篇的 simlib.load_tables 读 work_eicu/，与 MIMIC 表比较列名与类型；取值范围
2. 逻辑检查（第四篇方案 7.3 在数据层面的对应，必须全部为 0）
3. 各预测时点（0 / 24 / 48 / 72 小时）的人数，以及之后 24 / 48 / 72 小时内删失的人数（主分析人群、扩展人群）
4. 转出条件各组成部分的逐小时覆盖，与核查表（2026-11-11）对照
只报告计数与比例；不计算任何模型预测或评价指标。
输出：extract/15_数据检查.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
P4 = HERE.parent / "09_icu_simulator" / "simulator"
sys.path.insert(0, str(P4))
import simlib as S  # noqa: E402

R = []


def rec(group, item, value, ok=None, note=""):
    R.append({"group": group, "item": item, "value": value, "pass": ok, "note": note})


T = S.load_tables(HERE / "work_eicu")
M = S.load_tables(P4 / "work")
for k in ["P", "H", "D20", "D2", "A", "PB"]:
    need = set(M[k].columns) - set(T[k].columns) - {"subject_id", "hadm_id", "careunit", "anchor_year_group", "approx_year",
                                                    "anchor_year", "split_by_group", "first_careunit", "last_careunit",
                                                    "outtime", "end_h", "gender", "stroke_subtype", "dest", "readmit_h",
                                                    "death_h", "exit_fstate", "exit_ready", "thrombolysis", "truncated",
                                                    "dischtime", "deathtime", "discharge_location", "readmit_time",
                                                    "d_dis", "d_death", "d_re"}
    rec("1 格式", f"{k} 缺少第四篇表中的列", ", ".join(sorted(need)) or "无", len(need) == 0)
H, P = T["H"], T["P"]
dom = {"fstate": {-1, 0, 1, 2, 3}, "clock_block": set(range(6)), "subtype": {"AIS", "ICH", "SAH"},
       "conf_cat": {"none", "c0_6", "c6_24", "c24_72", "c72p"}, "y_dest": {0, 1, 2}}
Hp = H[H.stay_id.map(P.extended)]
for c, s in dom.items():
    bad = set(Hp[c].dropna().unique()) - s
    rec("1 格式", f"逐小时表 {c} 取值超出范围（类型明确者）", sorted(map(str, bad)) or "无", not bad)
rec("1 格式", "入科来源取值", ", ".join(sorted(P.entry.unique())), set(P.entry) <= {"ED", "OR", "direct", "prior_ICU", "ward"})

# 2 逻辑检查
g = H.groupby("stay_id")
rec("2 逻辑", "每段的行数 = K + 1", int((g.size() != P.K.reindex(g.size().index) + 1).sum()), None)
R[-1]["pass"] = R[-1]["value"] == 0
nd = int((H.y_death & (H.k != H.K)).sum())
rec("2 逻辑", "死亡标记不在最后一行", nd, nd == 0)
md = int((g.y_death.sum() > 1).sum())
rec("2 逻辑", "一段内多于一次死亡", md, md == 0)
ex_died = int((H.y_death & (H.y_dest == 2)).sum())
rec("2 逻辑", "同一行既死亡又离开", ex_died, ex_died == 0)
cens_exit = int(H[H.stay_id.map(P.censored)].y_dest.eq(2).sum())
rec("2 逻辑", "删失段出现'离开'标签", cens_exit, cens_exit == 0)
nconf = int((H.confirmed_now & (H.run_h < 6)).sum())
rec("2 逻辑", "未连续满足 6 小时即确认", nconf, nconf == 0)
ee = int((H.ever_conf & H.h_since_conf.isna()).sum() + (~H.ever_conf & H.h_since_conf.notna()).sum())
rec("2 逻辑", "已确认与确认后时间不一致", ee, ee == 0)
PB = T["PB"]
pe = PB.groupby("stay_id").agg(n_ev=("y_post", lambda y: int((y > 0).sum())), hmax=("h", "max"))
rec("2 逻辑", "离开后阶段多于一个事件", int((pe.n_ev > 1).sum()), int((pe.n_ev > 1).sum()) == 0)
rec("2 逻辑", "离开后阶段超过 72 小时", int((pe.hmax > 71).sum()), int((pe.hmax > 71).sum()) == 0)
A = T["A"]
both = set(A.index[A.direct_leave]) & set(PB.stay_id)
rec("2 逻辑", "直接离开医院者出现在 P1b", len(both), len(both) == 0)

# 3 各时点人数与删失
for pop, mask in [("主分析人群", P.primary), ("扩展人群", P.extended)]:
    ids = set(P.index[mask])
    rec("3 人数", f"{pop}：段数 / 医院数", f"{len(ids):,} / {P.loc[list(ids), 'hospitalid'].nunique()}")
    for k in [0, 24, 48, 72]:
        lm = H[H.stay_id.isin(ids) & (H.k == k)].join(P[["K", "censored", "trunc"]].rename(columns=lambda c: "p_" + c), on="stay_id")
        txt = []
        for h in [24, 48, 72]:
            cen = (lm.p_censored & (lm.p_K <= lm.k + h - 1)).sum()
            txt.append(f"{h}h 内删失 {cen}（{100 * cen / len(lm):.1f}%）")
        rec("3 人数", f"{pop}：第 {k} 小时时点", f"{len(lm):,} 人；" + "；".join(txt))
rec("3 人数", "主分析人群中删失的段（SDU / Other ICU 无紧接记录）", int(P[P.primary].censored.sum()))
rec("3 人数", "主分析人群中 30 天截断的段", int(P[P.primary].trunc.sum()))

# 4 覆盖（与核查表对照）
pri = H[H.stay_id.map(P.primary)]
for c, ref in [("N_unk", "核查表：合格医院 6 小时内有 GCS 的小时 83.3%（即未知约 16.7%）"),
               ("R", "MIMIC 35.2%"), ("C", "MIMIC 7.7%"), ("CBP", "MIMIC 5.4%"), ("N_sed", "MIMIC 14.1%"),
               ("P", "MIMIC 3.0%")]:
    rec("4 覆盖（主分析人群，小时比例）", c, f"{100 * pri[c].mean():.1f}%", None, ref)
rec("4 覆盖（主分析人群，小时比例）", "met03（六项全部满足）", f"{100 * pri.met03.mean():.1f}%", None, "MIMIC 主分析见第四篇")
out = pd.DataFrame(R)
out.to_csv(HERE / "extract" / "15_数据检查.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 220)
print(out.to_string(max_colwidth=90))
fails = out[out["pass"] == False]  # noqa: E712
print("逻辑与格式检查全部通过" if fails.empty else f"不通过 {len(fails)} 项")
