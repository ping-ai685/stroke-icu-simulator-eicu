"""
第五篇 · eICU 数据核查 第 3 步：时间信息、单元类型、离开 ICU 后结局（只输出汇总）

逐项回答：
  - 一天中的时刻：unitadmittime24 是否齐全（可逐小时推出钟点段）；离开时刻 unitdischargetime24 与
    "入科时刻 + unitdischargeoffset" 是否一致（检验能否互相推出）
  - 星期：patient 表没有星期字段（只在此记录字段清单）
  - 单元类型与离开去向：首个单元类型分布；离开去向（Step-Down Unit、Floor、Other ICU 等）
  - 离开后结局（P1a、P1b 的 eICU 对应）：
      直接离开医院 = 存活离开单元，且 hospitaldischargeoffset − unitdischargeoffset ≤ 60 分钟
      同次住院再入 ICU = 同一 patienthealthsystemstayid 中，入科时刻晚于本次离开的下一次单元住院
        （时间按 −hospitaladmitoffset 换算到住院时间轴）
      院内死亡 = hospitaldischargestatus == Expired，时刻 = hospitaldischargeoffset
    在 72 小时内按方案 v1.0 第 2.1 节的事件归属计数
  - 年份：hospitaldischargeyear 分布
  - 交接说明数字复核：队列人数、医院数，合格医院 / 人数
输出：audit/t03_*.csv（计数与比例）
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))
import project_paths  # noqa: E402

E = Path(project_paths.EICU)
HERE = Path(__file__).resolve().parent
OUT = HERE / "audit"
P2 = ROOT / "07_paper2_eicu"

coh = pd.read_csv(P2 / "cohort/patient_level_cohort.csv")
elig = pd.read_csv(P2 / "cohort/hospital_eligibility_frozen.csv")
pt = pd.read_csv(E / "patient.csv.gz")
c = pt[pt.patientunitstayid.isin(coh.patientunitstayid)].copy()
eh = set(elig.loc[elig.eligible == 1, "hospitalid"])
c["eligible"] = c.hospitalid.isin(eh)
R = []


def add(item, value, n=None, d=None, note=""):
    R.append({"item": item, "value": value, "n": n, "denominator": d,
              "pct": None if (n is None or not d) else round(100 * n / d, 1), "note": note})


N = len(c)
add("队列 ICU 住院次数", N)
add("队列病人数（uniquepid）", c.uniquepid.nunique())
add("队列医院数", c.hospitalid.nunique())
add("合格医院数（≥20 人且 ≥50% 窗口有 GCS）", len(eh))
add("合格医院中的病人数", int(c.eligible.sum()), int(c.eligible.sum()), N)

# 年份
for y, n in c.hospitaldischargeyear.value_counts().sort_index().items():
    add("出院年份", int(y), int(n), N)

# 钟点
t24 = pd.to_datetime(c.unitadmittime24, format="%H:%M:%S", errors="coerce")
add("入科时刻 unitadmittime24 可解析", "", int(t24.notna().sum()), N)
d24 = pd.to_datetime(c.unitdischargetime24, format="%H:%M:%S", errors="coerce")
add("离科时刻 unitdischargetime24 可解析", "", int(d24.notna().sum()), N)
adm_min = t24.dt.hour * 60 + t24.dt.minute
dis_min = d24.dt.hour * 60 + d24.dt.minute
pred = (adm_min + c.unitdischargeoffset) % 1440
diff = ((dis_min - pred + 720) % 1440) - 720
add("离科时刻与（入科时刻 + 离科偏移）相差 ≤ 1 分钟", "", int((diff.abs() <= 1).sum()), int(diff.notna().sum()),
    "检验钟点能否沿偏移逐小时推算")
add("离科时刻相差 ≤ 60 分钟", "", int((diff.abs() <= 60).sum()), int(diff.notna().sum()))
# 一天中入科时刻分布（4 小时段）
for b, n in (t24.dt.hour // 4).value_counts().sort_index().items():
    add("入科钟点段（每 4 小时）", int(b), int(n), N)
# 离开时是否晚 7 点至早 7 点（P1b 输入）
alive = c.unitdischargestatus != "Expired"
night = d24.dt.hour.isin(list(range(19, 24)) + list(range(0, 7)))
add("存活离开者中晚 7 点至早 7 点离开", "", int((night & alive).sum()), int(alive.sum()))
add("星期字段", "无", note="patient 表字段：" + ",".join(pt.columns))

# 单元类型
for u, n in c.unittype.value_counts().items():
    add("首个单元类型", u, int(n), N)
for u, n in c.unitstaytype.value_counts().items():
    add("unitstaytype", u, int(n), N)
for u, n in c.unitadmitsource.value_counts(dropna=False).items():
    add("入科来源", str(u), int(n), N)
for u, n in c.loc[alive, "unitdischargelocation"].value_counts(dropna=False).items():
    add("存活离开者的离开去向", str(u), int(n), int(alive.sum()))
add("ICU 内死亡（unitdischargestatus = Expired）", "", int((~alive).sum()), N)
# eICU 数据库中所有单元类型（看有没有 step-down 单元被纳入）
for u, n in pt.unittype.value_counts().items():
    add("eICU 全库单元类型（全部住院次数）", u, int(n), len(pt))

# 离开后结局
c["dis_h"] = -c.hospitaladmitoffset + c.unitdischargeoffset          # 本次离开在住院时间轴上的分钟
oth = pt[pt.patienthealthsystemstayid.isin(c.patienthealthsystemstayid)][
    ["patienthealthsystemstayid", "patientunitstayid", "hospitaladmitoffset", "unittype", "unitstaytype"]].copy()
oth["adm_h"] = -oth.hospitaladmitoffset
m = c[["patientunitstayid", "patienthealthsystemstayid", "dis_h"]].merge(
    oth.rename(columns={"patientunitstayid": "nxt"}), on="patienthealthsystemstayid")
m = m[(m.nxt != m.patientunitstayid) & (m.adm_h >= m.dis_h - 1)]
nxt = m.sort_values("adm_h").groupby("patientunitstayid").first()
c = c.join(nxt[["adm_h", "unittype", "unitstaytype"]].rename(
    columns={"adm_h": "re_adm", "unittype": "re_unit", "unitstaytype": "re_type"}), on="patientunitstayid")
c["gap_re"] = (c.re_adm - c.dis_h) / 60
c["gap_dc"] = (c.hospitaldischargeoffset - c.unitdischargeoffset) / 60
a = c[alive].copy()
NA = len(a)
direct = a.gap_dc <= 1
add("存活离开者：直接离开医院（出院距离开单元 ≤ 1 小时）", "", int(direct.sum()), NA)
add("存活离开者：出院时刻早于离开单元（记录矛盾）", "", int((a.gap_dc < 0).sum()), NA)
w = a[~direct]
NW = len(w)
add("转院内其他单元者（进入 P1b）", "", NW, NA)
re_any = w.gap_re.notna()
add("P1b：同次住院中之后还有 eICU 单元住院（任何时间）", "", int(re_any.sum()), NW)
add("P1b：离开后紧接（≤ 1 小时）进入另一 eICU 单元", "", int((w.gap_re <= 1).sum()), NW,
    "这些是单元间转移，按方案应视为 ICU 停留的延续，不是再入")
add("P1b：再入 ICU 1–72 小时（不含紧接转移）", "", int(((w.gap_re > 1) & (w.gap_re <= 72)).sum()), NW)
add("P1b：再入 ICU 0–72 小时（含紧接转移）", "", int((w.gap_re <= 72).sum()), NW)
dead = w.hospitaldischargestatus == "Expired"
add("P1b：院内死亡（任何时间）", "", int(dead.sum()), NW)
add("P1b：院内死亡在离开后 72 小时内", "", int((dead & (w.gap_dc <= 72)).sum()), NW)
add("P1b：出院在离开后 72 小时内（存活）", "", int((~dead & (w.gap_dc <= 72)).sum()), NW)
add("hospitaldischargestatus 缺失（全队列）", "", int(c.hospitaldischargestatus.isna().sum()), N)
add("hospitaldischargeoffset 缺失（全队列）", "", int(c.hospitaldischargeoffset.isna().sum()), N)
for u, n in w.loc[w.gap_re <= 72, "re_type"].value_counts().items():
    add("72 小时内下一次单元住院的 unitstaytype", u, int(n), int((w.gap_re <= 72).sum()))
for u, n in a.loc[direct, "hospitaldischargelocation"].value_counts(dropna=False).items():
    add("直接离开医院者的出院去向", str(u), int(n), int(direct.sum()))
# 离开去向为 Step-Down 的人中，之后有 eICU 单元记录的比例（看 SDU 是否被 eICU 监测）
sdu = a.unitdischargelocation.fillna("").str.contains("Step-Down", case=False)
add("离开去向为 Step-Down 者", "", int(sdu.sum()), NA)
add("离开去向为 Step-Down 者中，紧接（≤ 1 小时）有下一个 eICU 单元住院", "", int((sdu & (a.gap_re <= 1)).sum()),
    int(sdu.sum()))
oi = a.unitdischargelocation.fillna("").str.contains("Other ICU|^ICU$", case=False)
add("离开去向为 Other ICU / ICU 者", "", int(oi.sum()), NA)
add("离开去向为 Other ICU / ICU 者中，紧接有下一个 eICU 单元住院", "", int((oi & (a.gap_re <= 1)).sum()), int(oi.sum()))

# 按医院：离开去向为 Step-Down 的比例（看是否集中在少数医院）
hs = a.assign(sdu=sdu).groupby("hospitalid").agg(n=("sdu", "size"), sdu=("sdu", "mean"))
hs = hs[hs.n >= 20]
add("≥20 名存活离开者的医院数", "", len(hs))
add("其中 Step-Down 去向 ≥ 10% 的医院", "", int((hs.sdu >= 0.10).sum()), len(hs))
add("其中 Step-Down 去向 ≥ 30% 的医院", "", int((hs.sdu >= 0.30).sum()), len(hs))
add("医院 Step-Down 比例中位数（%）", round(100 * hs.sdu.median(), 1))

pd.DataFrame(R).to_csv(OUT / "t03_time_unit_outcome.csv", index=False)
print(pd.DataFrame(R).to_string(max_colwidth=60))
