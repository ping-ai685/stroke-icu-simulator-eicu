"""
第五篇 · eICU 数据核查 第 2 步：v0.3 转出条件各组成部分能否逐小时判断（只输出汇总）

队列：第二篇冻结队列（07_paper2_eicu/cohort/patient_level_cohort.csv，8,279 次首个 ICU 单元住院），
另报告 39 家合格医院（≥20 人且 ≥50% 窗口有 GCS）的子集。观察期：入科至离科，最长 720 小时。

每个组成部分报告：
  - 住院层面：有 ≥1 条相关记录的住院比例
  - 医院层面：该接口在本院队列中"被使用"（≥1 条记录的住院 ≥ 10%）的医院数，以及这些医院覆盖的住院比例
    （接口没被使用的医院里，"没有记录"不能解释为"没有这项治疗"）
  - 时间：是否有分钟级时间偏移；能否得到开始 / 停止（区间）还是只有零散的记录时点
  - GCS、检验：按 v0.2 有效期规则计算逐小时"已知"比例（GCS 6 小时、常规检验 24 小时）
另：检验抽血时刻按地区的钟点分布（推算 time24 字段的时区）。

本步骤只做匹配和计数，所用字符串规则写在下面，属于审计用的初步匹配；正式的映射表在方案中锁定。
输出：audit/t02_*.csv
"""
import re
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
CH = 5_000_000
MAXM = 720 * 60

pt = pd.read_csv(E / "patient.csv.gz")
coh = pd.read_csv(P2 / "cohort/patient_level_cohort.csv", usecols=["patientunitstayid"])
c = pt[pt.patientunitstayid.isin(coh.patientunitstayid)].set_index("patientunitstayid")
elig = pd.read_csv(P2 / "cohort/hospital_eligibility_frozen.csv")
EH = set(elig.loc[elig.eligible == 1, "hospitalid"])
c["eligible"] = c.hospitalid.isin(EH)
c["end_min"] = c.unitdischargeoffset.clip(upper=MAXM)
IDS = set(c.index)
hosp_of = c.hospitalid
print(f"队列 {len(c):,}，合格医院 {len(EH)} 家 / {c.eligible.sum():,} 人", flush=True)


def read(table, cols, filt):
    acc = []
    for ch in pd.read_csv(E / f"{table}.csv.gz", usecols=cols, chunksize=CH, low_memory=False):
        ch = ch[ch.patientunitstayid.isin(IDS)]
        acc.append(ch[filt(ch)])
    print(f"  已读 {table}", flush=True)
    return pd.concat(acc, ignore_index=True)


def within_stay(df, off):
    end = df.patientunitstayid.map(c.end_min)
    return df[(df[off] >= 0) & (df[off] <= end)]


def has(s, pat):
    return s.fillna("").str.contains(pat, case=False, regex=True)


# ---------------------------------------------------------------------------
# 读取各表中需要的记录
# ---------------------------------------------------------------------------
VASO = r"norepi|levophed|epineph|adrenalin|phenyleph|neo-?syn|dopamin|dobutam|vasopressin|milrin"
BP = r"nicardip|cardene|clevid|cleviprex|labetal|esmolol|brevibloc|nitropruss|nipride"
SED = r"propofol|diprivan|midazol|versed|dexmed|precedex|loraz|ativan"
INS = r"insulin"
HYP = r"3\s?%|23\.4|hypertonic|3% ns"
MAN = r"mannitol|osmitrol"
RBC = r"prbc|rbc|packed|red blood|transfus|platelet|ffp|fresh frozen|plasma|cryo"
LYS = r"alteplase|activase|\bt-?pa\b|tenecteplase|tnkase|\btnk\b"

inf = read("infusionDrug", ["patientunitstayid", "infusionoffset", "drugname", "drugrate"],
           lambda x: has(x.drugname, "|".join([VASO, BP, SED, INS, HYP, MAN, RBC, LYS])))
inf = within_stay(inf, "infusionoffset")
inf = inf[~has(inf.drugname, r"sodium chloride 0\.9|0\.9 ?%|heparin") | has(inf.drugname, "|".join([VASO, BP, SED, INS]))]
med = read("medication", ["patientunitstayid", "drugstartoffset", "drugstopoffset", "drugname", "routeadmin",
                          "drugordercancelled"],
           lambda x: has(x.drugname, "|".join([VASO, BP, SED, INS, HYP, MAN, LYS])))
med = med[med.drugordercancelled.fillna("No") != "Yes"]
trt = read("treatment", ["patientunitstayid", "treatmentoffset", "treatmentstring"], lambda x: x.treatmentstring.notna())
nc = read("nurseCharting", ["patientunitstayid", "nursingchartoffset", "nursingchartcelltypevallabel",
                            "nursingchartcelltypevalname", "nursingchartvalue"],
          lambda x: x.nursingchartcelltypevallabel.isin(
              ["Glasgow coma score", "Sedation Scale/Score/Goal", "RASS", "O2 Admin Device", "O2 L/%",
               "Score (Glasgow Coma Scale)", "Best Motor Response", "Best Eye Response", "ICP"]) |
          has(x.nursingchartcelltypevallabel, "seiz"))
rc = read("respiratoryCharting", ["patientunitstayid", "respchartoffset", "respchartvaluelabel", "respchartvalue"],
          lambda x: has(x.respchartvaluelabel, r"O2 Device|Oxygen Delivery Method|Respiratory Device|CPAP|BiPAP|"
                                               r"Vent Rate|Mechanical Ventilator Mode|Ventilator Mode|LPM O2|Flow"))
na = read("nurseAssessment", ["patientunitstayid", "nurseassessoffset", "celllabel", "cellattribute",
                              "cellattributevalue"],
          lambda x: has(x.celllabel, "seiz") | has(x.cellattribute, "seiz") | has(x.cellattributevalue, "seiz"))
dx = read("diagnosis", ["patientunitstayid", "diagnosisoffset", "diagnosisstring"], lambda x: has(x.diagnosisstring, "seizure"))
LABS = {"sodium": "sodium", "potassium": "potassium", "glucose": "glucose", "pH": "pH", "lactate": "lactate",
        "Hgb": "Hgb", "platelets x 1000": "platelets"}
lab = read("lab", ["patientunitstayid", "labresultoffset", "labname", "labresult"], lambda x: x.labname.isin(LABS))
io = read("intakeOutput", ["patientunitstayid", "intakeoutputoffset", "celllabel", "cellpath"],
          lambda x: has(x.celllabel, r"prbc|rbc|packed|blood|platelet|ffp|plasma|cryo|mannitol|3%|hypertonic"))

# 把出现的类别值存成计数表，便于核对字符串规则（只有类别值与计数）
vc = []
for name, s in [("nurse O2 Admin Device", nc.loc[nc.nursingchartcelltypevallabel == "O2 Admin Device", "nursingchartvalue"]),
                ("nurse Sedation Scale", nc.loc[nc.nursingchartcelltypevalname == "Sedation Scale", "nursingchartvalue"]),
                ("resp O2 Device", rc.loc[rc.respchartvaluelabel == "O2 Device", "respchartvalue"]),
                ("resp Oxygen Delivery Method", rc.loc[rc.respchartvaluelabel == "Oxygen Delivery Method", "respchartvalue"]),
                ("nurseAssessment seizure label", na.celllabel + " | " + na.cellattribute + " | " + na.cellattributevalue.astype(str)),
                ("diagnosis seizure", dx.diagnosisstring),
                ("medication thrombolytic name", med.loc[has(med.drugname, LYS), "drugname"]),
                ("infusion thrombolytic name", inf.loc[has(inf.drugname, LYS), "drugname"]),
                ("intakeOutput blood/osmotic label", io.celllabel)]:
    v = s.astype(str).str.strip().value_counts().head(40)
    vc += [{"source": name, "value": k, "n_rows": int(n)} for k, n in v.items()]
pd.DataFrame(vc).to_csv(OUT / "t02_category_values.csv", index=False)

# ---------------------------------------------------------------------------
# 组成部分的匹配规则（审计用）
# ---------------------------------------------------------------------------
dev = nc[nc.nursingchartcelltypevallabel == "O2 Admin Device"]
rdev = rc[rc.respchartvaluelabel.isin(["O2 Device", "Oxygen Delivery Method", "Respiratory Device"])]
HF = r"high ?flow|hfnc|hfn|optiflow|vapotherm|airvo|heated"
NIV = r"bipap|bi-pap|cpap|nippv|niv|non-?invasive|nppv|bilevel"
INV = r"vent|ett|endotrach|trach|intubat"
C = {}
C["呼吸：高流量吸氧"] = [("nurseCharting O2 Admin Device", within_stay(dev[has(dev.nursingchartvalue, HF)], "nursingchartoffset"), "nursingchartoffset"),
                    ("respiratoryCharting 氧疗方式", within_stay(rdev[has(rdev.respchartvalue, HF)], "respchartoffset"), "respchartoffset")]
C["呼吸：无创通气"] = [("nurseCharting O2 Admin Device", within_stay(dev[has(dev.nursingchartvalue, NIV)], "nursingchartoffset"), "nursingchartoffset"),
                   ("respiratoryCharting 氧疗方式/CPAP", within_stay(rc[has(rc.respchartvalue, NIV) | (rc.respchartvaluelabel == "CPAP")], "respchartoffset"), "respchartoffset"),
                   ("treatment 无创通气", within_stay(trt[has(trt.treatmentstring, r"non-invasive ventilation")], "treatmentoffset"), "treatmentoffset")]
C["呼吸：有创通气（明确有创）"] = [("treatment mechanical ventilation", within_stay(trt[has(trt.treatmentstring, r"\|mechanical ventilation")], "treatmentoffset"), "treatmentoffset"),
                        ("respiratoryCharting 呼吸机频率/模式", within_stay(rc[rc.respchartvaluelabel.isin(["Vent Rate", "Mechanical Ventilator Mode"])], "respchartoffset"), "respchartoffset"),
                        ("nurseCharting O2 Admin Device = 呼吸机/气管插管", within_stay(dev[has(dev.nursingchartvalue, INV)], "nursingchartoffset"), "nursingchartoffset")]
C["循环：升压药持续泵入"] = [("infusionDrug", inf[has(inf.drugname, VASO)], "infusionoffset"),
                    ("treatment vasopressors", within_stay(trt[has(trt.treatmentstring, r"vasopressors")], "treatmentoffset"), "treatmentoffset")]
C["循环：持续静脉降压药"] = [("infusionDrug（尼卡地平、氯维地平、拉贝洛尔、艾司洛尔、硝普钠）", inf[has(inf.drugname, BP)], "infusionoffset"),
                    ("treatment 静脉降压药（不能区分泵入/推注）", within_stay(trt[has(trt.treatmentstring, r"antihypertensive|vasodilating agent - IV|vasodilator") & has(trt.treatmentstring, BP)], "treatmentoffset"), "treatmentoffset")]
C["意识：持续镇静"] = [("infusionDrug（丙泊酚、咪达唑仑、右美托咪定、劳拉西泮）", inf[has(inf.drugname, SED)], "infusionoffset"),
                 ("treatment sedative agent", within_stay(trt[has(trt.treatmentstring, r"sedative")], "treatmentoffset"), "treatmentoffset")]
sedsc = nc[nc.nursingchartcelltypevalname.isin(["Sedation Score"]) | (nc.nursingchartcelltypevallabel == "RASS")]
C["意识：躁动（RASS ≥ +3）"] = [("nurseCharting 镇静评分 / RASS（任何记录）", within_stay(sedsc, "nursingchartoffset"), "nursingchartoffset"),
                          ("其中数值 ≥ 3", within_stay(sedsc[pd.to_numeric(sedsc.nursingchartvalue, errors="coerce") >= 3], "nursingchartoffset"), "nursingchartoffset")]
C["意识：癫痫发作"] = [("nurseAssessment 癫痫相关条目", within_stay(na, "nurseassessoffset"), "nurseassessoffset"),
                 ("nurseCharting 癫痫相关标签", within_stay(nc[has(nc.nursingchartcelltypevallabel, "seiz")], "nursingchartoffset"), "nursingchartoffset"),
                 ("diagnosis 癫痫（问题列表录入时间）", within_stay(dx, "diagnosisoffset"), "diagnosisoffset"),
                 ("treatment seizure therapy（治疗，不等于发作）", within_stay(trt[has(trt.treatmentstring, r"seizure therapy|anticonvulsant")], "treatmentoffset"), "treatmentoffset")]
C["代谢：高渗盐水"] = [("infusionDrug", inf[has(inf.drugname, HYP)], "infusionoffset"),
                 ("treatment", within_stay(trt[has(trt.treatmentstring, r"hypertonic")], "treatmentoffset"), "treatmentoffset")]
C["代谢：甘露醇"] = [("infusionDrug / medication", pd.concat([inf.loc[has(inf.drugname, MAN), ["patientunitstayid", "infusionoffset"]],
                                                   within_stay(med[has(med.drugname, MAN)], "drugstartoffset").rename(columns={"drugstartoffset": "infusionoffset"})[["patientunitstayid", "infusionoffset"]]]), "infusionoffset"),
                ("treatment", within_stay(trt[has(trt.treatmentstring, r"mannitol")], "treatmentoffset"), "treatmentoffset")]
C["代谢：持续静脉胰岛素"] = [("infusionDrug", inf[has(inf.drugname, INS)], "infusionoffset"),
                    ("treatment insulin continuous infusion", within_stay(trt[has(trt.treatmentstring, r"insulin\|continuous infusion")], "treatmentoffset"), "treatmentoffset")]
C["代谢：输血"] = [("intakeOutput 血制品", within_stay(io[has(io.celllabel, r"prbc|rbc|packed|blood|platelet|ffp|plasma|cryo")], "intakeoutputoffset"), "intakeoutputoffset"),
               ("infusionDrug 血制品", inf[has(inf.drugname, RBC) & ~has(inf.drugname, VASO + "|" + SED + "|" + INS)], "infusionoffset"),
               ("treatment blood product administration", within_stay(trt[has(trt.treatmentstring, r"blood product")], "treatmentoffset"), "treatmentoffset")]

rows = []
N, NE = len(c), int(c.eligible.sum())
for comp, srcs in C.items():
    allst = set()
    for name, df, off in srcs:
        st = set(df.patientunitstayid)
        allst |= st
        h = pd.Series(1, index=list(st)).groupby(hosp_of.reindex(list(st)).values).size() if st else pd.Series(dtype=int)
        hn = c.groupby("hospitalid").size()
        use = (h.reindex(hn.index).fillna(0) / hn) >= 0.10
        rows.append({"component": comp, "source": name, "n_records": len(df), "stays_with_record": len(st),
                     "pct_stays": round(100 * len(st) / N, 1),
                     "pct_stays_eligible": round(100 * len(st & set(c.index[c.eligible])) / NE, 1),
                     "hospitals_using(>=10% stays)": int(use.sum()),
                     "pct_stays_in_using_hospitals": round(100 * c.hospitalid.isin(use.index[use]).mean(), 1)})
    st = allst
    hn = c.groupby("hospitalid").size()
    h = pd.Series(1, index=list(st)).groupby(hosp_of.reindex(list(st)).values).size() if st else pd.Series(dtype=int)
    use = (h.reindex(hn.index).fillna(0) / hn) >= 0.10
    rows.append({"component": comp, "source": "任一来源合计", "n_records": None, "stays_with_record": len(st),
                 "pct_stays": round(100 * len(st) / N, 1),
                 "pct_stays_eligible": round(100 * len(st & set(c.index[c.eligible])) / NE, 1),
                 "hospitals_using(>=10% stays)": int(use.sum()),
                 "pct_stays_in_using_hospitals": round(100 * c.hospitalid.isin(use.index[use]).mean(), 1)})

# 接口层面：infusionDrug 在各医院是否被使用（任何药物，不只上面这些）
anyinf = read("infusionDrug", ["patientunitstayid"], lambda x: x.patientunitstayid.notna())
s = set(anyinf.patientunitstayid)
hn = c.groupby("hospitalid").size()
hu = c.assign(x=c.index.isin(s)).groupby("hospitalid").x.mean()
rows.append({"component": "接口：infusionDrug（任何药物）", "source": "", "stays_with_record": len(s),
             "pct_stays": round(100 * len(s) / N, 1), "pct_stays_eligible": round(100 * len(s & set(c.index[c.eligible])) / NE, 1),
             "hospitals_using(>=10% stays)": int((hu >= 0.10).sum()),
             "pct_stays_in_using_hospitals": round(100 * c.hospitalid.isin(hu.index[hu >= 0.10]).mean(), 1),
             "n_records": f"医院总数 {len(hn)}；完全没有 infusionDrug 的医院 {int((hu == 0).sum())}"})
pd.DataFrame(rows).to_csv(OUT / "t02_component_coverage.csv", index=False)

# ---------------------------------------------------------------------------
# 逐小时"已知"比例：GCS（6 小时有效）、常规检验（24 小时有效）
# ---------------------------------------------------------------------------
def hourly_known(times, valid_min, label):
    """times：DataFrame[patientunitstayid, t]（分钟）。返回总小时数、已知小时数，按全队列 / 合格医院。"""
    t = times.sort_values(["patientunitstayid", "t"]).groupby("patientunitstayid").t.apply(np.asarray)
    tot = known = tot_e = known_e = 0
    first_known = []
    for sid, r in c.iterrows():
        K = int(r.end_min // 60)
        ks = np.arange(K + 1) * 60
        arr = t.get(sid)
        if arr is None or len(arr) == 0:
            kn = 0
        else:
            idx = np.searchsorted(arr, ks, side="right") - 1
            ok = idx >= 0
            last = np.where(ok, arr[np.clip(idx, 0, None)], -1e9)
            kn = int(((ks - last) <= valid_min).sum())
        tot += K + 1
        known += kn
        if r.eligible:
            tot_e += K + 1
            known_e += kn
    return {"item": label, "hours": tot, "known_hours": known, "pct_known": round(100 * known / tot, 1),
            "hours_eligible": tot_e, "pct_known_eligible": round(100 * known_e / tot_e, 1)}


g = nc[(nc.nursingchartcelltypevallabel == "Glasgow coma score") &
       nc.nursingchartcelltypevalname.isin(["Eyes", "Motor"])].copy()
g["v"] = pd.to_numeric(g.nursingchartvalue, errors="coerce")
g = g.dropna(subset=["v"]).pivot_table(index=["patientunitstayid", "nursingchartoffset"],
                                       columns="nursingchartcelltypevalname", values="v", aggfunc="last").dropna().reset_index()
gt = g.rename(columns={"nursingchartoffset": "t"})[["patientunitstayid", "t"]]
gt = gt[gt.t >= -360]
gtot = nc[(nc.nursingchartcelltypevallabel == "Glasgow coma score") & (nc.nursingchartcelltypevalname == "GCS Total")].copy()
gtot = gtot[pd.to_numeric(gtot.nursingchartvalue, errors="coerce").notna()]
gtt = gtot.rename(columns={"nursingchartoffset": "t"})[["patientunitstayid", "t"]]
gtt = gtt[gtt.t >= -360]
H = [hourly_known(gt, 360, "GCS 睁眼+运动分（nurseCharting），6 小时内有记录"),
     hourly_known(pd.concat([gt, gtt]), 360, "GCS 睁眼+运动分 或 GCS 总分，6 小时内有记录"),
     hourly_known(gt, 240, "GCS 睁眼+运动分，4 小时内有记录（敏感性）"),
     hourly_known(gt, 480, "GCS 睁眼+运动分，8 小时内有记录（敏感性）")]
lab["v"] = pd.to_numeric(lab.labresult, errors="coerce")
lab = lab.dropna(subset=["v"])
routine = lab[lab.labname.isin(["sodium", "potassium", "glucose", "Hgb", "platelets x 1000"])]
lt = routine.rename(columns={"labresultoffset": "t"})[["patientunitstayid", "t"]]
lt = lt[lt.t >= -1440]
H.append(hourly_known(lt, 1440, "常规检验（钠、钾、血糖、血红蛋白、血小板任一）24 小时内有结果"))
for nm in ["sodium", "potassium", "Hgb", "platelets x 1000", "glucose"]:
    x = lab[lab.labname == nm].rename(columns={"labresultoffset": "t"})[["patientunitstayid", "t"]]
    H.append(hourly_known(x[x.t >= -1440], 1440, f"{nm} 24 小时内有结果"))
pd.DataFrame(H).to_csv(OUT / "t02_hourly_known.csv", index=False)

# 检验：住院层面覆盖与危急值（只为说明可判断）
lr = []
for nm, lo, hi in [("sodium", 125, 155), ("potassium", 3.0, 6.0), ("glucose", 54, 400), ("pH", 7.25, 7.55),
                   ("lactate", -np.inf, 4), ("Hgb", 7, np.inf), ("platelets x 1000", 50, np.inf)]:
    x = lab[(lab.labname == nm)]
    x = within_stay(x, "labresultoffset")
    crit = x[(x.v < lo) | ((x.v > hi) if nm != "lactate" else (x.v >= hi))]
    lr.append({"lab": nm, "stays_with_result": x.patientunitstayid.nunique(),
               "pct_stays": round(100 * x.patientunitstayid.nunique() / N, 1),
               "stays_with_critical": crit.patientunitstayid.nunique()})
pd.DataFrame(lr).to_csv(OUT / "t02_lab_coverage.csv", index=False)

# 再灌注：时间来源
P = []
ais_t = trt[has(trt.treatmentstring, r"thrombolytic") & has(trt.treatmentstring, r"neurologic")]
ais_t = ais_t[~has(ais_t.treatmentstring, "mechanical")]
mt = trt[has(trt.treatmentstring, r"mechanical thrombolysis|thrombectomy|embolectomy")]
for name, df, off in [("treatment 神经科溶栓（记录时点）", ais_t, "treatmentoffset"),
                      ("treatment 机械取栓 / 取栓（记录时点）", mt, "treatmentoffset"),
                      ("medication 溶栓药医嘱（开始时间）", med[has(med.drugname, LYS)], "drugstartoffset"),
                      ("infusionDrug 溶栓药泵入（记录时点）", inf[has(inf.drugname, LYS)], "infusionoffset")]:
    first = df.groupby("patientunitstayid")[off].min() / 60
    P.append({"source": name, "stays": len(first), "pct_stays": round(100 * len(first) / N, 1),
              "first_record_h_before_icu(<0)": int((first < 0).sum()),
              "first_record_h_0_6": int(first.between(0, 6).sum()),
              "first_record_h_6_24": int(((first > 6) & (first <= 24)).sum()),
              "first_record_h_gt24": int((first > 24).sum()),
              "median_first_record_h": round(float(first.median()), 1) if len(first) else None})
apv = pd.read_csv(E / "apachePredVar.csv.gz", usecols=["patientunitstayid", "thrombolytics"])
apv = apv[apv.patientunitstayid.isin(IDS)]
P.append({"source": "apachePredVar.thrombolytics = 1（只有是否，无时间）", "stays": int((apv.thrombolytics == 1).sum()),
          "pct_stays": round(100 * (apv.thrombolytics == 1).sum() / N, 1)})
anylys = set(ais_t.patientunitstayid) | set(med.loc[has(med.drugname, LYS), "patientunitstayid"]) | set(inf.loc[has(inf.drugname, LYS), "patientunitstayid"])
P.append({"source": "任一来源的溶栓（住院数）", "stays": len(anylys), "pct_stays": round(100 * len(anylys) / N, 1)})
pd.DataFrame(P).to_csv(OUT / "t02_reperfusion_timing.csv", index=False)

# ---------------------------------------------------------------------------
# time24 的时区：检验结果时刻（入科时刻 + 偏移）按地区的钟点分布
# ---------------------------------------------------------------------------
hos = pd.read_csv(E / "hospital.csv.gz")
reg = c.hospitalid.map(hos.set_index("hospitalid").region).fillna("未知")
t24 = pd.to_datetime(c.unitadmittime24, format="%H:%M:%S", errors="coerce")
adm_min = (t24.dt.hour * 60 + t24.dt.minute)
x = routine[["patientunitstayid", "labresultoffset"]].copy()
x["hour"] = ((x.patientunitstayid.map(adm_min) + x.labresultoffset) % 1440 // 60).astype(int)
x["region"] = x.patientunitstayid.map(reg)
tab = pd.crosstab(x.hour, x.region, normalize="columns").mul(100).round(1)
tab.to_csv(OUT / "t02_lab_clock_by_region.csv")
print(tab.to_string())
print(pd.DataFrame(rows).to_string(max_colwidth=50))
print(pd.DataFrame(H).to_string())
print(pd.DataFrame(P).to_string())
print(pd.DataFrame(lr).to_string())
