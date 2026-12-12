"""
第五篇 · 映射表 v0.1 附录 A：生成需要临床审核的新增术语清单

做法与第二篇 14_build_review_termlists.py 相同：脚本只提出建议，不做决定。队列中每个候选名称都列出
出现的记录数、住院数、医院数和自动建议的分类，REVIEWER_DECISION 一栏留空。第二篇已冻结的升压药、
镇静药、通气、CRRT 术语不在这里重复。

清单（review/）：
  termlist_A1_oxygen_devices.csv     吸氧 / 通气方式取值      → 是否算 ICU 级呼吸支持
  termlist_A2_infusion_drugs.csv     infusionDrug、medication 药名 → 降压药泵入 / 胰岛素泵入 / 高渗盐水 / 甘露醇 / 输血 / 溶栓 / 不计
  termlist_A3_intake_output.csv      intakeOutput 条目        → 高渗盐水 / 甘露醇 / 输血 / 不计
  termlist_A4_treatment_strings.csv  treatment 条目           → 同上，另加 再灌注（溶栓 / 取栓）、胰岛素泵入
只含名称和计数，不含病人层面的行。
"""
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))
import project_paths  # noqa: E402

E = Path(project_paths.EICU)
HERE = Path(__file__).resolve().parent
OUT = HERE / "review"
OUT.mkdir(exist_ok=True)
coh = pd.read_csv(ROOT / "07_paper2_eicu/cohort/patient_level_cohort.csv", usecols=["patientunitstayid", "hospitalid"])
IDS = set(coh.patientunitstayid)
H = coh.set_index("patientunitstayid").hospitalid
CH = 5_000_000
FROZEN = pd.read_csv(ROOT / "07_paper2_eicu/frozen_dictionary_v1.0/terms_drugs.csv")
FROZEN_DRUGS = set(FROZEN.term)


def tally(table, cols, key, filt):
    """按 key 汇总：记录数、住院数、医院数。filt 在每块上筛选候选行。"""
    acc = []
    for ch in pd.read_csv(E / f"{table}.csv.gz", usecols=cols, chunksize=CH, low_memory=False):
        ch = ch[ch.patientunitstayid.isin(IDS)]
        ch = ch[filt(ch)]
        acc.append(ch[[*key, "patientunitstayid"]])
    print(f"  已读 {table}", flush=True)
    d = pd.concat(acc)
    d["hospitalid"] = d.patientunitstayid.map(H)
    g = d.groupby(key, dropna=False).agg(rows=("patientunitstayid", "size"), stays=("patientunitstayid", "nunique"),
                                         hospitals=("hospitalid", "nunique")).reset_index()
    return g.sort_values("stays", ascending=False)


def has(s, pat):
    return s.fillna("").astype(str).str.contains(pat, case=False, regex=True)


def finish(df, fname, order):
    df = df.copy()
    df["REVIEW_PRIORITY"] = pd.Categorical(df.REVIEW_PRIORITY, categories=order, ordered=True)
    df = df.sort_values(["REVIEW_PRIORITY", "stays"], ascending=[True, False])
    df.insert(0, "REVIEWER_DECISION", "")
    df.insert(1, "REVIEWER_NOTE", "")
    df.to_csv(OUT / fname, index=False, encoding="utf-8-sig")
    print(fname, len(df), df.REVIEW_PRIORITY.value_counts().sort_index().to_dict(), flush=True)


# ---------------------------------------------------------------------------
# A1 吸氧 / 通气方式
# ---------------------------------------------------------------------------
SUPPORT = r"vent|\bett\b|endotrach|intubat|bi-?pap|cpap|bilevel|nippv|\bniv\b|hfnc|high ?flow|heated|optiflow|vapotherm|airvo"
NOT_SUPPORT = r"room air|^ra$|r/a|nasal cannula|^nc$|trach|venturi|non-?rebreather|face ?mask|aerosol|face tent|oxymizer|simple mask|blow ?by"
nc = tally("nurseCharting", ["patientunitstayid", "nursingchartcelltypevallabel", "nursingchartvalue"],
           ["nursingchartcelltypevallabel", "nursingchartvalue"],
           lambda x: x.nursingchartcelltypevallabel == "O2 Admin Device")
nc = nc.rename(columns={"nursingchartcelltypevallabel": "field", "nursingchartvalue": "value"})
nc["source_table"] = "nurseCharting"
rc = tally("respiratoryCharting", ["patientunitstayid", "respchartvaluelabel", "respchartvalue"],
           ["respchartvaluelabel", "respchartvalue"],
           lambda x: x.respchartvaluelabel.isin(["O2 Device", "Oxygen Delivery Method", "Respiratory Device"]))
rc = rc.rename(columns={"respchartvaluelabel": "field", "respchartvalue": "value"})
rc["source_table"] = "respiratoryCharting"
a1 = pd.concat([nc, rc])
hf = has(a1.value, r"hfnc|high ?flow|heated|optiflow|vapotherm|airvo")
niv = has(a1.value, r"bi-?pap|cpap|bilevel|nippv|\bniv\b")
inv = has(a1.value, r"vent(?!uri)|\bett\b|endotrach|intubat")
a1["proposed_class"] = ""
a1.loc[inv, "proposed_class"] = "呼吸支持：有创通气"
a1.loc[niv, "proposed_class"] = "呼吸支持：无创通气"
a1.loc[hf, "proposed_class"] = "呼吸支持：高流量鼻导管"
a1.loc[has(a1.value, r"high flow mask") | (has(a1.value, r"trach") & ~inv), "proposed_class"] = ""   # MIMIC 只计高流量鼻导管；单纯气切不计，气切接呼吸机计入
a1["REVIEW_PRIORITY"] = "3-其他取值"
a1.loc[a1.proposed_class != "", "REVIEW_PRIORITY"] = "1-建议计入"
a1.loc[(a1.proposed_class == "") & has(a1.value, r"high ?flow|trach|mask|venturi"), "REVIEW_PRIORITY"] = "2-边界：建议不计"
a1.loc[(a1.proposed_class == "") & has(a1.value, NOT_SUPPORT), "REVIEW_PRIORITY"] = "2-边界：建议不计"
a1.loc[(a1.REVIEW_PRIORITY == "2-边界：建议不计") & ~has(a1.value, r"high ?flow|trach|mask|venturi"), "REVIEW_PRIORITY"] = "3-其他取值"
finish(a1[["REVIEW_PRIORITY", "source_table", "field", "value", "rows", "stays", "hospitals", "proposed_class"]],
       "termlist_A1_oxygen_devices.csv", ["1-建议计入", "2-边界：建议不计", "3-其他取值"])

# ---------------------------------------------------------------------------
# A2 infusionDrug、medication 药名
# ---------------------------------------------------------------------------
CLASSES = [
    ("降压药泵入", r"nicardip|cardene|clevid|cleviprex|labetal|esmolol|brevibloc|nitropruss|nipride"),
    ("胰岛素泵入", r"insulin"),
    ("高渗盐水", r"(?<![\d.])3 ?%.*(?:sodium|nacl|ns\b|saline)|(?:sodium|nacl|saline).*(?<![\d.])3 ?%|23\.4|hypertonic"),
    ("甘露醇", r"mannitol|osmitrol"),
    ("输血", r"prbc|\brbc|packed|red blood|transfus|platelet|\bffp\b|fresh frozen|plasma\b"),
    ("溶栓", r"alteplase|activase|\bt-?pa\b|tenecteplase|tnkase"),
]
NEAR = r"diltiaz|hydralaz|nitroglyc|enalaprilat|metoprolol|nimodip|cryo|albumin|sodium chloride|saline|nacl|heparin|flush|cathflo"
ALL = "|".join(p for _, p in CLASSES) + "|" + NEAR
inf = tally("infusionDrug", ["patientunitstayid", "drugname"], ["drugname"], lambda x: has(x.drugname, ALL))
inf["source_table"] = "infusionDrug"
inf["route"] = "(infusion table)"
med = tally("medication", ["patientunitstayid", "drugname", "routeadmin"], ["drugname", "routeadmin"],
            lambda x: has(x.drugname, r"mannitol|osmitrol|alteplase|activase|tenecteplase|tnkase"))
med = med.rename(columns={"routeadmin": "route"})
med["source_table"] = "medication"
a2 = pd.concat([inf, med])
a2["proposed_class"] = ""
for cls, pat in CLASSES:
    a2.loc[(a2.proposed_class == "") & has(a2.drugname, pat), "proposed_class"] = cls
a2.loc[has(a2.drugname, r"flush|cathflo|2 ?mg") & (a2.proposed_class == "溶栓"), "proposed_class"] = ""
a2.loc[(a2.source_table == "medication") & (a2.proposed_class == "溶栓"), "proposed_class"] = ""   # 核查表：均为 2 mg 导管通畅
a2.loc[a2.drugname.isin(FROZEN_DRUGS), "proposed_class"] = "（第二篇已冻结：升压药/镇静药）"
a2.loc[has(a2.drugname, r"heparin|0\.9|0\.45") & has(a2.drugname, r"sodium chloride|nacl") & (a2.proposed_class == "高渗盐水"), "proposed_class"] = ""
a2["REVIEW_PRIORITY"] = "3-边界：建议不计"
a2.loc[a2.proposed_class.isin([c for c, _ in CLASSES]), "REVIEW_PRIORITY"] = "1-建议计入"
a2.loc[a2.proposed_class.str.startswith("（"), "REVIEW_PRIORITY"] = "4-已冻结，仅供参考"
a2.loc[(a2.REVIEW_PRIORITY == "3-边界：建议不计") & has(a2.drugname, r"diltiaz|hydralaz|nitroglyc|nimodip|cryo|flush|cathflo|alteplase|tpa|(?:1\.8|2) ?% ?(?:nacl|saline|sodium)"),
       "REVIEW_PRIORITY"] = "2-须明确确认不计"
finish(a2[["REVIEW_PRIORITY", "source_table", "drugname", "route", "rows", "stays", "hospitals", "proposed_class"]],
       "termlist_A2_infusion_drugs.csv", ["1-建议计入", "2-须明确确认不计", "3-边界：建议不计", "4-已冻结，仅供参考"])

# ---------------------------------------------------------------------------
# A3 intakeOutput 条目
# ---------------------------------------------------------------------------
IO = r"prbc|rbc|packed|blood|platelet|ffp|plasma|cryo|transfus|mannitol|osmitrol|3 ?%|hypertonic|23\.4"
io = tally("intakeOutput", ["patientunitstayid", "cellpath", "celllabel"], ["celllabel"], lambda x: has(x.celllabel, IO))
a3 = io.copy()
a3["proposed_class"] = ""
for cls, pat in [("高渗盐水", r"3 ?%|hypertonic|23\.4"), ("甘露醇", r"mannitol|osmitrol"),
                 ("输血", r"prbc|\brbc|packed|red blood|transfus|platelet|\bffp\b|plasma\b")]:
    a3.loc[(a3.proposed_class == "") & has(a3.celllabel, pat), "proposed_class"] = cls
a3.loc[has(a3.celllabel, r"cryo|blood loss|for blood admin|plasmalyte|plasma-lyte"), "proposed_class"] = ""
a3["REVIEW_PRIORITY"] = a3.proposed_class.map(lambda c: "1-建议计入" if c else "2-边界：建议不计")
finish(a3[["REVIEW_PRIORITY", "celllabel", "rows", "stays", "hospitals", "proposed_class"]],
       "termlist_A3_intake_output.csv", ["1-建议计入", "2-边界：建议不计"])

# ---------------------------------------------------------------------------
# A4 treatment 条目
# ---------------------------------------------------------------------------
TR = (r"thrombolytic|thrombectomy|embolectomy|endovascular|mechanical thrombolysis|hypertonic|mannitol|"
      r"blood product|transfus|packed red|insulin|antihypertens|vasodilat")
tr = tally("treatment", ["patientunitstayid", "treatmentstring"], ["treatmentstring"], lambda x: has(x.treatmentstring, TR))
a4 = tr.copy()
s = a4.treatmentstring
a4["proposed_class"] = ""
a4.loc[s.str.startswith("neurologic|ICH/ cerebral infarct|thrombolytics", na=False), "proposed_class"] = "再灌注"
a4.loc[has(s, r"hypertonic"), "proposed_class"] = "高渗盐水"
a4.loc[has(s, r"\|mannitol"), "proposed_class"] = "甘露醇"
a4.loc[has(s, r"blood product administration") & has(s, r"packed red|platelet concentrate|fresh frozen plasma"), "proposed_class"] = "输血"
a4.loc[has(s, r"insulin\|continuous infusion"), "proposed_class"] = "胰岛素泵入"
a4["REVIEW_PRIORITY"] = "3-边界：建议不计"
a4.loc[a4.proposed_class != "", "REVIEW_PRIORITY"] = "1-建议计入"
a4.loc[(a4.proposed_class == "") & has(s, r"thrombolytic|thrombectomy|embolectomy|endovascular|cryo|antihypertens|vasodilat"),
       "REVIEW_PRIORITY"] = "2-须明确确认不计"
finish(a4[["REVIEW_PRIORITY", "treatmentstring", "rows", "stays", "hospitals", "proposed_class"]],
       "termlist_A4_treatment_strings.csv", ["1-建议计入", "2-须明确确认不计", "3-边界：建议不计"])
print("完成")


# 第二篇的审核人读英文说明：分类与优先级标签改为中英双语（2026-11-11）
EN = {"呼吸支持：有创通气": "呼吸支持：有创通气 / Resp support: invasive ventilation",
      "呼吸支持：无创通气": "呼吸支持：无创通气 / Resp support: non-invasive ventilation",
      "呼吸支持：高流量鼻导管": "呼吸支持：高流量鼻导管 / Resp support: high-flow nasal cannula",
      "降压药泵入": "降压药泵入 / Antihypertensive infusion", "胰岛素泵入": "胰岛素泵入 / Insulin infusion",
      "高渗盐水": "高渗盐水 / Hypertonic saline", "甘露醇": "甘露醇 / Mannitol", "输血": "输血 / Transfusion",
      "溶栓": "溶栓 / Thrombolysis", "再灌注": "再灌注 / Reperfusion",
      "（第二篇已冻结：升压药/镇静药）": "（第二篇已冻结 / Frozen in Paper 2: vasoactive or sedative）",
      "1-建议计入": "1-建议计入 / proposed include", "2-边界：建议不计": "2-边界：建议不计 / borderline, proposed exclude",
      "2-须明确确认不计": "2-须明确确认不计 / adjacent, confirm exclude", "3-边界：建议不计": "3-边界：建议不计 / other match, proposed exclude",
      "3-其他取值": "3-其他取值 / other values", "4-已冻结，仅供参考": "4-已冻结，仅供参考 / already frozen, no action"}
for f in ["termlist_A1_oxygen_devices.csv", "termlist_A2_infusion_drugs.csv", "termlist_A3_intake_output.csv",
          "termlist_A4_treatment_strings.csv"]:
    d = pd.read_csv(OUT / f, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    for col in ["proposed_class", "REVIEW_PRIORITY"]:
        d[col] = d[col].map(lambda v: EN.get(v, v))
    d.to_csv(OUT / f, index=False, encoding="utf-8-sig")
print("双语标签完成")
