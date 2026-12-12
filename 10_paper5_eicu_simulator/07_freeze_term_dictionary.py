"""
第五篇 · 冻结新增术语词典 v1.0（frozen_dictionary_p5_v1.0/）

依据：临床审核（2026-11-11，与第二篇同一位审核人）的两轮意见——总体意见与规则（"有条件通过"），以及 4 条待确认术语的
最终意见。逐行决定由 06_apply_review_decisions.py 生成（review_returned/*_DECIDED.csv）。
第二篇的冻结词典 v1.0（升压药、镇静药、通气、CRRT）原样沿用，不在这里重复。

冻结后，后续代码只能使用这些文件中的术语；eICU 出现清单以外的名称时，提取代码必须报错，不得静默处理。
条件性规则（输注表阿替普酶、mechanical thrombolysis）写在 rules.csv，由提取代码实现，并在锁定前用单元测试核对。

输出：
  terms_resp_devices.csv   吸氧 / 通气方式   source_table, field, term, class
  terms_drugs.csv          输液药名          source_table, route, term, class
  terms_intake_output.csv  出入量条目        term, class
  terms_treatment.csv      治疗条目          term, class
  rules.csv                条件性规则与敏感性分析标记
  MANIFEST.csv             每个文件的条目数、各类数量、SHA-256
"""
import hashlib
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
R = HERE / "review_returned"
OUT = HERE / "frozen_dictionary_p5_v1.0"
OUT.mkdir(exist_ok=True)
FREEZE = "2026-11-11"


def load(name):
    d = pd.read_csv(R / f"termlist_{name}_DECIDED.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
    assert (d.FINAL_DECISION != "").all(), f"{name} 有未决定的行"
    return d


def sens_flag(row_basis):
    return "S8" if "S8" in row_basis else ("S11" if "S11" in row_basis else ("S12" if "S12" in row_basis else ""))


files = {}
a1 = load("A1_oxygen_devices")
files["terms_resp_devices.csv"] = a1.assign(term=a1.value, **{"class": a1.FINAL_DECISION}, freeze_date=FREEZE)[
    ["source_table", "field", "term", "class", "DECISION_BASIS", "freeze_date"]]
a2 = load("A2_infusion_drugs")
a2 = a2[a2.FINAL_DECISION != "（第二篇已冻结）"]
files["terms_drugs.csv"] = a2.assign(term=a2.drugname, **{"class": a2.FINAL_DECISION},
                                     sensitivity=a2.DECISION_BASIS.map(sens_flag), freeze_date=FREEZE)[
    ["source_table", "route", "term", "class", "sensitivity", "DECISION_BASIS", "freeze_date"]]
a3 = load("A3_intake_output")
files["terms_intake_output.csv"] = a3.assign(term=a3.celllabel, **{"class": a3.FINAL_DECISION}, freeze_date=FREEZE)[
    ["term", "class", "DECISION_BASIS", "freeze_date"]]
a4 = load("A4_treatment_strings")
files["terms_treatment.csv"] = a4.assign(term=a4.treatmentstring, **{"class": a4.FINAL_DECISION},
                                         sensitivity=a4.DECISION_BASIS.map(sens_flag), freeze_date=FREEZE)[
    ["term", "class", "sensitivity", "DECISION_BASIS", "freeze_date"]]

files["rules.csv"] = pd.DataFrame([
    {"rule": "R1 输注表阿替普酶计入再灌注的条件",
     "definition": "terms_drugs.csv 中 class 为'溶栓（有条件…）'的记录，同时满足：(a) 该住院卒中类型为 AIS；"
                   "(b) 首条此类记录在 ICU 段时间零前后 24 小时内；(c) 药名不含 flush、cathflo、catheter、clearance、"
                   "dwell、lock 及 1–2 mg 规格（导管通畅 / 低剂量冲管）；(d) 该住院没有 terms_treatment.csv 中"
                   "'其他适应证溶栓'类的记录。缺少 treatment 溶栓记录不作为排除理由",
     "sensitivity": "S11：不使用此来源", "source": "审核人最终意见第 3 条"},
    {"rule": "R2 mechanical thrombolysis 计入再灌注的条件",
     "definition": "terms_treatment.csv 中 neurologic|ICH/ cerebral infarct|thrombolytics|mechanical thrombolysis，"
                   "仅在 AIS 住院中计入，作为再灌注的候选证据；不解释为机械取栓",
     "sensitivity": "S12：排除此条", "source": "审核人最终意见第 4 条"},
    {"rule": "R3 呼吸支持'类型不明'",
     "definition": "计入呼吸条件未满足；不用于判断是否有创（GCS 语言分规则只用明确有创的记录）",
     "sensitivity": "", "source": "审核人总体意见第 1 点"},
    {"rule": "R4 高渗盐水的浓度",
     "definition": "主分析只计 3% 和 23.4%；1.8%、2% 和未注明浓度者不计",
     "sensitivity": "S8：计入", "source": "审核人总体意见第 2 点"},
    {"rule": "R5 时间映射",
     "definition": "术语只决定'是什么治疗'；某小时是否正在治疗按映射表 6.5 节的固定规则判断，treatment 条目不推断持续治疗",
     "sensitivity": "S9：treatment 作用时间 12 小时；S10：不用 treatment", "source": "审核人总体意见第 5 点"},
]).assign(freeze_date=FREEZE)

man = []
for fn, d in files.items():
    d.to_csv(OUT / fn, index=False, encoding="utf-8-sig")
    h = hashlib.sha256((OUT / fn).read_bytes()).hexdigest()
    detail = "; ".join(f"{k} {v}" for k, v in d["class"].value_counts().items()) if "class" in d else f"{len(d)} 条规则"
    man.append({"file": fn, "n_terms": len(d), "detail": detail, "sha256": h, "freeze_date": FREEZE})
pd.DataFrame(man).to_csv(OUT / "MANIFEST.csv", index=False, encoding="utf-8-sig")
print(pd.DataFrame(man)[["file", "n_terms", "detail"]].to_string(max_colwidth=160))
