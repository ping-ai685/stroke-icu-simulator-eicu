"""
第五篇 · 冻结词典 v1.0 → v1.1：补充 10 个高渗盐水名称（frozen_dictionary_p5_v1.1/）

依据：锁定前检查（08_prelock_checks.py）发现 infusionDrug 中 10 个高渗盐水写法未进入审核清单；
审核人 2026-11-11 回复"原则上同意"，并要求：
  - 第 1–8 条计入高渗盐水；NSS 3%（缩写冲突）、3%Na、3% Hyertonic 保留术语解释备注
  - 第 9 条 3% (ml/hr)、第 10 条 HTS (ml/hr) 主分析不计、S8 计入，并分别标记不确定性来源
    （第 9 条：溶质未注明；第 10 条：浓度未注明），不要混为一类
  - MANIFEST 记录新增术语、审核决定、依据和版本变更
v1.0 中已有的条目一律不改，只补充 s8_reason 一栏，把 S8 中各条的不确定性来源分开写明。
"""
import hashlib
import shutil
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
V10, V11 = HERE / "frozen_dictionary_p5_v1.0", HERE / "frozen_dictionary_p5_v1.1"
V11.mkdir(exist_ok=True)
FREEZE = "2026-11-11"
REVIEW = "审核人 2026-11-11 对《术语补充_v1.1》的意见"

ADD = [
    ("NSS 3% (ml/hr)", "高渗盐水", "", "NSS 通常指生理盐水，但名称中明确写有 3% 浓度；浓度优先，判定为 3% 氯化钠（保留缩写冲突说明）"),
    ("NSS 3%", "高渗盐水", "", "同上：NSS 与 3% 同时出现，浓度优先（保留缩写冲突说明）"),
    ("HTS 3% (ml/hr)", "高渗盐水", "", "HTS 为 hypertonic saline 的常用缩写，浓度明确"),
    ("3% NA CL (ml/hr)", "高渗盐水", "", "明确表示 3% NaCl"),
    ("3% NA+ CL (ml/hr)", "高渗盐水", "", "3% 氯化钠的非标准写法"),
    ("3%na cl (ml/hr)", "高渗盐水", "", "大小写及空格差异，不改变药物含义"),
    ("3%Na (ml/hr)", "高渗盐水", "", "缩写，高度提示 3% 氯化钠（保留缩写备注）"),
    ("3% Hyertonic (ml/hr)", "高渗盐水", "", "Hyertonic 为 hypertonic 的明显拼写错误，结合 3% 判定"),
    ("3% (ml/hr)", "不计", "S8", "只有浓度，没有溶质名称，不能确认为 NaCl；主分析不计"),
    ("HTS (ml/hr)", "不计", "S8", "可确认为高渗盐水，但未注明浓度，不能确认符合 3% / 23.4% 的定义；主分析不计"),
]
S8_REASON_NEW = {"3% (ml/hr)": "溶质未注明（浓度明确）", "HTS (ml/hr)": "浓度未注明（溶质明确）"}

# 复制 v1.0 的其他文件，原样不动
for f in ["terms_resp_devices.csv", "terms_intake_output.csv", "terms_treatment.csv", "rules.csv"]:
    shutil.copy(V10 / f, V11 / f)

d = pd.read_csv(V10 / "terms_drugs.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
assert not set(t for t, *_ in ADD) & set(d.term), "补充的名称已在 v1.0 中"


def s8_reason_old(term, sens):
    if sens != "S8":
        return ""
    t = term.lower()
    return "浓度不在定义内（1.8% / 2%）" if ("1.8" in t or "2%" in t or "2 %" in t) else "浓度未注明（溶质明确）"


d["s8_reason"] = [s8_reason_old(t, s) for t, s in zip(d.term, d.sensitivity)]
d["version_added"] = "v1.0"
new = pd.DataFrame([{"source_table": "infusionDrug", "route": "(infusion table)", "term": t, "class": c,
                     "sensitivity": s, "DECISION_BASIS": f"{REVIEW}：{b}", "freeze_date": FREEZE,
                     "s8_reason": S8_REASON_NEW.get(t, ""), "version_added": "v1.1"} for t, c, s, b in ADD])
d = pd.concat([d, new], ignore_index=True)
d.to_csv(V11 / "terms_drugs.csv", index=False, encoding="utf-8-sig")

# 规则 R4 补充 S8 的解释（审核人第三点）
r = pd.read_csv(V11 / "rules.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
i = r.index[r.rule.str.startswith("R4")][0]
r.loc[i, "definition"] = ("主分析只计能明确识别为 3% 或 23.4% 氯化钠的记录。S8 计入三类不完整或不在定义内的名称，"
                          "并在 terms_drugs.csv 的 s8_reason 中分别标记：浓度不在定义内（1.8% / 2%）、浓度未注明（溶质明确）、"
                          "溶质未注明（浓度明确）。S8 检验的是对不完整药物名称采取较宽松解释是否改变结果，"
                          "不只是不同浓度高渗盐水的影响（v1.1 审核意见）")
r.to_csv(V11 / "rules.csv", index=False, encoding="utf-8-sig")

pd.DataFrame([{"version": "v1.1", "date": FREEZE, "file": "terms_drugs.csv", "term": t, "decision": c,
               "sensitivity": s, "s8_reason": S8_REASON_NEW.get(t, ""), "basis": b, "reviewer": REVIEW,
               "reason_for_change": "锁定前检查发现未进入审核清单的高渗盐水写法（原匹配规则要求出现 sodium / NaCl / saline）"}
              for t, c, s, b in ADD] +
             [{"version": "v1.1", "date": FREEZE, "file": "terms_drugs.csv", "term": "（全部 S8 条目）",
               "decision": "不变", "sensitivity": "S8", "s8_reason": "新增一栏，分开标记不确定性来源",
               "basis": "审核人第二点", "reviewer": REVIEW, "reason_for_change": "第 9、10 条不确定性来源不同，不混为一类"},
              {"version": "v1.1", "date": FREEZE, "file": "rules.csv", "term": "R4",
               "decision": "补充 S8 的解释", "sensitivity": "S8", "s8_reason": "", "basis": "审核人第三点",
               "reviewer": REVIEW, "reason_for_change": "明确 S8 检验的含义"}]
             ).to_csv(V11 / "CHANGELOG.csv", index=False, encoding="utf-8-sig")

man = []
for fn in ["terms_resp_devices.csv", "terms_drugs.csv", "terms_intake_output.csv", "terms_treatment.csv", "rules.csv",
           "CHANGELOG.csv"]:
    x = pd.read_csv(V11 / fn, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    detail = "; ".join(f"{k} {v}" for k, v in x["class"].value_counts().items()) if "class" in x else f"{len(x)} 行"
    man.append({"file": fn, "n_terms": len(x), "detail": detail,
                "sha256": hashlib.sha256((V11 / fn).read_bytes()).hexdigest(), "freeze_date": FREEZE,
                "version": "v1.1",
                "change_from_v1.0": {"terms_drugs.csv": "新增 10 个高渗盐水名称（8 计入，2 主分析不计 / S8）；新增 s8_reason、version_added 两栏",
                                     "rules.csv": "R4 补充 S8 的解释", "CHANGELOG.csv": "新文件：本次变更记录"}.get(fn, "未改动")})
pd.DataFrame(man).to_csv(V11 / "MANIFEST.csv", index=False, encoding="utf-8-sig")
print(pd.DataFrame(man)[["file", "n_terms", "change_from_v1.0"]].to_string())
print(d[d.sensitivity == "S8"][["term", "s8_reason"]].to_string(index=False))
