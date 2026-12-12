"""
第五篇第二部分（方案 v0.4，2.1）：从冻结设备词表（A1，审核后的 FINAL_DECISION）中，确定哪些设备记录可以作为
“有创通气已结束”的边界。只处理词表（设备名称），不读病人行。

可作边界：明确表示“当时在用的非呼吸机给氧方式或未给氧”的记录——
  无创通气、高流量鼻导管两类（A1 已审核为呼吸支持的非有创类）；以及“不计”类中能识别为以下设备者：
  鼻导管、空气（未给氧）、普通 / 文丘里 / 非重复呼吸 / 雾化面罩及面罩罩棚、储氧鼻导管（oxymizer）、
  气切面罩 / 气切领、头罩、“off vent”。
不作边界（保守：不能用来截止有创时段）：只有数字、氧浓度或流量而无设备名；“other”、“none”等含义不明；
  人工通气（ambu、BVM、bagged）；可能仍为通气（MV、vnt、ven、vn、prs support、mask vent）；
  T 管 / T-piece（仍有人工气道，只是暂时脱离呼吸机）；只写 trach / tra / trch / tm 而未写面罩或领者；
  高流量但不能确认为鼻导管者（HF 40%、Hi-Flow、HHHF）；其他无法识别者。
输出：frozen_boundary_devices_v1.0.csv（逐项：字段、取值、原审核类别、是否作边界、理由），并打印汇总。
"""
import re
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
A1 = pd.read_csv(HERE / "review_returned/termlist_A1_oxygen_devices_DECIDED.csv", encoding="utf-8-sig")

YES = [
    (r"^(none \( ?room air\)|other \(room air\)|other ra)$", "空气（未给氧）"),
    (r"^(\.?\s*r\s*/?\s*a|room ?air|roomair|rooom air|rm air|rooam air|roo, air|room|room  air)$", "空气（未给氧）"),
    (r"(nasal can+ula|^n/?c$|^nas$|^\d+ ?l(pm)? ?n ?c( 02)?$|^\d+lnc$|^nchh$|nasal cannula \(l/min\))", "鼻导管"),
    (r"(venturi|venti|veni ?mask|^v ?m$|\d+ ?% ?vm$)", "文丘里面罩"),
    (r"(non-? ?rebreather|^nr[bm]{1,2}( 100%)?$|partial ?nonreb|partialnonreb|^prb$)", "非重复呼吸面罩"),
    (r"(simple( face)? mask|^face ?mask$|^fm$|^mask$|^ext mask$|^oxy ?mask$|^oximask$)", "普通面罩"),
    (r"^high flow mask$", "高流量面罩（非有创面罩给氧，与高流量鼻导管不同）"),
    (r"(aerosol|aersol|^cam$|\d+% cam$|^aero$|face tent|misty? ?ox|misti ox|t-?mist)", "雾化面罩 / 面罩罩棚"),
    (r"(oxymi[sz]er|oximi[sz]er|oximeizer|oximiser|other/oxymizer|48%/ oxymizer)", "储氧鼻导管"),
    (r"(trach (collar|colar|mask)|trach mask/collar|^t-mask$)", "气切面罩 / 气切领"),
    (r"^oxyhood$", "头罩"),
    (r"^off vent$", "已脱离呼吸机"),
]


def classify(value, decision):
    v = str(value).strip().lower()
    if decision in ("呼吸支持：无创通气", "呼吸支持：高流量鼻导管"):
        return True, "无创通气 / 高流量鼻导管（非有创呼吸支持）"
    if decision != "不计":
        return False, "有创或类型不明的呼吸支持，不是边界"
    for pat, why in YES:
        if re.search(pat, v):
            return True, why
    if re.fullmatch(r"[\d\s%.lL]+|\d+ ?liters?|\d+ ?l", v):
        return False, "只有数字、氧浓度或流量，无设备名"
    if v in ("ambu", "bvm", "bagged", "ambubag", "other - ambu bag"):
        return False, "人工通气"
    if v in ("mv", "vnt", "ven", "vn", "prs supoort", "mask vent"):
        return False, "可能仍为通气"
    if re.search(r"t[- ]?(piece|tube)|tpiece", v):
        return False, "T 管：仍有人工气道"
    if v in ("trach", "tra", "trch", "tm"):
        return False, "只写气切，未写面罩或领"
    if v in ("hf 40%", "hi-flow", "hhhf"):
        return False, "高流量但不能确认为鼻导管"
    return False, "含义不明"


out = []
for r in A1.itertuples():
    ok, why = classify(r.value, r.FINAL_DECISION)
    out.append({"source_table": r.source_table, "field": r.field, "value": r.value, "rows": r.rows,
                "A1_final_decision": r.FINAL_DECISION, "boundary": ok, "reason": why})
out = pd.DataFrame(out)
out.to_csv(HERE / "frozen_boundary_devices_v1.0.csv", index=False, encoding="utf-8-sig")
sub = out[out.A1_final_decision == "不计"]
print("“不计”类", len(sub), "项：作边界", int(sub.boundary.sum()), "项（记录行", int(sub[sub.boundary].rows.sum()), "），不作边界",
      int((~sub.boundary).sum()), "项（记录行", int(sub[~sub.boundary].rows.sum()), "）")
print("无创 / 高流量类作边界：", int(out[out.A1_final_decision.isin(["呼吸支持：无创通气", "呼吸支持：高流量鼻导管"])].shape[0]), "项")
print(sub.groupby(["boundary", "reason"]).agg(n=("value", "size"), rows=("rows", "sum")).to_string())
print("\n不作边界的取值：", sorted(sub[~sub.boundary].value.astype(str).str.strip().unique()))
