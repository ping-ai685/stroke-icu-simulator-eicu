"""
第五篇 · 冻结词典 v1.1 → v1.2：补充串接后续单元记录中的 62 个名称（frozen_dictionary_p5_v1.2/）

依据：审核人 2026-11-12 两次意见（初步意见；对剩余 4 组的最终意见）。v1.1 中已有的条目一律不改。
名称清单：review_returned/串接记录中的新名称.csv（由全段检查得到）。每个名称按下面的规则归类，并核对：
每个名称都有归类；各类数量与审核时的说明一致（A/C 23 + 1、CPAP 参数 12、CPAP/PS 2、高流量 1……）。
"""
import hashlib
import re
import shutil
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
V11, V12 = HERE / "frozen_dictionary_p5_v1.1", HERE / "frozen_dictionary_p5_v1.2"
V12.mkdir(exist_ok=True)
FREEZE = "2026-11-12"
REV = "审核人 2026-11-12 意见（v1.2）"
UNK = "呼吸支持：类型不明（呼吸机，接口不明）"

new = pd.read_csv(HERE / "review_returned/串接记录中的新名称.csv", encoding="utf-8-sig", keep_default_na=False)
assert len(new) == 62, len(new)


def classify(src, n):
    t = n.strip().lower()
    if src == "infusionDrug":
        return {"23.4% nacl (ml/hr)": ("高渗盐水", "23.4% 氯化钠，符合定义（“23%”的疑问已澄清）"),
                "hts 3% (ml/hr)": ("高渗盐水", "与已同意的 HTS 3% (ml/hr) 相同"),
                "insulin (scale a) (units/hr)": ("胰岛素泵入", "infusionDrug 来源、units/hr 速率单位；核实有实际输注速率（7 条均 > 0）。每小时是否输注由 6.1 节区间重建规则决定"),
                "insulin (scaleb) (units/hr)": ("胰岛素泵入", "同上（52 条中 49 条速率 > 0，3 条速率为 0 按停止处理）"),
                "insulin scale a": ("不计", "无单位、无速率，只有方案名称")}[t]
    if t == "14 410 p5":
        return ("呼吸支持：有创通气", "同一段内有 34 条 A/C 记录，含 ac14 410 p5、AC14, 410, …；解释为频率 14、潮气量 410、PEEP 5。不推广到其他纯数字记录")
    if re.match(r"^\s*a\s?c?\s*-?\s*\d{1,2}\b", t):
        return ("呼吸支持：有创通气", "A/C 模式参数记录（辅助控制通气）")
    if t in ("cpap/ps", "ps/cpap"):
        return (UNK, "CPAP 加压力支持，提示正压通气，接口不明；不作为有创证据")
    if re.match(r"^\s*cpa", t):
        return (UNK, "CPAP 参数记录，接口不明；不作为有创证据（v1.0 中已冻结的同类写法为'无创通气'，按已冻结不改保留，两类在全部规则中作用相同）")
    if t == "higflow":
        return ("呼吸支持：高流量鼻导管", "highflow 的笔误")
    if t == "other high flow":
        return ("不计", "无法确认为高流量鼻导管")
    if t in ("nch", "nchh", "tmist"):
        return ("不计", "缩写含义不明确，不能证明符合定义的 ICU 级呼吸支持")
    if "piece" in t or re.search(r"\btp\b", t):
        return ("不计", "T-piece 本身不能证明正在接受机械通气；插管状态由独立气道证据判断")
    if t.replace(" ", "") in ("roomair",) or t == "0.5l":
        return ("不计", "空气 / 普通低流量吸氧")
    raise ValueError(f"没有归类：{src} {n!r}")


rows = []
for r in new.itertuples():
    c, why = classify(r.source, r.name)
    rows.append({"source": r.source, "term": r.name, "class": c, "basis": f"{REV}：{why}", "rows": r.rows})
add = pd.DataFrame(rows)
cnt = add.groupby("class").size().to_dict()
expect = {"呼吸支持：有创通气": 24, UNK: 14, "呼吸支持：高流量鼻导管": 1, "高渗盐水": 2, "胰岛素泵入": 2}
for k, v in expect.items():
    assert cnt.get(k) == v, (k, cnt.get(k), v)
assert cnt["不计"] == 62 - sum(expect.values()), cnt

for f in ["terms_intake_output.csv", "terms_treatment.csv", "rules.csv"]:
    shutil.copy(V11 / f, V12 / f)
d = pd.read_csv(V11 / "terms_drugs.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
a = add[add.source == "infusionDrug"]
d = pd.concat([d, pd.DataFrame({"source_table": "infusionDrug", "route": "(infusion table)", "term": a.term, "class": a["class"],
                                "sensitivity": "", "DECISION_BASIS": a.basis, "freeze_date": FREEZE, "s8_reason": "",
                                "version_added": "v1.2"})], ignore_index=True)
d.to_csv(V12 / "terms_drugs.csv", index=False, encoding="utf-8-sig")
r5 = pd.read_csv(V11 / "terms_resp_devices.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
r5["version_added"] = "v1.0"
b = add[add.source != "infusionDrug"]
r5 = pd.concat([r5, pd.DataFrame({"source_table": "nurseCharting", "field": "O2 Admin Device", "term": b.term,
                                  "class": b["class"], "DECISION_BASIS": b.basis, "freeze_date": FREEZE,
                                  "version_added": "v1.2"})], ignore_index=True)
r5.to_csv(V12 / "terms_resp_devices.csv", index=False, encoding="utf-8-sig")
assert not d.term[d.source_table == "infusionDrug"].duplicated().any()
assert not r5[r5.source_table == "nurseCharting"].term.duplicated().any()

ch = pd.read_csv(V11 / "CHANGELOG.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
ch2 = pd.DataFrame({"version": "v1.2", "date": FREEZE, "file": add.source.map({"infusionDrug": "terms_drugs.csv"}).fillna("terms_resp_devices.csv"),
                    "term": add.term, "decision": add["class"], "sensitivity": "", "s8_reason": "", "basis": add.basis,
                    "reviewer": REV,
                    "reason_for_change": "正式提取时在串接的后续单元记录中发现；此前的审核清单和锁定前检查只覆盖首个单元记录"})
pd.concat([ch, ch2], ignore_index=True).to_csv(V12 / "CHANGELOG.csv", index=False, encoding="utf-8-sig")
man = []
for fn in ["terms_resp_devices.csv", "terms_drugs.csv", "terms_intake_output.csv", "terms_treatment.csv", "rules.csv",
           "CHANGELOG.csv"]:
    x = pd.read_csv(V12 / fn, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    man.append({"file": fn, "n_terms": len(x),
                "detail": "; ".join(f"{k} {v}" for k, v in x["class"].value_counts().items()) if "class" in x else f"{len(x)} 行",
                "sha256": hashlib.sha256((V12 / fn).read_bytes()).hexdigest(), "freeze_date": FREEZE, "version": "v1.2",
                "change_from_v1.1": {"terms_drugs.csv": "新增 5 个输液名称（串接记录）",
                                     "terms_resp_devices.csv": "新增 57 个吸氧方式取值（串接记录）；新增 version_added 一栏",
                                     "CHANGELOG.csv": "追加 v1.2 的 62 条"}.get(fn, "未改动")})
pd.DataFrame(man).to_csv(V12 / "MANIFEST.csv", index=False, encoding="utf-8-sig")
for f in V12.iterdir():
    f.chmod(0o444)
print(add.groupby("class").size().to_string())
print(pd.DataFrame(man)[["file", "n_terms", "change_from_v1.1"]].to_string())
