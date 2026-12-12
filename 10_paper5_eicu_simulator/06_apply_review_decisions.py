"""
第五篇 · 把临床审核意见（2026-11-11，与第二篇同一位审核人）落到四份术语清单的每一行

审核人没有逐行填写 REVIEWER_DECISION，而是给出了逐条点名的意见和总体规则（"有条件通过"）。
本脚本按下列顺序为每一行确定 FINAL_DECISION，并在 DECISION_BASIS 中写明依据：
  1. 审核人逐条点名的条目 → 按其意见
  2. 审核人提出的规则（如"呼吸机参数记录计入""未注明浓度的高渗盐水暂不计"）→ 按规则匹配
  3. 其余行 → 接受自动建议（审核人："现有分类框架总体合理""原则上同意"）
仍需审核人最终确认的少数条目，另列 review_returned/待审核人确认.csv。
REVIEWER_DECISION 一栏保持空白（审核人没有逐行填写），不冒填。
"""
import re
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
IN, OUT = HERE / "review", HERE / "review_returned"
OUT.mkdir(exist_ok=True)


def zh(label):
    """双语标签只取中文部分，作为决定值。"""
    return label.split(" / ")[0] if label else ""


def rx(s, pat):
    return bool(re.search(pat, str(s), flags=re.I))


confirm = []

# ---------------------------------------------------------------------------
# A1 吸氧 / 通气方式
# ---------------------------------------------------------------------------
a1 = pd.read_csv(IN / "termlist_A1_oxygen_devices.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
UNK = "呼吸支持：类型不明（呼吸机，接口不明）"


def d_a1(v, prop):
    t = str(v).strip().lower()
    if t in {"venti mask", "nasal cannula & venti"} or rx(t, r"venturi|venimask|\bventi\b"):
        return "不计", "审核人逐条：文丘里面罩 / 常规氧疗，不属于机械通气"
    if t == "off vent":
        return "不计", "审核人逐条：已脱离呼吸机"
    if t == "high flow mask":
        return "不计", "审核人逐条：与高流量鼻导管不同"
    if t == "mask vent":
        return "不计", "审核人最终确认：无法区分面罩通气与普通氧疗面罩，不计"
    if rx(t, r"vent") and rx(t, r"cpap|bi ?-?level|\bps\b"):
        return UNK, "审核人规则：呼吸机 + CPAP / 双水平 / 压力支持，接口不明；计入呼吸支持，不用于判断有创"
    if t == "pressure support" or rx(t, r"^ps\s*\d"):
        return UNK, "审核人规则：压力支持模式，接口不明；计入呼吸支持，不用于判断有创"
    if t == "ac" or rx(t, r"^\s*a\s?c?\s*-?\s*\d{1,2}\b"):
        return "呼吸支持：有创通气", "审核人规则：A/C 模式参数（频率、潮气量、FiO2、PEEP），具有明确机械通气含义"
    if rx(t, r"^\s*hi(gh)? ?flo(w)?\b|^hf\b|\bhf nc\b|nasal cannula ?/? ?hf\b"):
        if t == "hf 40%":
            return "不计", "审核人最终确认：只有氧浓度，不能确认是高流量鼻导管，不计入主分析"
        return "呼吸支持：高流量鼻导管", "审核人规则：高流量鼻导管的缩写"
    if prop:
        c = zh(prop)
        if rx(t, r"home|pt's home"):
            return c, "接受建议；家用 BiPAP 在 MIMIC 主分析中也计入（睡眠呼吸暂停只在敏感性分析中排除）"
        return c, "接受建议（审核人总体同意）"
    return "不计", "接受建议（审核人总体同意）"


a1[["FINAL_DECISION", "DECISION_BASIS"]] = [d_a1(v, p) for v, p in zip(a1.value, a1.proposed_class)]
for v in ["mask vent", "HF 40%"]:
    r = a1[a1.value.str.strip() == v]
    if len(r):
        confirm.append(("A1", v, r.stays.iloc[0], r.FINAL_DECISION.iloc[0], r.DECISION_BASIS.iloc[0]))

# ---------------------------------------------------------------------------
# A2 输液药名
# ---------------------------------------------------------------------------
a2 = pd.read_csv(IN / "termlist_A2_infusion_drugs.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
LYS_COND = "溶栓（有条件：仅缺血性卒中；首条记录在入 ICU 前后 24 小时内；排除导管通畅 / 低剂量冲管；排除有其他适应证溶栓证据的住院）"


def d_a2(name, src, prop):
    t = str(name).lower()
    if "non-prbc" in t:
        return "不计", "审核人逐条：无法确认具体血液制品"
    if rx(t, r"hypertonic") and not rx(t, r"3\s?%|23\.4"):
        return "不计", "审核人逐条：未注明浓度的高渗盐水，暂不计（敏感性分析 S8 计入）"
    if (rx(t, r"(?:1\.8|2)\s?%") or rx(t, r"\b1\.8\b")) and rx(t, r"nacl|saline|sodium"):
        return "不计", "审核人逐条：按原方案不计（敏感性分析 S8 计入）"
    if rx(t, r"alteplase|activase|\btpa\b|\bt-pa\b|tenecteplase|tnkase"):
        if src == "medication" or rx(t, r"flush|cathflo|2 ?mg"):
            return "不计", "审核人逐条：导管通畅用途，非卒中溶栓"
        return LYS_COND, "审核人最终确认：有条件计入；缺少 treatment 溶栓记录不作为排除理由；敏感性分析 S11 不用此来源"
    if rx(t, r"diltiaz|nitroglyc|hydralaz|nimodip"):
        return "不计", "审核人逐条：不属于冻结定义"
    if prop.startswith("（"):
        return "（第二篇已冻结）", "第二篇冻结词典，不在本次审核范围"
    if prop:
        return zh(prop), "接受建议（审核人总体同意）"
    return "不计", "接受建议（审核人总体同意）"


a2[["FINAL_DECISION", "DECISION_BASIS"]] = [d_a2(n, s, p) for n, s, p in zip(a2.drugname, a2.source_table, a2.proposed_class)]
n_lys = a2[a2.FINAL_DECISION == LYS_COND]
confirm.append(("A2", "infusionDrug 中的 TPA / tPA / Alteplase（不含 flush）", "32（各名称合计 36，去重后 32）",
                LYS_COND, "按审核人'条件性计入'拟定的条件；其中 20 名缺血性卒中病人在 treatment 表中没有溶栓记录"))

# ---------------------------------------------------------------------------
# A3 出入量
# ---------------------------------------------------------------------------
a3 = pd.read_csv(IN / "termlist_A3_intake_output.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)


def d_a3(lab, prop):
    t = str(lab).lower()
    if rx(t, r"blood loss|for blood admin|cryo|total blood product|^blood products$|plasmalyte"):
        return "不计", "审核人逐条：失血记录 / 输血配套盐水 / 冷沉淀 / 累计量 / 未注明制品类型"
    if prop:
        return zh(prop), "审核人逐条：明确的红细胞、血小板、血浆、3% 氯化钠、甘露醇记录，保留"
    return "不计", "接受建议（审核人总体同意）"


a3[["FINAL_DECISION", "DECISION_BASIS"]] = [d_a3(v, p) for v, p in zip(a3.celllabel, a3.proposed_class)]

# ---------------------------------------------------------------------------
# A4 治疗条目
# ---------------------------------------------------------------------------
a4 = pd.read_csv(IN / "termlist_A4_treatment_strings.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)


def d_a4(s, prop):
    t = str(s).lower()
    if rx(t, r"thrombolytic") and not t.startswith("neurologic|"):
        return "其他适应证溶栓（不计；用于排除输注表阿替普酶）", "审核人最终确认：有其他适应证溶栓证据的住院，输注表阿替普酶不计入再灌注"
    if rx(t, r"\|reteplase|\|streptokinase"):
        return "不计", "审核人逐条：不符合预设再灌注定义，暂不计"
    if t.endswith("thrombolytics|mechanical thrombolysis"):
        return "再灌注", "审核人最终确认：仅缺血性卒中中计入，作为再灌注候选证据（不等同于机械取栓）；敏感性分析 S12 排除此条"
    if rx(t, r"vascular surgery\|thrombectomy"):
        return "不计", "审核人逐条：不能确认为脑血管取栓"
    if rx(t, r"vasodilating agent - iv|antihypertensive|vasodilator"):
        return "不计", "审核人逐条：无法确认持续输注，不用于降压药条件"
    if prop:
        return zh(prop), "接受建议（审核人总体同意）；时间按映射表 6.2 的固定规则"
    return "不计", "接受建议（审核人总体同意）"


a4[["FINAL_DECISION", "DECISION_BASIS"]] = [d_a4(v, p) for v, p in zip(a4.treatmentstring, a4.proposed_class)]
r = a4[a4.treatmentstring.str.endswith("thrombolytics|mechanical thrombolysis")]
confirm.append(("A4", "neurologic|ICH/ cerebral infarct|thrombolytics|mechanical thrombolysis", r.stays.iloc[0],
                "再灌注", r.DECISION_BASIS.iloc[0]))

# ---------------------------------------------------------------------------
summary = []
for name, d in [("A1_oxygen_devices", a1), ("A2_infusion_drugs", a2), ("A3_intake_output", a3),
                ("A4_treatment_strings", a4)]:
    d.to_csv(OUT / f"termlist_{name}_DECIDED.csv", index=False, encoding="utf-8-sig")
    changed = (d.FINAL_DECISION.where(d.FINAL_DECISION != "（第二篇已冻结）", "")
               != d.proposed_class.map(lambda x: zh(x) or "不计").where(d.FINAL_DECISION != "（第二篇已冻结）", ""))
    basis = d.DECISION_BASIS.str.split("：").str[0]
    summary.append({"list": name, "rows": len(d), "changed_vs_proposal": int(changed.sum()),
                    **{f"basis_{k}": int(v) for k, v in basis.value_counts().items()}})
    d[changed][["FINAL_DECISION", "DECISION_BASIS", {"A1": "value", "A2": "drugname", "A3": "celllabel", "A4": "treatmentstring"}[name[:2]],
                "stays", "proposed_class"]].to_csv(OUT / f"changes_{name}.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(confirm, columns=["list", "term", "stays", "provisional_decision", "why"]).to_csv(
    OUT / "待审核人确认.csv", index=False, encoding="utf-8-sig")
print(pd.DataFrame(summary).fillna(0).to_string())
