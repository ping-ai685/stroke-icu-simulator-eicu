"""
第五篇 · 冻结词典的全段完整性检查（固定的自动检查；审核人 2026-11-12 意见）

范围：整个 ICU 段的全部单元记录（首个单元 + 串接的后续单元，与正式提取完全相同），不只是首个单元。
对每个来源，凡"像候选术语"（候选规则写在下面，与审核清单的匹配规则一致或更宽）但不在冻结词典中的名称，全部列出。
通过标准：未知名称数 = 0。不为 0 时，正式提取不得进行。

用法：.venv/bin/python 10_paper5_eicu_simulator/16_dictionary_completeness_check.py frozen_dictionary_p5_v1.2
输出：extract/16_词典完整性_<版本>.csv（来源、名称、记录数、单元住院数）
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
sys.path.append(str(ROOT))
import project_paths  # noqa: E402

E = Path(project_paths.EICU)
VER = sys.argv[1] if len(sys.argv) > 1 else "frozen_dictionary_p5_v1.1"
FD5 = HERE / VER
d2 = pd.read_csv(ROOT / "07_paper2_eicu/frozen_dictionary_v1.0/terms_drugs.csv")
v2 = pd.read_csv(ROOT / "07_paper2_eicu/frozen_dictionary_v1.0/terms_ventilation_crrt.csv")
d5 = pd.read_csv(FD5 / "terms_drugs.csv", encoding="utf-8-sig", keep_default_na=False)
r5 = pd.read_csv(FD5 / "terms_resp_devices.csv", encoding="utf-8-sig", keep_default_na=False)
i5 = pd.read_csv(FD5 / "terms_intake_output.csv", encoding="utf-8-sig", keep_default_na=False)
t5 = pd.read_csv(FD5 / "terms_treatment.csv", encoding="utf-8-sig", keep_default_na=False)
# 第二篇审核过的全部通气 / CRRT 条目（含审核判为"不计"的），冻结词典 v1.0 只保留了计入的条目
p2rev = pd.read_csv(ROOT / "07_paper2_eicu/review_returned/termlist_3_ventilation_crrt_REVIEWED.csv", encoding="utf-8-sig")
P2_REVIEWED = set(p2rev.treatmentstring)
seg = pd.read_pickle(HERE / "work/segments.pkl")
UNITS = {u for us in seg.unit_ids for u in us}

DRUG_PAT = (r"nicardip|cardene|clevid|labetal|esmolol|nitropruss|insulin|mannitol|osmitrol|hypertonic|3 ?%|23\.4|"
            r"prbc|rbc|transfus|platelet|ffp|plasma|alteplase|\btpa\b|tenecteplase|\bhts\b|norepi|levophed|epineph|"
            r"phenyleph|dopamin|dobutam|vasopressin|milrin|propofol|midazol|dexmed|precedex|loraz")
SOURCES = [
    ("infusionDrug", ["patientunitstayid", "drugname"], "drugname", None,
     set(d2.term) | set(d5.term[d5.source_table == "infusionDrug"]), DRUG_PAT),
    ("medication", ["patientunitstayid", "drugname"], "drugname", None,
     set(d2.term) | set(d5.term[d5.source_table == "medication"]), r"mannitol|osmitrol|alteplase|activase|tenecteplase"),
    ("nurseCharting", ["patientunitstayid", "nursingchartcelltypevallabel", "nursingchartvalue"], "nursingchartvalue",
     ("nursingchartcelltypevallabel", ["O2 Admin Device"]), set(r5.term[r5.source_table == "nurseCharting"]), r"."),
    ("respiratoryCharting", ["patientunitstayid", "respchartvaluelabel", "respchartvalue"], "respchartvalue",
     ("respchartvaluelabel", ["O2 Device", "Oxygen Delivery Method", "Respiratory Device"]),
     set(r5.term[r5.source_table == "respiratoryCharting"]), r"."),
    ("intakeOutput", ["patientunitstayid", "celllabel"], "celllabel", None, set(i5.term),
     r"prbc|rbc|packed|blood|platelet|ffp|plasma|cryo|transfus|mannitol|osmitrol|3 ?%|hypertonic|23\.4|\bhts\b"),
    ("treatment", ["patientunitstayid", "treatmentstring"], "treatmentstring", None,
     set(t5.term) | set(v2.term[v2.source_field == "treatment.treatmentstring"]) | P2_REVIEWED,
     r"thrombolytic|thrombectomy|embolectomy|endovascular|hypertonic|mannitol|blood product|transfus|packed red|"
     r"insulin|antihypertens|vasodilat|ventilation and oxygenation"),
]
rows = []
for name, cols, col, filt, known, pat in SOURCES:
    for ch in pd.read_csv(E / f"{name}.csv.gz", usecols=cols, chunksize=5_000_000, low_memory=False, dtype=str):
        ch = ch[ch.patientunitstayid.astype(int).isin(UNITS)]
        if filt:
            ch = ch[ch[filt[0]].isin(filt[1])]
        x = ch[ch[col].notna() & ~ch[col].isin(known) & ch[col].str.contains(pat, case=False, regex=True)]
        rows.append(x.assign(source=name, term=x[col])[["source", "term", "patientunitstayid"]])
    print(f"已查 {name}", flush=True)
d = pd.concat(rows)
out = d.groupby(["source", "term"]).agg(rows=("patientunitstayid", "size"),
                                        unit_stays=("patientunitstayid", "nunique")).reset_index()
(HERE / "extract").mkdir(exist_ok=True)
out.to_csv(HERE / "extract" / f"16_词典完整性_{VER}.csv", index=False, encoding="utf-8-sig")
print(out.groupby("source").size().to_string() if len(out) else "")
print(f"{VER}：全段未知名称 {len(out)} 个", "→ 通过" if len(out) == 0 else "→ 不通过，正式提取不得进行")
