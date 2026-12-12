"""
第五篇 · eICU 数据核查 第 1 步：在第二篇冻结队列内清点各表的标签、药名、治疗条目（只输出汇总计数）

目的：找出转出条件（v0.3）各组成部分在 eICU 中可能对应的记录，供第 2 步按事先写定的匹配规则计算覆盖率。
只读，不建模；不输出任何病人层面的行。数据路径从项目根目录 data_paths.cfg 读取。

输出（audit/，均为计数）：
  t01_nurse_labels.csv        nurseCharting 的 标签 × 名称 计数（住院次数、记录数）
  t01_resp_labels.csv         respiratoryCharting 的 标签 计数
  t01_infusion_drugs.csv      infusionDrug 药名中与升压药 / 降压药 / 镇静药 / 胰岛素 / 溶栓 / 高渗相关者
  t01_medication_drugs.csv    medication 药名中同上
  t01_treatment_strings.csv   treatment 中与通气、氧疗、升压、降压、溶栓、取栓、癫痫、镇静、高渗、输血、胰岛素相关者
  t01_unit_fields.csv         patient 表中单元类型、入科来源、离科去向、住院结局、年份的分布（全队列）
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
OUT = HERE / "audit"
OUT.mkdir(exist_ok=True)
COH = pd.read_csv(ROOT / "07_paper2_eicu/cohort/patient_level_cohort.csv", usecols=["patientunitstayid"])
IDS = set(COH.patientunitstayid)
print(f"队列 {len(IDS):,} 次 ICU 住院", flush=True)
CH = 5_000_000

PAT = re.compile(
    r"norepi|levophed|epineph|adrenalin|phenyleph|neo-syn|neosyn|dopamin|dobutam|vasopress|milrin|"
    r"nicardip|cardene|clevid|cleviprex|labetal|esmolol|brevibloc|nitropruss|nipride|hydralaz|diltiaz|"
    r"propofol|diprivan|midazol|versed|dexmed|precedex|loraz|ativan|fentan|ketamin|"
    r"insulin|alteplase|activase|tpa|t-pa|tenecteplase|tnkase|thromb|mannitol|osmitrol|"
    r"hypertonic|3%|23\.4|nacl|sodium chloride|saline|"
    r"levetir|keppra|phenyto|dilantin|fosphen|valpro|lacosam|seiz|"
    r"oxygen|o2|high flow|hfnc|bipap|cpap|nippv|niv|non-invasive|noninvasive|ventilat|intubat|airway|"
    r"transfus|prbc|packed|red blood|platelet|ffp|plasma|cryo|"
    r"thrombectomy|embolectomy|endovascular|vasopressor|antihypertens|sedat|rass|agitat|glasgow|gcs",
    re.I)


def scan(table, cols, keycols, filt=None):
    acc = []
    for ch in pd.read_csv(E / f"{table}.csv.gz", usecols=cols, chunksize=CH, dtype=str):
        ch = ch[ch.patientunitstayid.astype(int).isin(IDS)]
        if filt is not None:
            ch = ch[filt(ch)]
        acc.append(ch.groupby(keycols, dropna=False).agg(n_rows=("patientunitstayid", "size"),
                                                         stays=("patientunitstayid", lambda s: set(s))))
        print(f"  {table}: 已读一块", flush=True)
    df = pd.concat(acc)
    g = df.groupby(level=list(range(len(keycols))), dropna=False).agg(
        n_rows=("n_rows", "sum"), stays=("stays", lambda s: set().union(*s)))
    g["n_stays"] = g.stays.map(len)
    return g.drop(columns="stays").reset_index().sort_values("n_stays", ascending=False)


# patient 表的单元与结局字段（全队列分布）
pt = pd.read_csv(E / "patient.csv.gz")
pt = pt[pt.patientunitstayid.isin(IDS)]
rows = []
for col in ["unittype", "unitadmitsource", "unitstaytype", "unitvisitnumber", "unitdischargelocation",
            "unitdischargestatus", "hospitaldischargelocation", "hospitaldischargestatus", "hospitaldischargeyear"]:
    vc = pt[col].astype(str).value_counts(dropna=False)
    rows += [{"field": col, "value": k, "n_stays": int(v)} for k, v in vc.items()]
rows.append({"field": "unitadmittime24_nonmissing", "value": "", "n_stays": int(pt.unitadmittime24.notna().sum())})
rows.append({"field": "unitdischargetime24_nonmissing", "value": "", "n_stays": int(pt.unitdischargetime24.notna().sum())})
pd.DataFrame(rows).to_csv(OUT / "t01_unit_fields.csv", index=False)

scan("nurseCharting", ["patientunitstayid", "nursingchartcelltypecat", "nursingchartcelltypevallabel",
                       "nursingchartcelltypevalname"],
     ["nursingchartcelltypecat", "nursingchartcelltypevallabel", "nursingchartcelltypevalname"]
     ).to_csv(OUT / "t01_nurse_labels.csv", index=False)
scan("respiratoryCharting", ["patientunitstayid", "respcharttypecat", "respchartvaluelabel"],
     ["respcharttypecat", "respchartvaluelabel"]).to_csv(OUT / "t01_resp_labels.csv", index=False)
scan("infusionDrug", ["patientunitstayid", "drugname"], ["drugname"],
     lambda c: c.drugname.fillna("").str.contains(PAT)).to_csv(OUT / "t01_infusion_drugs.csv", index=False)
scan("medication", ["patientunitstayid", "drugname", "routeadmin"], ["drugname", "routeadmin"],
     lambda c: c.drugname.fillna("").str.contains(PAT)).to_csv(OUT / "t01_medication_drugs.csv", index=False)
scan("treatment", ["patientunitstayid", "treatmentstring"], ["treatmentstring"],
     lambda c: c.treatmentstring.fillna("").str.contains(PAT)).to_csv(OUT / "t01_treatment_strings.csv", index=False)
print("完成", flush=True)
