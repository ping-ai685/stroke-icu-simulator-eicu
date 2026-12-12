"""
第五篇稿件表 1：主分析人群（2,911 人 / 36 家）与 39 家 GCS 合格医院、扩展人群的特征。只输出汇总数。
输出：results/manuscript_table1.csv
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch  # noqa: F401
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p5_frozen as PF  # noqa: E402,F401
import simlib as S  # noqa: E402

P = S.load_tables(HERE / "work_eicu")["P"]
coh = pd.read_csv(HERE.parent / "07_paper2_eicu/cohort/patient_level_cohort.csv").set_index("patientunitstayid")
X = P.join(coh[["gender", "unittype", "numbedscategory", "teachingstatus", "region"]])
elig = pd.read_csv(HERE.parent / "07_paper2_eicu/cohort/hospital_eligibility_frozen.csv")
EH = set(elig.hospitalid[elig.eligible == 1])
groups = {"primary": X[X.primary], "gcs39": X[X.extended & X.hospitalid.isin(EH)], "extended": X[X.extended]}
R = []
def add(item, f):
    R.append({"item": item, **{g: f(d) for g, d in groups.items()}})
def npct(mask_fn):
    return lambda d: f"{int(mask_fn(d).sum()):,} ({100 * mask_fn(d).mean():.1f})"
def med(col):
    return lambda d: f"{d[col].median():.0f} ({d[col].quantile(.25):.0f}–{d[col].quantile(.75):.0f})"
add("Hospitals, n", lambda d: f"{d.hospitalid.nunique()}")
add("Patients, n", lambda d: f"{len(d):,}")
add("Patients per hospital, median (IQR) [range]", lambda d: (lambda c: f"{c.median():.0f} ({c.quantile(.25):.0f}–{c.quantile(.75):.0f}) [{c.min()}–{c.max()}]")(d.hospitalid.value_counts()))
add("Age, median (IQR)", med("age_at_adm_capped"))
add("Female", npct(lambda d: d.gender == "Female"))
for s in ["AIS", "ICH", "SAH"]:
    add(f"Subtype {s}", npct(lambda d, s=s: d.subtype == s))
add("Reperfusion (AIS)", lambda d: (lambda a: f"{int(a.reperfusion.sum()):,} ({100 * a.reperfusion.mean():.1f})")(d[d.subtype == "AIS"]))
for e in ["ED", "ward", "OR", "direct", "prior_ICU"]:
    add(f"Entry {e}", npct(lambda d, e=e: d.entry == e))
for u in ["Neuro ICU", "Med-Surg ICU", "MICU", "SICU"]:
    add(f"First unit {u}", npct(lambda d, u=u: d.unittype == u))
add("First unit other cardiac/CT ICU", npct(lambda d: ~d.unittype.isin(["Neuro ICU", "Med-Surg ICU", "MICU", "SICU"])))
add("Teaching hospital", npct(lambda d: d.teachingstatus.astype(str).str.lower().isin(["t", "true", "1"])))
for r in ["Midwest", "Northeast", "South", "West"]:
    add(f"Region {r}", npct(lambda d, r=r: d.region == r))
add("ICU segment LOS h, median (IQR)", med("T"))
add("Died in ICU", npct(lambda d: d.end_type == "died"))
add("Alive exit", npct(lambda d: d.end_type == "exit"))
add("Censored: SDU without linked record", npct(lambda d: d.end_type == "censor_sdu"))
add("Censored: other ICU without linked record", npct(lambda d: d.end_type == "censor_icu"))
add("Truncated at 720 h", npct(lambda d: d.trunc.astype(bool)))
out = pd.DataFrame(R)
out.to_csv(HERE / "results/manuscript_table1.csv", index=False, encoding="utf-8-sig")
print(out.to_string())
