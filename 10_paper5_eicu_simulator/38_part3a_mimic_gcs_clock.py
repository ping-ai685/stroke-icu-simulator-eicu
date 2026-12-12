"""
第五篇第三部分 a：钟点核实的外部参照。MIMIC-IV（波士顿，美国东部时间）卒中队列 ICU 停留期间 GCS 记录时刻的钟点分布
（chartevents，itemid 220739 / 223900 / 223901），与 eICU 东北部参照（36_part3a_clock.py，假定偏移 −5）及各地区
在锁定偏移下的 GCS 钟点分布比较。GCS 记录时刻是流程标记，与结局无关；只用 ICU 停留期间（intime–outtime）。
输出：audit/t38_mimic_gcs_clock.csv（每小时比例）、audit/t38_gcs_clock_compare.csv（L1 距离）
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.append(str(ROOT))
import project_paths  # noqa: E402

AUD = HERE / "audit"
c = pd.read_csv(ROOT / "04_outputs/tables/patient_level_cohort.csv", usecols=["stay_id", "intime", "outtime"],
                parse_dates=["intime", "outtime"]).set_index("stay_id")
SID = set(c.index)
acc = []
for ch in pd.read_csv(f"{project_paths.MIMIC_IV}/icu/chartevents.csv.gz", usecols=["stay_id", "itemid", "charttime"],
                      chunksize=10_000_000):
    acc.append(ch[ch.itemid.isin([220739, 223900, 223901]) & ch.stay_id.isin(SID)][["stay_id", "charttime"]])
x = pd.concat(acc).drop_duplicates()
x["charttime"] = pd.to_datetime(x.charttime)
x = x[(x.charttime >= x.stay_id.map(c.intime)) & (x.charttime <= x.stay_id.map(c.outtime))]
mp = x.charttime.dt.hour.value_counts(normalize=True).reindex(range(24), fill_value=0).to_numpy()
pd.DataFrame({"hour": range(24), "pct": (100 * mp).round(3)}).to_csv(AUD / "t38_mimic_gcs_clock.csv", index=False)

pr = pd.read_csv(AUD / "t36_clock_profiles.csv", encoding="utf-8-sig")
g = pr[pr.marker == "GCS 记录"]
ne = g[g.group == "东北部参照（当地时间）"].sort_values("hour").pct.to_numpy() / 100
rows = [{"comparison": f"eICU 东北部参照再平移 {s:+d} 小时 对 MIMIC", "l1": round(float(np.abs(np.roll(ne, s) - mp).sum()), 3)}
        for s in range(-3, 4)]
byh = pd.read_csv(AUD / "t36_clock_markers_by_hospital.csv", encoding="utf-8-sig")
reg = byh[byh.marker == "GCS 记录"].set_index("hospitalid").region
for r in sorted(reg.unique()):
    hs = reg.index[reg == r]
    prof = np.mean([g[g.group == f"医院 {h}（锁定偏移）"].sort_values("hour").pct.to_numpy() / 100 for h in hs], axis=0)
    for s in range(-2, 3):
        rows.append({"comparison": f"{r}（{len(hs)} 家，锁定偏移）再平移 {s:+d} 小时 对 MIMIC",
                     "l1": round(float(np.abs(np.roll(prof, s) - mp).sum()), 3)})
out = pd.DataFrame(rows)
out.to_csv(AUD / "t38_gcs_clock_compare.csv", index=False, encoding="utf-8-sig")
print("MIMIC GCS 记录", len(x))
print(out.to_string(index=False))
