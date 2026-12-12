"""
第五篇 · 参照：MIMIC-IV 第一篇队列常规检验（钠、钾、血糖、血红蛋白、血小板）在 ICU 停留期间的抽血钟点分布。
用于和 eICU 的同一分布对齐，推断 eICU time24 字段与当地时间的偏移（检验时刻是流程标记，与结局无关）。
输出：audit/t04_mimic_lab_clock.csv（每小时比例）
"""
import sys
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))
import project_paths  # noqa: E402
B = project_paths.MIMIC_IV
c = pd.read_csv(ROOT / "04_outputs/tables/patient_level_cohort.csv", usecols=["hadm_id", "intime", "outtime"],
                parse_dates=["intime", "outtime"])
hadm = set(c.hadm_id)
IT = {50983, 50971, 50931, 51222, 51265}
acc = []
for ch in pd.read_csv(f"{B}/hosp/labevents.csv.gz", usecols=["hadm_id", "itemid", "charttime"], chunksize=5_000_000):
    ch = ch[ch.itemid.isin(IT) & ch.hadm_id.isin(hadm)]
    acc.append(ch)
x = pd.concat(acc).merge(c, on="hadm_id")
x["charttime"] = pd.to_datetime(x.charttime)
x = x[(x.charttime >= x.intime) & (x.charttime <= x.outtime)]
x.charttime.dt.hour.value_counts(normalize=True).sort_index().mul(100).round(2).rename("pct").to_csv(
    ROOT / "10_paper5_eicu_simulator/audit/t04_mimic_lab_clock.csv")
print("完成", len(x))
