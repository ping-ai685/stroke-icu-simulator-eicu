"""
第五篇第三部分 a（方案 v0.3 第 1 节）：当地钟点的核实。不看任何结局。
锁定的医院钟点偏移（prelock/固定名单_医院钟点偏移.csv）由检验抽血钟点推断，候选只在地区时区内（夏令时 ±1 小时）。
本脚本用两类与结局无关、且与检验无关的记录，独立检查这一偏移：
  标记 1：GCS 记录时刻（nurseCharting，“Glasgow coma score”）——护士评估的日内节律；
  标记 2：医嘱开立时刻（medication.drugorderoffset）——查房与开医嘱的日内节律。
做法与锁定时相同：以东北部医院（偏移固定 −5）的当地钟点分布为参照，对每家主分析医院在候选偏移中选 L1 距离最小者，
  看是否与锁定偏移一致；另外在 −9 至 −3 全部偏移中选最优，检查是否有地区候选之外的偏移明显更好。
参照本身的外部核对：eICU 东北部检验钟点（−5）与 MIMIC-IV（波士顿）检验钟点分布的 L1 距离随偏移的变化（只用汇总表）。
只用每家医院 24 小时的记录比例（汇总数），不读结局字段；记录只限 ICU 停留期间（与锁定时相同，用 unitdischargeoffset 作上界）。
输出：audit/t36_clock_markers_by_hospital.csv、audit/t36_clock_profiles.csv、audit/t36_clock_summary.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.append(str(ROOT))
import p5lib as L  # noqa: E402
import project_paths  # noqa: E402

E = Path(project_paths.EICU)
AUD = HERE / "audit"
CH = 5_000_000
off = pd.read_csv(HERE / "prelock/固定名单_医院钟点偏移.csv", encoding="utf-8-sig").set_index("hospitalid")
_ph = pd.read_csv(HERE / "prelock/固定名单_主分析医院.csv", encoding="utf-8-sig")
prim_h = set(_ph.hospitalid[_ph.primary_hospital])
assert len(prim_h) == 36
pt = pd.read_csv(E / "patient.csv.gz", usecols=["patientunitstayid", "hospitalid", "unitadmittime24", "unitdischargeoffset"])
hos = pd.read_csv(E / "hospital.csv.gz").set_index("hospitalid")
region = lambda h: hos.region.get(h) if isinstance(hos.region.get(h), str) else "未知"  # noqa: E731
H_USE = prim_h | {h for h in off.index if region(h) == "Northeast"}
allp = pt[pt.hospitalid.isin(H_USE)].set_index("patientunitstayid")
t24 = pd.to_datetime(allp.unitadmittime24, format="%H:%M:%S", errors="coerce")
adm_utc_h = (t24.dt.hour + t24.dt.minute / 60)
end_min = allp.unitdischargeoffset
IDS = set(allp.index)


def utc_hours(df, col):
    df = df[(df[col] >= 0) & (df[col] <= df.patientunitstayid.map(end_min))]
    h = np.floor(df.patientunitstayid.map(adm_utc_h) + df[col] / 60)
    ok = h.notna()
    return pd.DataFrame({"hospitalid": df.patientunitstayid.map(allp.hospitalid)[ok].to_numpy(),
                         "utc_h": h[ok].astype(int).to_numpy() % 24})


def scan(table, cols, filt, col):
    acc = []
    for ch in pd.read_csv(E / f"{table}.csv.gz", usecols=cols, chunksize=CH):
        ch = ch[ch.patientunitstayid.isin(IDS)]
        ch = ch[filt(ch)]
        acc.append(utc_hours(ch, col))
    return pd.concat(acc)


markers = {
    "GCS 记录": scan("nurseCharting", ["patientunitstayid", "nursingchartoffset", "nursingchartcelltypevallabel"],
                   lambda x: x.nursingchartcelltypevallabel == "Glasgow coma score", "nursingchartoffset"),
    "医嘱开立": scan("medication", ["patientunitstayid", "drugorderoffset"], lambda x: x.drugorderoffset.notna(),
                 "drugorderoffset"),
}
print("读取完成", {k: len(v) for k, v in markers.items()}, flush=True)

rows, prof = [], []
for mk, d in markers.items():
    ne = d[d.hospitalid.map(region) == "Northeast"]
    ref = np.roll(L.hour_profile(ne.utc_h), -5)
    prof.append(pd.DataFrame({"marker": mk, "group": "东北部参照（当地时间）", "hour": range(24), "pct": 100 * ref}))
    for h in sorted(prim_h):
        x = d.loc[d.hospitalid == h, "utc_h"].to_numpy()
        locked = int(off.loc[h, "offset_h"])
        r = {"marker": mk, "hospitalid": h, "region": region(h), "n_records": len(x), "locked_offset": locked}
        if len(x) < L.MIN_LABS:
            r.update(best_in_region=None, agree=None, best_any=None, note="记录少于 500 条，不判断")
            rows.append(r)
            continue
        p = L.hour_profile(x)
        dist = {o: float(np.abs(np.roll(p, o) - ref).sum()) for o in range(-9, -2)}
        cand = L.CANDIDATES.get(region(h), L.UNKNOWN_CAND)
        b_reg = min(cand, key=lambda o: dist[o])
        b_any = min(dist, key=dist.get)
        r.update(best_in_region=b_reg, agree=b_reg == locked, best_any=b_any, l1_locked=round(dist[locked], 3),
                 l1_best_any=round(dist[b_any], 3), note="")
        rows.append(r)
        prof.append(pd.DataFrame({"marker": mk, "group": f"医院 {h}（锁定偏移）", "hour": range(24),
                                  "pct": 100 * np.roll(p, locked)}))
out = pd.DataFrame(rows)
out.to_csv(AUD / "t36_clock_markers_by_hospital.csv", index=False, encoding="utf-8-sig")
pd.concat(prof).to_csv(AUD / "t36_clock_profiles.csv", index=False, encoding="utf-8-sig")

# 参照的外部核对：eICU 东北部检验（UTC 汇总表）对 MIMIC-IV 检验钟点
lab_reg = pd.read_csv(AUD / "t02_lab_clock_by_region.csv")
mim = pd.read_csv(AUD / "t04_mimic_lab_clock.csv")
ne_utc = lab_reg["Northeast"].to_numpy() / lab_reg["Northeast"].sum()
mp = mim.pct.to_numpy() / mim.pct.sum()
ext = {o: round(float(np.abs(np.roll(ne_utc, o) - mp).sum()), 3) for o in range(-9, -2)}

summ = []
for mk in markers:
    o = out[(out.marker == mk) & out.agree.notna()]
    summ.append({"item": f"{mk}：可判断的医院数", "value": len(o)})
    summ.append({"item": f"{mk}：地区候选中最优偏移与锁定一致的医院数", "value": int(o.agree.astype(bool).sum())})
    summ.append({"item": f"{mk}：全部偏移中最优者落在地区候选之外的医院数", "value": int((~o.apply(
        lambda r: r.best_any in L.CANDIDATES.get(r.region, L.UNKNOWN_CAND), axis=1)).sum())})
summ.append({"item": "两种标记都可判断且都与锁定一致的医院数",
             "value": int(out.pivot(index="hospitalid", columns="marker", values="agree").fillna(False).astype(bool).all(axis=1).sum())})
summ.append({"item": "参照外部核对：eICU 东北部检验（UTC）平移后与 MIMIC-IV 检验钟点的 L1 距离", "value": str(ext)})
summ.append({"item": "参照外部核对：L1 最小的平移", "value": min(ext, key=ext.get)})
S = pd.DataFrame(summ)
S.to_csv(AUD / "t36_clock_summary.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 200, "display.max_colwidth", 120)
print(S.to_string(index=False))
print(out.drop(columns=["note"]).to_string(index=False))
