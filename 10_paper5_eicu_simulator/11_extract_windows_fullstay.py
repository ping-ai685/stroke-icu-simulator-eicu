"""
第五篇 · 第 1 步提取：ICU 段与整段停留的 6 小时窗口（映射表 v1.0 第 1.2、4 节）

1. ICU 段：p5lib.build_segments（串接 60 分钟内的后续单元记录），保存段表（含结束方式与 T，锁定后才计算）
2. 窗口变量：规则与第二篇 09_eicu_timewindows.py（17 个连续变量）和 16_extract_ctier_with_reviewed_dict.py
   （4 个器官支持标记，使用第二篇冻结词典 v1.0）完全相同，只改两处：
     - 时间轴：段内每条单元记录的偏移加上（该记录入科时刻 − 段的时间零），统一到 ICU 段的时间轴
     - 范围：窗口 0 … max_valid_window，max_valid_window = min(⌊min(T, 720 h) / 6 h⌋, 119)（第四篇
       01_extend_states.py 在 MIMIC 中的延长方式），不再截止于 72 小时
3. 核对（不涉及结局）：没有串接的段，窗口 0–11 的 21 个变量必须与第二篇已有的窗口表逐格相同
   （timewindow_level_raw_eicu.csv、timewindow_ctier_eicu.csv）
输出（个体层面，仅本机）：work/segments.pkl、work/windows_raw_fullstay.pkl、work/windows_ctier_fullstay.pkl；
      汇总：extract/11_核对.csv
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
sys.path.append(str(ROOT))
sys.path.insert(0, str(HERE))
import p5lib as L  # noqa: E402
import project_paths  # noqa: E402

E = Path(project_paths.EICU)
P2 = ROOT / "07_paper2_eicu"
FD2 = P2 / "frozen_dictionary_v1.0"
VAR = os.environ.get("P5_VARIANT", "")                 # "S1"：敏感性分析 S1，输出到单独的文件夹
SUF = f"_{VAR}" if VAR else ""
WORKD = HERE / f"work{SUF}"
WORKD.mkdir(exist_ok=True)
OUTD = HERE / f"extract{SUF}"
OUTD.mkdir(exist_ok=True)
WINDOW, MAXW_CAP = 360, 119


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


# ---------------------------------------------------------------------------
# 1. ICU 段
# ---------------------------------------------------------------------------
coh = pd.read_csv(P2 / "cohort/patient_level_cohort.csv")
pt = pd.read_csv(E / "patient.csv.gz")
sub = pt[pt.patienthealthsystemstayid.isin(set(coh.patienthealthsystemstayid))]
seg = L.build_segments(sub, list(coh.patientunitstayid), sdu_is_exit=(VAR == "S1"))
seg["max_valid_window"] = np.minimum((np.minimum(seg["T"], L.MAXH) * 60 // WINDOW).astype(int), MAXW_CAP)
seg.to_pickle(WORKD / "segments.pkl")
log(f"ICU 段 {len(seg):,}；串接的段 {int((seg.unit_ids.map(len) > 1).sum()):,}")

# 单元记录 → (段 id, 偏移平移分钟)
U2S, SHIFT = {}, {}
for r in seg.itertuples():
    for u, a in zip(r.unit_ids, r.unit_adm_h):
        U2S[u], SHIFT[u] = r.first_id, a * 60
UNITS = set(U2S)
MAXW = seg.set_index("first_id").max_valid_window


def to_segment(df, offcol):
    """单元记录的偏移 → ICU 段时间轴；换成段 id；只保留 0 ≤ 窗口 ≤ max_valid_window。"""
    df = df[df.patientunitstayid.isin(UNITS)].copy()
    df[offcol] = df[offcol] + df.patientunitstayid.map(SHIFT)
    df["patientunitstayid"] = df.patientunitstayid.map(U2S)
    w = df[offcol] // WINDOW
    keep = (w >= 0) & (w <= df.patientunitstayid.map(MAXW))
    out = df.loc[keep].copy()
    out["window_idx"] = w[keep].astype(int)
    return out


def scan(table, usecols, fn, chunk=2_000_000):
    t0, n = time.time(), 0
    for ch in pd.read_csv(E / f"{table}.csv.gz", usecols=usecols, chunksize=chunk, low_memory=False):
        ch = ch[ch.patientunitstayid.isin(UNITS)]
        if len(ch):
            fn(ch)
        n += 1
    log(f"  {table}: {n} 块，{time.time() - t0:.0f} 秒")


# ---------------------------------------------------------------------------
# 2a. 17 个连续变量（第二篇 09 的规则）
# ---------------------------------------------------------------------------
IMPOSSIBLE = {"heart_rate": (20, 300), "sbp": (40, 300), "map": (20, 250), "resp_rate": (0, 80),
              "spo2": (0, 100), "temp_c": (25, 45), "gcs_eye": (1, 4), "gcs_motor": (1, 6),
              "urine_output_ml": (0, 20000), "wbc": (0, 100), "hemoglobin": (2, 20),
              "platelet": (0, 2000), "creatinine": (0, 20), "bun": (0, 200),
              "sodium": (100, 200), "potassium": (1, 10), "glucose": (0, 1500)}
acc = {}


def push(name, df, offcol, valcol, rank=0):
    d = to_segment(df[df[valcol].notna()], offcol)
    if not len(d):
        return
    d = d.rename(columns={offcol: "_off", valcol: "_val"})
    d["_rank"] = rank
    d = d.sort_values(["patientunitstayid", "window_idx", "_rank", "_off"]) \
         .drop_duplicates(["patientunitstayid", "window_idx"], keep="last")
    acc.setdefault(name, []).append(d[["patientunitstayid", "window_idx", "_off", "_rank", "_val"]])


def reduce_last(frames, name):
    if not frames:
        return pd.Series(name=name, dtype="float64")
    d = pd.concat(frames, ignore_index=True)
    d = d.sort_values(["patientunitstayid", "window_idx", "_rank", "_off"])
    d = d.drop_duplicates(["patientunitstayid", "window_idx"], keep="last")
    return d.set_index(["patientunitstayid", "window_idx"])["_val"].rename(name)


LABS = {"wbc": "wbc x 1000", "hemoglobin": "hgb", "platelet": "platelets x 1000", "creatinine": "creatinine",
        "bun": "bun", "sodium": "sodium", "potassium": "potassium", "glucose": "glucose"}


def f_lab(ch):
    nm = ch.labname.fillna("").str.lower()
    for v, key in LABS.items():
        s = ch[nm == key]
        if len(s):
            push(v, s, "labresultoffset", "labresult")


scan("lab", ["patientunitstayid", "labresultoffset", "labname", "labresult"], f_lab, 4_000_000)


def f_va(ch):
    push("sbp", ch, "observationoffset", "noninvasivesystolic", rank=0)
    push("map", ch, "observationoffset", "noninvasivemean", rank=0)


scan("vitalAperiodic", ["patientunitstayid", "observationoffset", "noninvasivesystolic", "noninvasivemean"],
     f_va, 4_000_000)


def f_vp(ch):
    push("heart_rate", ch, "observationoffset", "heartrate")
    push("resp_rate", ch, "observationoffset", "respiration")
    push("spo2", ch, "observationoffset", "sao2")
    push("temp_c", ch, "observationoffset", "temperature", rank=1)
    push("sbp", ch, "observationoffset", "systemicsystolic", rank=1)
    push("map", ch, "observationoffset", "systemicmean", rank=1)


scan("vitalPeriodic", ["patientunitstayid", "observationoffset", "heartrate", "respiration", "sao2", "temperature",
                       "systemicsystolic", "systemicmean"], f_vp)


def f_nc(ch):
    lbl = ch.nursingchartcelltypevallabel.fillna("")
    nm = ch.nursingchartcelltypevalname.fillna("")
    gcs = lbl == "Glasgow coma score"
    for var, s in [("gcs_eye", "Eyes"), ("gcs_motor", "Motor")]:
        d = ch[gcs & (nm == s)].copy()
        if len(d):
            d["_num"] = pd.to_numeric(d.nursingchartvalue, errors="coerce")
            push(var, d, "nursingchartoffset", "_num")
    t = ch[(lbl == "Temperature") & nm.isin(["Temperature (C)", "Temperature (F)"])].copy()
    if len(t):
        t["_num"] = pd.to_numeric(t.nursingchartvalue, errors="coerce")
        f = nm.loc[t.index] == "Temperature (F)"
        t.loc[f, "_num"] = (t.loc[f, "_num"] - 32) * 5 / 9
        push("temp_c", t, "nursingchartoffset", "_num", rank=0)


scan("nurseCharting", ["patientunitstayid", "nursingchartoffset", "nursingchartcelltypevallabel",
                       "nursingchartcelltypevalname", "nursingchartvalue"], f_nc)
urine = []


def f_io(ch):
    lab, path = ch.celllabel.fillna("").str.lower(), ch.cellpath.fillna("").str.lower()
    d = ch[path.str.contains("output") & lab.str.contains("urine|foley|void|catheter", regex=True)]
    d = to_segment(d[d.cellvaluenumeric.notna()], "intakeoutputoffset")
    if len(d):
        urine.append(d.groupby(["patientunitstayid", "window_idx"])["cellvaluenumeric"].sum())


scan("intakeOutput", ["patientunitstayid", "intakeoutputoffset", "cellpath", "celllabel", "cellvaluenumeric"],
     f_io, 4_000_000)

rows = [(s, w) for s in seg.first_id for w in range(int(MAXW[s]) + 1)]
wide = pd.DataFrame(rows, columns=["patientunitstayid", "window_idx"])
for name in ["heart_rate", "sbp", "map", "resp_rate", "spo2", "temp_c", "gcs_eye", "gcs_motor", "wbc",
             "hemoglobin", "platelet", "creatinine", "bun", "sodium", "potassium", "glucose"]:
    wide = wide.merge(reduce_last(acc.get(name, []), name), left_on=["patientunitstayid", "window_idx"],
                      right_index=True, how="left")
u = pd.concat(urine).groupby(level=[0, 1]).sum().rename("urine_output_ml") if urine else None
wide = wide.merge(u, left_on=["patientunitstayid", "window_idx"], right_index=True, how="left")
for v, (lo, hi) in IMPOSSIBLE.items():
    wide.loc[wide[v].notna() & ((wide[v] < lo) | (wide[v] > hi)), v] = np.nan
wide.to_pickle(WORKD / "windows_raw_fullstay.pkl")
log(f"连续变量窗口表 {len(wide):,} 个窗口")

# ---------------------------------------------------------------------------
# 2b. 器官支持标记（第二篇 16 的规则，冻结词典 v1.0）
# ---------------------------------------------------------------------------
dr = pd.read_csv(FD2 / "terms_drugs.csv")
vt = pd.read_csv(FD2 / "terms_ventilation_crrt.csv")
D = {c: set(dr.term[dr["class"] == c]) for c in ["vasoactive", "sedative"]}
V_INV_TREAT = set(vt.term[(vt["class"] == "INVASIVE vent") & (vt.source_field == "treatment.treatmentstring")])
V_INV_AIRWAY = set(vt.term[(vt["class"] == "INVASIVE vent") & (vt.source_field == "respiratoryCare.airwaytype")])
V_NIV_TREAT = set(vt.term[(vt["class"] == "NON-invasive (exclude)") & (vt.source_field == "treatment.treatmentstring")])
V_NIV_CHART = set(vt.term[(vt["class"] == "NON-invasive (exclude)") & (vt.source_field == "respiratoryCharting label")])
V_TIMING = set(vt.term[vt["class"] == "vent-setting evidence"])
V_CRRT = set(vt.term[vt["class"] == "CRRT"])
marks = {}


def mark_df(var, d, w0col, w1col=None):
    for s, a, b in zip(d.patientunitstayid, d[w0col], d[w1col] if w1col else d[w0col]):
        mx = MAXW.get(s)
        if mx is None:
            continue
        for w in range(max(0, int(a)), min(int(mx), int(b)) + 1):
            marks.setdefault(var, set()).add((s, w))


def seg_win(df, offcol):
    """不按范围裁剪的段时间轴窗口编号（区间标记自己裁剪）。"""
    df = df[df.patientunitstayid.isin(UNITS)].copy()
    df[offcol] = df[offcol] + df.patientunitstayid.map(SHIFT)
    df["unit"] = df.patientunitstayid
    df["patientunitstayid"] = df.patientunitstayid.map(U2S)
    return df


t = seg_win(pd.read_csv(E / "treatment.csv.gz", usecols=["patientunitstayid", "treatmentoffset", "treatmentstring"]),
            "treatmentoffset")
t["w"] = t.treatmentoffset // WINDOW
inv_stays = set(t.patientunitstayid[t.treatmentstring.isin(V_INV_TREAT)])
niv_stays = set(t.patientunitstayid[t.treatmentstring.isin(V_NIV_TREAT)])
mark_df("mech_vent", t[t.treatmentstring.isin(V_INV_TREAT)], "w")
mark_df("crrt", t[t.treatmentstring.isin(V_CRRT)], "w")
rc = pd.read_csv(E / "respiratoryCare.csv.gz", usecols=["patientunitstayid", "respcarestatusoffset", "airwaytype",
                                                       "ventstartoffset", "ventendoffset"], low_memory=False)
rc = rc[rc.patientunitstayid.isin(UNITS) & rc.airwaytype.isin(V_INV_AIRWAY)].copy()
sh = rc.patientunitstayid.map(SHIFT)
ok = rc.ventstartoffset.notna() & (rc.ventstartoffset > 0) & rc.ventendoffset.notna() & (rc.ventendoffset > rc.ventstartoffset)
rc["w0"] = np.where(ok, (rc.ventstartoffset + sh) // WINDOW, (rc.respcarestatusoffset + sh) // WINDOW)
rc["w1"] = np.where(ok, (rc.ventendoffset + sh) // WINDOW, rc.w0)
rc["patientunitstayid"] = rc.patientunitstayid.map(U2S)
inv_stays |= set(rc.patientunitstayid)
mark_df("mech_vent", rc, "w0", "w1")
tim = []
for ch in pd.read_csv(E / "respiratoryCharting.csv.gz", usecols=["patientunitstayid", "respchartoffset",
                                                               "respcharttypecat", "respchartvaluelabel"],
                      chunksize=2_000_000, low_memory=False):
    ch = ch[ch.patientunitstayid.isin(UNITS)]
    if not len(ch):
        continue
    key = ch.respcharttypecat.fillna("") + " | " + ch.respchartvaluelabel.fillna("")
    niv_stays |= set(ch.patientunitstayid[key.isin(V_NIV_CHART)].map(U2S))
    tim.append(ch.loc[key.isin(V_TIMING), ["patientunitstayid", "respchartoffset"]])
tim = seg_win(pd.concat(tim, ignore_index=True), "respchartoffset")
tim["w"] = tim.respchartoffset // WINDOW
mark_df("mech_vent", tim[tim.patientunitstayid.isin(inv_stays - niv_stays)], "w")
inf = seg_win(pd.read_csv(E / "infusionDrug.csv.gz", usecols=["patientunitstayid", "infusionoffset", "drugname",
                                                             "drugrate"], low_memory=False), "infusionoffset")
rate = pd.to_numeric(inf.drugrate, errors="coerce")
inf["w"] = inf.infusionoffset // WINDOW
for var, key in [("vasopressor", "vasoactive"), ("sedative", "sedative")]:
    mark_df(var, inf[inf.drugname.isin(D[key]) & (rate.isna() | (rate > 0))], "w")
med = pd.read_csv(E / "medication.csv.gz", usecols=["patientunitstayid", "drugname", "routeadmin", "drugstartoffset",
                                                    "drugstopoffset"], low_memory=False)
med = med[med.patientunitstayid.isin(UNITS) & med.routeadmin.fillna("").str.contains("iv|intraven", case=False)].copy()
s0 = med.drugstartoffset.fillna(0)
e0 = np.where(med.drugstopoffset.notna() & (med.drugstopoffset > s0), med.drugstopoffset, s0)
sh = med.patientunitstayid.map(SHIFT)
med["w0"], med["w1"] = (s0 + sh) // WINDOW, (e0 + sh) // WINDOW
med["patientunitstayid"] = med.patientunitstayid.map(U2S)
for var, key in [("vasopressor", "vasoactive"), ("sedative", "sedative")]:
    mark_df(var, med[med.drugname.isin(D[key])], "w0", "w1")
log("器官支持标记完成")

ct = wide[["patientunitstayid", "window_idx"]].copy()
for var in ["mech_vent", "crrt", "vasopressor", "sedative"]:
    got = marks.get(var, set())
    bridged = set(got)
    by = {}
    for s, w in got:
        by.setdefault(s, []).append(w)
    for s, ws in by.items():
        ws = sorted(ws)
        for a, b in zip(ws, ws[1:]):
            if b - a == 2:
                bridged.add((s, a + 1))
    ct[var] = [1 if k in bridged else 0 for k in zip(ct.patientunitstayid, ct.window_idx)]
ct["vent_interface_absent"] = (~ct.patientunitstayid.isin(inv_stays | niv_stays)).astype(int)
ct.to_pickle(WORKD / "windows_ctier_fullstay.pkl")

# ---------------------------------------------------------------------------
# 3. 核对：没有串接的段，前 12 个窗口与第二篇窗口表逐格相同
# ---------------------------------------------------------------------------
single = set(seg.first_id[seg.unit_ids.map(len) == 1])
R = []
p2r = pd.read_csv(P2 / "windows/timewindow_level_raw_eicu.csv")
p2c = pd.read_csv(P2 / "windows/timewindow_ctier_eicu.csv")
for name, new, old in [("连续变量", wide, p2r), ("器官支持", ct, p2c)]:
    a = new[new.patientunitstayid.isin(single) & (new.window_idx <= 11)].set_index(["patientunitstayid", "window_idx"])
    b = old[old.patientunitstayid.isin(single)].set_index(["patientunitstayid", "window_idx"])
    cols = [c for c in b.columns if c in a.columns]
    b = b[cols].sort_index()
    a = a.loc[b.index, cols]
    for c in cols:
        x, y = a[c].to_numpy(float), b[c].to_numpy(float)
        same = (np.isclose(x, y, rtol=0, atol=1e-9) | (np.isnan(x) & np.isnan(y)))
        R.append({"table": name, "variable": c, "windows": len(b), "mismatch": int((~same).sum())})
R = pd.DataFrame(R)
R.to_csv(OUTD / "11_核对.csv", index=False, encoding="utf-8-sig")
print(R.to_string())
print("与第二篇逐格相同" if (R.mismatch == 0).all() else "有不一致的格子")
