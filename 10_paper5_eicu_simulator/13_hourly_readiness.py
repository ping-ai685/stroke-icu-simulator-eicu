"""
第五篇 · 第 3 步提取：逐小时转出条件 v0.3（映射表 v1.0 第 6 节）与再灌注（第 3 节、规则 R1 / R2）

时间轴：ICU 段（11 步的段表），单位小时；整点 k = 0 … floor(min(T, 720))。
所有判断规则调用 p5lib（已有单元测试）：recent_marks（此前 X 小时内有记录）、active_marks（区间进行中）、
infusion_intervals（6.1 输液区间重建）、medication_intervals、gcs_records / confirmed_drops / gcs_unknown_marks、
lab_critical_marks、reperfusion、reperf_unmet_marks。
术语：第二篇冻结词典 v1.0（升压药、镇静药、通气）＋ 第五篇冻结词典 v1.2（其余）；冻结词典以外的新名称报错。

主分析列：R、C、CBP、N_unk、N_drop、N_sed、N_rass、N_seiz（恒为 False，映射表 6.3）、M_lab、M_evt、M_ins、P。
敏感性分析列（映射表第 11 节；只提取，不参与主分析）：
  S4  N_unk_S4（GCS 总分也算一次记录）          S5  N_drop_S5（语言分按原样使用）
  S6  C_S6、CBP_S6、N_sed_S6、M_ins_S6（桥接 12 小时）
  S8  M_evt_S8（高渗盐水名称从宽）               S9  R_S9、M_evt_S9、M_ins_S9（treatment 作用 12 小时）
  S10 R_S10、M_evt_S10、M_ins_S10（不用 treatment） S11 / S12  P_S11、P_S12（再灌注变体）
  S13 R_S13（锁定后、看结果前增加，2026-11-12 雷萍决定，见实施记录）：呼吸机参数标签（vent-setting evidence）只在
      有明确有创证据（第二篇定义：treatment 有创通气条目或 respiratoryCare 气道为 ETT / 气切）且没有无创记录
      （treatment 无创条目或 respiratoryCharting 无创标签）的段中计入，与第二篇 16 步的规则相同；其他来源不变
输出（个体层面，仅本机）：work/hourly_components.pkl、work/fixed_inputs.pkl；汇总：extract/13_覆盖.csv
"""
import os
import re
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
FD2, FD5 = P2 / "frozen_dictionary_v1.0", HERE / "frozen_dictionary_p5_v1.2"
VAR = os.environ.get("P5_VARIANT", "")                 # "S1"：敏感性分析 S1，输出到单独的文件夹
SUF = f"_{VAR}" if VAR else ""
WORKD, OUTD = HERE / f"work{SUF}", HERE / f"extract{SUF}"
OUTD.mkdir(exist_ok=True)
CH = 5_000_000


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


seg = pd.read_pickle(WORKD / "segments.pkl")
coh = pd.read_csv(P2 / "cohort/patient_level_cohort.csv").set_index("patientunitstayid")
U2S, SHIFT = {}, {}
for r in seg.itertuples():
    for u, a in zip(r.unit_ids, r.unit_adm_h):
        U2S[u], SHIFT[u] = r.first_id, a * 60
UNITS = set(U2S)
KMAX = {r.first_id: int(np.floor(min(r.T, L.MAXH))) for r in seg.itertuples()}
SEGS = list(seg.first_id)


def seg_time(df, offcol):
    """单元记录 → ICU 段：列 sid（段 id）与 t（距时间零的小时）。"""
    df = df[df.patientunitstayid.isin(UNITS)].copy()
    df["t"] = (df[offcol] + df.patientunitstayid.map(SHIFT)) / 60
    df["sid"] = df.patientunitstayid.map(U2S)
    return df


def read(table, cols, filt):
    acc = []
    for ch in pd.read_csv(E / f"{table}.csv.gz", usecols=cols, chunksize=CH, low_memory=False):
        ch = ch[ch.patientunitstayid.isin(UNITS)]
        acc.append(ch[filt(ch)])
    log(f"  已读 {table}")
    return pd.concat(acc, ignore_index=True)


# ---------------------------------------------------------------------------
# 冻结词典
# ---------------------------------------------------------------------------
d2 = pd.read_csv(FD2 / "terms_drugs.csv")
v2 = pd.read_csv(FD2 / "terms_ventilation_crrt.csv")
d5 = pd.read_csv(FD5 / "terms_drugs.csv", encoding="utf-8-sig", keep_default_na=False)
r5 = pd.read_csv(FD5 / "terms_resp_devices.csv", encoding="utf-8-sig", keep_default_na=False)
i5 = pd.read_csv(FD5 / "terms_intake_output.csv", encoding="utf-8-sig", keep_default_na=False)
t5 = pd.read_csv(FD5 / "terms_treatment.csv", encoding="utf-8-sig", keep_default_na=False)
VASO, SED = set(d2.term[d2["class"] == "vasoactive"]), set(d2.term[d2["class"] == "sedative"])
inf5 = d5[d5.source_table == "infusionDrug"]
INF_CLS = dict(zip(inf5.term, inf5["class"]))
INF_S8 = set(inf5.term[inf5.sensitivity == "S8"])
MED5 = d5[d5.source_table == "medication"]
MED_MAN = set(MED5.term[MED5["class"] == "甘露醇"])
TRT_CLS = dict(zip(t5.term, t5["class"]))
IO_CLS = dict(zip(i5.term, i5["class"]))
DEV_CLS = {(s, f, t): c for s, f, t, c in zip(r5.source_table, r5.field, r5.term, r5["class"])}
TRT_RESP = set(v2.term[(v2.source_field == "treatment.treatmentstring") & v2["class"].isin(["INVASIVE vent", "NON-invasive (exclude)"])])
TRT_INV = set(v2.term[(v2.source_field == "treatment.treatmentstring") & (v2["class"] == "INVASIVE vent")])
CHART_RESP = set(v2.term[(v2.source_field == "respiratoryCharting label") & v2["class"].isin(["vent-setting evidence", "NON-invasive (exclude)"])])
CHART_TIMING = set(v2.term[(v2.source_field == "respiratoryCharting label") & (v2["class"] == "vent-setting evidence")])
CHART_NIV = set(v2.term[(v2.source_field == "respiratoryCharting label") & (v2["class"] == "NON-invasive (exclude)")])
TRT_NIV = set(v2.term[(v2.source_field == "treatment.treatmentstring") & (v2["class"] == "NON-invasive (exclude)")])
AIRWAY_INV = set(v2.term[(v2.source_field == "respiratoryCare.airwaytype") & (v2["class"] == "INVASIVE vent")])
AIRWAY_ETT = {"Oral ETT", "Nasal ETT"}

# ---------------------------------------------------------------------------
# 读取
# ---------------------------------------------------------------------------
trt = seg_time(read("treatment", ["patientunitstayid", "treatmentoffset", "treatmentstring"],
                    lambda x: x.treatmentstring.notna()), "treatmentoffset")
rc = seg_time(read("respiratoryCare", ["patientunitstayid", "respcarestatusoffset", "airwaytype", "ventstartoffset",
                                       "ventendoffset"], lambda x: x.patientunitstayid.notna()), "respcarestatusoffset")
rch = read("respiratoryCharting", ["patientunitstayid", "respchartoffset", "respcharttypecat", "respchartvaluelabel",
                                   "respchartvalue"],
           lambda x: x.respchartvaluelabel.isin(["O2 Device", "Oxygen Delivery Method", "Respiratory Device"]) |
           (x.respcharttypecat.fillna("") + " | " + x.respchartvaluelabel.fillna("")).isin(CHART_RESP))
rch = seg_time(rch, "respchartoffset")
nc = seg_time(read("nurseCharting", ["patientunitstayid", "nursingchartoffset", "nursingchartcelltypevallabel",
                                     "nursingchartcelltypevalname", "nursingchartvalue"],
                   lambda x: x.nursingchartcelltypevallabel.isin(["Glasgow coma score", "Sedation Scale/Score/Goal",
                                                                  "RASS", "O2 Admin Device"])), "nursingchartoffset")
inf = seg_time(read("infusionDrug", ["patientunitstayid", "infusionoffset", "drugname", "drugrate"],
                    lambda x: x.drugname.notna()), "infusionoffset")
med = seg_time(read("medication", ["patientunitstayid", "drugstartoffset", "drugstopoffset", "drugname", "routeadmin"],
                    lambda x: x.drugname.notna()), "drugstartoffset")
med["t_stop"] = (med.drugstopoffset + med.patientunitstayid.map(SHIFT)) / 60
io = seg_time(read("intakeOutput", ["patientunitstayid", "intakeoutputoffset", "celllabel"],
                   lambda x: x.celllabel.isin(set(IO_CLS))), "intakeoutputoffset")
lab = seg_time(read("lab", ["patientunitstayid", "labresultoffset", "labname", "labresult"],
                    lambda x: x.labname.isin(set(L.LABS))), "labresultoffset")
lab["v"] = pd.to_numeric(lab.labresult, errors="coerce")
lab = lab.dropna(subset=["v"])

# 冻结词典以外的新名称：报错（映射表、冻结词典的约定）
CAND = r"nicardip|cardene|clevid|labetal|esmolol|nitropruss|insulin|mannitol|osmitrol|hypertonic|3 ?%|23\.4|" \
       r"prbc|transfus|alteplase|\btpa\b|tenecteplase|\bhts\b"
L.check_unrecognised(inf.drugname.unique(), set(d2.term) | set(inf5.term), CAND)
dev_obs = set(zip(np.where(nc.nursingchartcelltypevallabel == "O2 Admin Device", "nurseCharting", ""),
                  nc.nursingchartcelltypevallabel, nc.nursingchartvalue.astype(str)))
log("冻结词典检查通过")

# ---------------------------------------------------------------------------
# 事件表（每类：sid、t）
# ---------------------------------------------------------------------------
trt["cls"] = trt.treatmentstring.map(TRT_CLS)
dev_nc = nc[nc.nursingchartcelltypevallabel == "O2 Admin Device"].copy()
dev_nc["cls"] = [DEV_CLS.get(("nurseCharting", "O2 Admin Device", str(v))) for v in dev_nc.nursingchartvalue]
dev_rc = rch[rch.respchartvaluelabel.isin(["O2 Device", "Oxygen Delivery Method", "Respiratory Device"])].copy()
dev_rc["cls"] = [DEV_CLS.get(("respiratoryCharting", f, str(v))) for f, v in zip(dev_rc.respchartvaluelabel, dev_rc.respchartvalue)]
dev = pd.concat([dev_nc[["sid", "t", "cls"]], dev_rc[["sid", "t", "cls"]]])
dev = dev[dev.cls.fillna("").str.startswith("呼吸支持")]
key = rch.respcharttypecat.fillna("") + " | " + rch.respchartvaluelabel.fillna("")
ev = {
    "trt_resp": trt[trt.treatmentstring.isin(TRT_RESP)],
    "trt_inv": trt[trt.treatmentstring.isin(TRT_INV)],
    "chart_resp": rch[key.isin(CHART_RESP)],
    "chart_niv": rch[key.isin(CHART_NIV)],
    "chart_timing": rch[key.isin(CHART_TIMING)],
    "airway_ett": rc[rc.airwaytype.isin(AIRWAY_ETT)],
    "dev_resp": dev,
    "dev_inv": dev[dev.cls == "呼吸支持：有创通气"],
    "trt_hyp": trt[trt.cls == "高渗盐水"], "trt_man": trt[trt.cls == "甘露醇"], "trt_tf": trt[trt.cls == "输血"],
    "trt_ins": trt[trt.cls == "胰岛素泵入"],
    "io_evt": io[io.celllabel.map(IO_CLS).isin(["高渗盐水", "甘露醇", "输血"])],
}
rv = rc[rc.ventstartoffset.notna() & rc.ventendoffset.notna() & (rc.ventendoffset > rc.ventstartoffset)].copy()
rv["s"] = (rv.ventstartoffset + rv.patientunitstayid.map(SHIFT)) / 60
rv["e"] = (rv.ventendoffset + rv.patientunitstayid.map(SHIFT)) / 60
rate = pd.to_numeric(inf.drugrate, errors="coerce")
valid = rate.isna() | (rate > 0)
inf["cls"] = np.select([inf.drugname.isin(VASO), inf.drugname.isin(SED)], ["vaso", "sed"],
                       default=inf.drugname.map(INF_CLS).fillna(""))
ev["inf_evt"] = inf[valid & inf.cls.isin(["高渗盐水", "甘露醇", "输血"])]
ev["inf_evt_S8"] = inf[valid & inf.drugname.isin(INF_S8)]
medIV = med[med.routeadmin.fillna("").str.contains("iv|intraven", case=False)]
ev["med_man"] = medIV[medIV.drugname.isin(MED_MAN)]


def by_sid(df, cols=("t",)):
    return {s: g for s, g in df.groupby("sid")} if len(df) else {}


EVS = {k: {s: g.t.to_numpy() for s, g in v.groupby("sid")} for k, v in ev.items()}
INF = {c: by_sid(inf[inf.cls == c]) for c in ["vaso", "sed", "降压药泵入", "胰岛素泵入"]}
MEDV = {c: by_sid(medIV[medIV.drugname.isin(VASO if c == "vaso" else SED)]) for c in ["vaso", "sed"]}
RV = by_sid(rv)
gnc = nc[nc.nursingchartcelltypevallabel == "Glasgow coma score"]
GCS = by_sid(gnc[gnc.t >= -24])
sedsc = nc[nc.nursingchartcelltypevallabel == "Sedation Scale/Score/Goal"]
scale = sedsc[sedsc.nursingchartcelltypevalname == "Sedation Scale"][["sid", "t", "nursingchartvalue"]].rename(
    columns={"nursingchartvalue": "scale"})
score = sedsc[sedsc.nursingchartcelltypevalname == "Sedation Score"].merge(scale, on=["sid", "t"], how="inner")
rass = pd.concat([score[score.scale == "RASS"][["sid", "t", "nursingchartvalue"]],
                  nc[nc.nursingchartcelltypevallabel == "RASS"][["sid", "t", "nursingchartvalue"]]])
rass = rass[pd.to_numeric(rass.nursingchartvalue, errors="coerce") >= 3]
EVS["rass3"] = {s: g.t.to_numpy() for s, g in rass.groupby("sid")}
LAB = by_sid(lab.rename(columns={"labname": "labname"}))
# S13：第二篇的"明确有创且无无创"段
S13_INV = set(trt.sid[trt.treatmentstring.isin(TRT_INV)]) | set(rc.sid[rc.airwaytype.isin(AIRWAY_INV)])
S13_NIV = set(trt.sid[trt.treatmentstring.isin(TRT_NIV)]) | set(ev["chart_niv"].sid)
S13_OK = S13_INV - S13_NIV
# 第二部分 U1a（补充方案 v1.0 第 2.1 节）：有创时段、结束边界、参数标签与 RR 标签
BND = pd.read_csv(HERE / "frozen_boundary_devices_v1.0.csv", encoding="utf-8-sig")
BND_KEYS = set(zip(BND.source_table[BND.boundary], BND.field[BND.boundary], BND.value[BND.boundary].astype(str)))
_dnc = nc[nc.nursingchartcelltypevallabel == "O2 Admin Device"]
_drc = rch[rch.respchartvaluelabel.isin(["O2 Device", "Oxygen Delivery Method", "Respiratory Device"])]
_bnd = pd.concat([
    _dnc[[("nurseCharting", "O2 Admin Device", str(v)) in BND_KEYS for v in _dnc.nursingchartvalue]][["sid", "t"]],
    _drc[[("respiratoryCharting", f, str(v)) in BND_KEYS for f, v in zip(_drc.respchartvaluelabel, _drc.respchartvalue)]][["sid", "t"]],
    ev["chart_niv"][["sid", "t"]], trt[trt.treatmentstring.isin(TRT_NIV)][["sid", "t"]]])
_inv = pd.concat([ev["trt_inv"][["sid", "t"]], rc[rc.airwaytype.isin(AIRWAY_INV)][["sid", "t"]], ev["dev_inv"][["sid", "t"]]])
RR_KEYS = {k for k in CHART_TIMING if k.endswith("| RR (patient)") or k.endswith("| Total RR")}
assert len(RR_KEYS) == 2, RR_KEYS
_par = rch[key.isin(CHART_TIMING - RR_KEYS)][["sid", "t"]]
_rr = rch[key.isin(RR_KEYS)][["sid", "t"]]
_mins = lambda df: {s_: np.unique(np.rint(g.t.to_numpy(float) * 60).astype(np.int64)) for s_, g in df.groupby("sid")}  # noqa: E731
UBND, UINV, UPAR, URR = _mins(_bnd), _mins(_inv), _mins(_par), _mins(_rr)
UQC = []
log("事件表完成")


def ints(intervals, K):
    return L.active_marks([a for a, _ in intervals], [b for _, b in intervals], K)


def recent(name, sid, K, h=L.RECENT_H):
    t = EVS[name].get(sid)
    return L.recent_marks(t, h, K) if t is not None else set()


def infusion(cls, sid, K, bridge):
    g = INF[cls].get(sid)
    return ints(L.infusion_intervals(g.t, g.drugrate, bridge), K) if g is not None else set()


def medint(cls, sid, K):
    g = MEDV[cls].get(sid)
    return ints(L.medication_intervals(g.t, g.t_stop), K) if g is not None else set()


# ---------------------------------------------------------------------------
# 固定输入与再灌注（第 3 节，规则 R1 / R2）
# ---------------------------------------------------------------------------
pt = pd.read_csv(E / "patient.csv.gz").set_index("patientunitstayid")
REPERF_TRT = set(t5.term[t5["class"] == "再灌注"])
OTHER = set(trt.sid[trt.cls.fillna("").str.startswith("其他适应证")])
LYS_INF = set(inf5.term[inf5["class"].str.startswith("溶栓")])
fx = []
for sid in SEGS:
    st = L.map_subtype(coh.loc[sid, "stroke_subtype"])
    a = trt[(trt.sid == sid) & trt.treatmentstring.isin(REPERF_TRT)] if st == "AIS" else trt.iloc[0:0]
    te = pd.DataFrame({"t_h": a.t, "cls": np.where(a.treatmentstring.str.endswith("mechanical thrombolysis"), "再灌注_R2", "再灌注")})
    b = inf[(inf.sid == sid) & inf.drugname.isin(LYS_INF)] if st == "AIS" else inf.iloc[0:0]
    rp = L.reperfusion(st, te, pd.DataFrame({"t_h": b.t, "term": b.drugname}), sid in OTHER)
    fx.append({"sid": sid, "subtype": st, "age10": L.map_age10(pt.loc[sid, "age"]),
               "entry": L.map_entry(pt.loc[sid, "unitadmitsource"]), **rp})
fx = pd.DataFrame(fx).set_index("sid")
fx.to_pickle(WORKD / "fixed_inputs.pkl")
log("固定输入完成")

# ---------------------------------------------------------------------------
# 逐小时
# ---------------------------------------------------------------------------
out = []
for n, sid in enumerate(SEGS):
    K = KMAX[sid]
    ks = np.arange(K + 1)
    rv_ = RV.get(sid)
    vent_int = L.active_marks(rv_.s, rv_.e, K) if rv_ is not None else set()
    R_base = vent_int | recent("chart_resp", sid, K) | recent("airway_ett", sid, K) | recent("dev_resp", sid, K)
    R = R_base | recent("trt_resp", sid, K)
    R_S9 = R_base | recent("trt_resp", sid, K, 12)
    chart_s13 = recent("chart_niv", sid, K) | (recent("chart_timing", sid, K) if sid in S13_OK else set())
    R_S13 = vent_int | chart_s13 | recent("airway_ett", sid, K) | recent("dev_resp", sid, K) | recent("trt_resp", sid, K)
    # 第二部分 U1a：逐分钟处理（补充方案 v1.0 第 2.1 节）
    E_ = np.array([], dtype=np.int64)
    bm, im, pm, rm = UBND.get(sid, E_), UINV.get(sid, E_), UPAR.get(sid, E_), URR.get(sid, E_)
    conf = np.isin(im, bm)
    vim = im[~conf]
    nxt = lambda m_: bm[np.searchsorted(bm, m_, side="right")] if np.searchsorted(bm, m_, side="right") < len(bm) else np.inf  # noqa: E731
    p_s = vim / 60.0
    p_e = np.array([min(x / 60.0 + 6, nxt(x) / 60.0) for x in vim])
    period = L.active_marks(p_s, p_e, K) if len(vim) else set()
    q = {"sid": sid, "param_total": len(pm), "rr_total": len(rm), "conflict_records": int(conf.sum()),
         "conflict_hours": len(set(np.ceil(im[conf] / 60.0).astype(int).tolist())), "boundary_records": len(bm),
         "niv_stay": sid in S13_NIV, "param_counted": 0, "param_no_inv": 0, "param_crossed": 0, "param_conflict": 0,
         "param_niv": 0, "rr_counted": 0}
    cs, ce = [], []
    cmin = set(im[conf].tolist())
    for m_ in pm:
        if sid in S13_NIV:
            q["param_niv"] += 1
            continue
        if m_ in cmin:
            q["param_conflict"] += 1
            continue
        i = np.searchsorted(vim, m_, side="right") - 1
        if i < 0 or m_ - vim[i] > 12 * 60:
            q["param_no_inv"] += 1
            continue
        if ((bm > vim[i]) & (bm <= m_)).any():
            q["param_crossed"] += 1
            continue
        q["param_counted"] += 1
        cs.append(m_ / 60.0)
        ce.append(min(m_ / 60.0 + 6, nxt(m_) / 60.0))
    param_marks_12 = L.active_marks(cs, ce, K) if cs else set()       # v1.0 规则（敏感性分析 U1a-12h）

    def rr_from(have, tag):
        out_ = set()
        for m_ in rm:
            k_ = int(np.ceil(m_ / 60.0))
            if sid in S13_NIV or m_ in cmin or not (0 <= k_ <= K) or k_ not in have:
                continue
            q[f"rr_counted{tag}"] = q.get(f"rr_counted{tag}", 0) + 1
            out_.add(k_)
        q[f"rr_added_hours{tag}"] = len(out_ - have)
        return out_

    have12 = period | param_marks_12
    rr12 = rr_from(have12, "_12h")
    base_R = vent_int | recent("chart_niv", sid, K) | recent("airway_ett", sid, K) | recent("dev_resp", sid, K) | recent("trt_resp", sid, K)
    R_U1a_12h = base_R | param_marks_12 | rr12
    # v1.1 规则：连续时间段（补充方案 v1.1 第 2.1 节第 1 项）
    for k2 in ["v11_counted", "v11_no_episode", "v11_gap24", "v11_crossed", "v11_conflict", "v11_niv", "v11_episodes"]:
        q[k2] = 0
    evs = sorted([(int(x), 0, "B") for x in bm] + [(int(x), 1, "I") for x in vim] + [(int(x), 2, "P") for x in pm])
    active, last = False, None
    cs2, ce2 = [], []
    for m_, _, typ in evs:
        if typ == "B":
            active = False
        elif typ == "I":
            if not active:
                q["v11_episodes"] += 1
            active, last = True, m_
        else:
            if sid in S13_NIV:
                q["v11_niv"] += 1
            elif m_ in cmin:
                q["v11_conflict"] += 1
            elif not active:
                q["v11_crossed" if last is not None and ((bm > last) & (bm <= m_)).any() else "v11_no_episode"] += 1
            elif m_ - last > 24 * 60:
                q["v11_gap24"] += 1
                active = False
            else:
                q["v11_counted"] += 1
                last = m_
                cs2.append(m_ / 60.0)
                ce2.append(min(m_ / 60.0 + 6, nxt(m_) / 60.0))
    param_marks = L.active_marks(cs2, ce2, K) if cs2 else set()
    have = period | param_marks
    rr11 = rr_from(have, "")
    R_U1a = base_R | param_marks | rr11
    q["u1a_added_hours_vs_S13"] = len(R_U1a - R_S13)
    UQC.append(q)
    # 明确有创（语言分规则）：时刻 t 之前 6 小时内有有创记录，或通气区间进行中
    inv_t = np.sort(np.concatenate([EVS[k].get(sid, np.array([])) for k in ["trt_inv", "airway_ett", "dev_inv"]]))

    def invasive_at(t, inv_t=inv_t, rv_=rv_):
        i = np.searchsorted(inv_t, t, side="right") - 1
        if i >= 0 and t - inv_t[i] < L.RECENT_H:
            return True
        return rv_ is not None and bool(((rv_.s <= t) & (t < rv_.e)).any())

    g = GCS.get(sid)
    if g is not None:
        gg = g.rename(columns={"t": "t_h", "nursingchartcelltypevalname": "name", "nursingchartvalue": "value"})
        rec = L.gcs_records(gg[gg.name.isin(["Eyes", "Motor", "Verbal"])], invasive_at)
        rec5 = L.gcs_records(gg[gg.name.isin(["Eyes", "Motor", "Verbal"])], lambda t: False)
        tot_t = gg[(gg.name == "GCS Total") & pd.to_numeric(gg.value, errors="coerce").notna()].t_h.to_numpy()
    else:
        rec = rec5 = pd.DataFrame(columns=["t_h", "em", "tot"])
        tot_t = np.array([])
    N_unk = L.gcs_unknown_marks(rec.t_h, K)
    N_unk_S4 = L.gcs_unknown_marks(np.concatenate([rec.t_h.to_numpy(float), tot_t]), K)
    _all = np.concatenate([rec.t_h.to_numpy(float), tot_t])
    N_unk_U1 = L.gcs_unknown_marks(_all, K, valid_h=8)            # 第二部分 U1：8 小时，只有总分的记录计为“有记录”
    N_unk_G12 = L.gcs_unknown_marks(_all, K, valid_h=12)          # 敏感性分析 U1-GCS12
    N_unk_8n = L.gcs_unknown_marks(rec.t_h.to_numpy(float), K, valid_h=8)    # 质控：8 小时、不计只有总分
    N_unk_12n = L.gcs_unknown_marks(rec.t_h.to_numpy(float), K, valid_h=12)  # 质控：12 小时、不计只有总分
    N_drop = L.recent_marks(L.confirmed_drops(rec), L.RECENT_H, K)
    N_drop_S5 = L.recent_marks(L.confirmed_drops(rec5), L.RECENT_H, K)
    l_ = LAB.get(sid)
    M_lab = L.lab_critical_marks(l_.rename(columns={"t": "t_h"})[["t_h", "labname", "v"]], K) if l_ is not None else set()
    evt_base = recent("inf_evt", sid, K) | recent("io_evt", sid, K) | recent("med_man", sid, K)
    trt_evt = lambda h: recent("trt_hyp", sid, K, h) | recent("trt_man", sid, K, h) | recent("trt_tf", sid, K, h)  # noqa: E731
    row = {
        "R": R, "R_S9": R_S9, "R_S10": R_base, "R_S13": R_S13, "R_U1a": R_U1a, "R_U1a_12h": R_U1a_12h,
        "N_unk_U1": N_unk_U1, "N_unk_G12": N_unk_G12, "N_unk_8n": N_unk_8n, "N_unk_12n": N_unk_12n,
        "C": infusion("vaso", sid, K, 6) | medint("vaso", sid, K), "C_S6": infusion("vaso", sid, K, 12) | medint("vaso", sid, K),
        "CBP": infusion("降压药泵入", sid, K, 6), "CBP_S6": infusion("降压药泵入", sid, K, 12),
        "N_unk": N_unk, "N_unk_S4": N_unk_S4, "N_drop": N_drop, "N_drop_S5": N_drop_S5,
        "N_sed": infusion("sed", sid, K, 6) | medint("sed", sid, K), "N_sed_S6": infusion("sed", sid, K, 12) | medint("sed", sid, K),
        "N_rass": recent("rass3", sid, K), "N_seiz": set(),
        "M_lab": M_lab,
        "M_evt": evt_base | trt_evt(6), "M_evt_S8": evt_base | trt_evt(6) | recent("inf_evt_S8", sid, K),
        "M_evt_S9": evt_base | trt_evt(12), "M_evt_S10": evt_base,
        "M_ins": infusion("胰岛素泵入", sid, K, 6) | recent("trt_ins", sid, K),
        "M_ins_S6": infusion("胰岛素泵入", sid, K, 12) | recent("trt_ins", sid, K),
        "M_ins_S9": infusion("胰岛素泵入", sid, K, 6) | recent("trt_ins", sid, K, 12),
        "M_ins_S10": infusion("胰岛素泵入", sid, K, 6),
        "P": L.reperf_unmet_marks(fx.loc[sid, "grade"], K),
        "P_S11": L.reperf_unmet_marks(fx.loc[sid, "grade_S11"], K),
        "P_S12": L.reperf_unmet_marks(fx.loc[sid, "grade_S12"], K),
    }
    d = pd.DataFrame({"sid": sid, "k": ks})
    for c, s in row.items():
        d[c] = np.isin(ks, list(s)) if s else False
    out.append(d)
    if n % 1000 == 0:
        log(f"  {n:,} / {len(SEGS):,}")
H = pd.concat(out, ignore_index=True)
H.to_pickle(WORKD / "hourly_components.pkl")
pd.DataFrame(UQC).to_pickle(WORKD / "part2_u1a_counts.pkl")   # 第二部分质控：逐段计数（只有计数）
cov = pd.DataFrame({"component": [c for c in H.columns if c not in ("sid", "k")]})
cov["pct_hours_unmet"] = [round(100 * H[c].mean(), 1) for c in cov.component]
cov["pct_stays_any"] = [round(100 * H.groupby("sid")[c].max().mean(), 1) for c in cov.component]
cov.to_csv(OUTD / "13_覆盖.csv", index=False, encoding="utf-8-sig")
log(f"完成：{len(H):,} 个小时，{H.sid.nunique():,} 段")
print(cov.to_string())
