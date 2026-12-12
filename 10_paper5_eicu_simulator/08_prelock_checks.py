"""
第五篇 · 映射表锁定前的检查与固定名单（映射表 v0.3 第 10 节；附录 B 第 3 步）

只做第 10 节允许的事，不计算任何结局，也不计算病情状态或转出条件状态的分布：
  1. ICU 段串接：串接的单元记录数、各 unitstaytype 的数量
  2. 钟点偏移：每家医院按 2.2 节规则选定的偏移（医院偏移表，锁定时固定）
  3. 固定输入（年龄、卒中类型、再灌注、入科来源、起始单元类型）与 MIMIC 建模集的比较
  4. 冻结词典各类的匹配记录数，以及冻结词典以外的新名称（应为 0）
  5. 6.1 区间重建：每类药物重建出的单次输注时长中位数
另写出三份固定名单：医院偏移表、主分析医院名单、人群流程（排除人数）。
注意：段的结束方式（离开 / 死亡 / 删失）属于结局，这里只用来串接，不汇总、不输出。

输出：prelock/（汇总表与固定名单，只含计数、比例和医院编号）
"""
import re
import sys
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
FD5 = HERE / "frozen_dictionary_p5_v1.1"
OUT = HERE / "prelock"
OUT.mkdir(exist_ok=True)
CH = 5_000_000

coh = pd.read_csv(P2 / "cohort/patient_level_cohort.csv")
elig = pd.read_csv(P2 / "cohort/hospital_eligibility_frozen.csv")
EH = set(elig.loc[elig.eligible == 1, "hospitalid"])
IDS = set(coh.patientunitstayid)
pt = pd.read_csv(E / "patient.csv.gz")
hos = pd.read_csv(E / "hospital.csv.gz").set_index("hospitalid")
REP = []


def rep(item, value, note=""):
    REP.append({"item": item, "value": value, "note": note})


# ---------------------------------------------------------------------------
# 1. ICU 段串接
# ---------------------------------------------------------------------------
sub = pt[pt.patienthealthsystemstayid.isin(set(coh.patienthealthsystemstayid))]
seg = L.build_segments(sub, list(coh.patientunitstayid))
n_units = seg.unit_ids.map(len)
rep("ICU 段数", len(seg))
for n, c in n_units.value_counts().sort_index().items():
    rep("每段包含的单元记录数", f"{n} 条：{c} 段")
linked = [u for ids in seg.unit_ids for u in ids[1:]]
for t, c in pt.set_index("patientunitstayid").loc[linked, "unitstaytype"].value_counts().items():
    rep("被串接的后续记录的 unitstaytype", f"{t}：{c}")
rep("首个记录即为 stepdown/other（起始 inter = 1）", int(seg.unit_inter.map(lambda x: x[0]).sum()))
seg[["first_id", "unit_ids", "unit_adm_h", "unit_dis_h", "unit_inter", "t0_hosp_min", "phss"]].to_pickle(
    HERE / "work_segments.pkl")      # 个体层面，仅本机；不含结束方式

# ---------------------------------------------------------------------------
# 2. 钟点偏移
# ---------------------------------------------------------------------------
c = pt[pt.patientunitstayid.isin(IDS)].set_index("patientunitstayid")
# 2.2 节（v0.4 修订）：钟点偏移用本院在 eICU 中的全部单元住院（不限卒中队列），检验时刻是与结局无关的流程标记
H_COH = set(c.hospitalid)
allp = pt[pt.hospitalid.isin(H_COH)].set_index("patientunitstayid")
t24 = pd.to_datetime(allp.unitadmittime24, format="%H:%M:%S", errors="coerce")
adm_utc_h = t24.dt.hour + t24.dt.minute / 60
end_min = allp.unitdischargeoffset
ALL_IDS = set(allp.index)
acc = []
for ch in pd.read_csv(E / "lab.csv.gz", usecols=["patientunitstayid", "labresultoffset", "labname", "labresult"],
                      chunksize=CH):
    ch = ch[ch.patientunitstayid.isin(ALL_IDS) & ch.labname.isin(["sodium", "potassium", "glucose", "Hgb",
                                                              "platelets x 1000"])]
    ch = ch[pd.to_numeric(ch.labresult, errors="coerce").notna()]
    acc.append(ch[["patientunitstayid", "labresultoffset"]])
lab = pd.concat(acc)
lab = lab[(lab.labresultoffset >= 0) & (lab.labresultoffset <= lab.patientunitstayid.map(end_min))]
lab["utc_h"] = np.floor(lab.patientunitstayid.map(adm_utc_h) + lab.labresultoffset / 60).astype(int) % 24
lab["hospitalid"] = lab.patientunitstayid.map(allp.hospitalid)
region = lambda h: hos.region.get(h) if isinstance(hos.region.get(h), str) else "未知"  # noqa: E731
ne = lab[lab.hospitalid.map(region) == "Northeast"]
ref_local = np.roll(L.hour_profile(ne.utc_h), -5)
rows = []
for h in sorted(c.hospitalid.unique()):
    x = lab.loc[lab.hospitalid == h, "utc_h"].values
    o, why, dist = L.choose_offset(x, region(h), ref_local)
    rows.append({"hospitalid": h, "region": region(h), "n_lab_results": len(x), "offset_h": o, "basis": why,
                 "l1_distance": None if dist is None else round(dist, 3),
                 "candidates": ",".join(map(str, L.CANDIDATES.get(region(h), L.UNKNOWN_CAND)))})
off = pd.DataFrame(rows)
off.to_csv(OUT / "固定名单_医院钟点偏移.csv", index=False, encoding="utf-8-sig")
for (r, o), n in off.groupby(["region", "offset_h"]).size().items():
    rep("钟点偏移（医院数）", f"{r} {o}：{n}")
rep("用地区默认值的医院（检验 < 500 条）", int((off.basis != "检验钟点对齐").sum()))
pd.DataFrame({"local_hour": range(24), "ref_northeast_pct": np.round(100 * ref_local, 2)}).to_csv(
    OUT / "钟点参照分布_东北部.csv", index=False, encoding="utf-8-sig")

# ---------------------------------------------------------------------------
# 人群与主分析医院名单（1.3 节）
# ---------------------------------------------------------------------------
inf_stays = set()
for ch in pd.read_csv(E / "infusionDrug.csv.gz", usecols=["patientunitstayid"], chunksize=CH):
    inf_stays |= set(ch.patientunitstayid[ch.patientunitstayid.isin(IDS)])
hstat = coh.assign(inf=coh.patientunitstayid.isin(inf_stays)).groupby("hospitalid").agg(
    n=("inf", "size"), inf_share=("inf", "mean")).reset_index()
hstat["gcs_eligible"] = hstat.hospitalid.isin(EH)
hstat["uses_infusionDrug"] = hstat.inf_share >= 0.10
hstat["primary_hospital"] = hstat.gcs_eligible & hstat.uses_infusionDrug
hstat.round(3).to_csv(OUT / "固定名单_主分析医院.csv", index=False, encoding="utf-8-sig")
known = coh.stroke_subtype.map(L.map_subtype).notna()
prim = coh.hospitalid.isin(set(hstat.hospitalid[hstat.primary_hospital]))
flow = [("第二篇冻结队列", len(coh), coh.hospitalid.nunique()),
        ("排除卒中类型不明", int((~known).sum()), None),
        ("扩展人群：类型明确", int(known.sum()), coh.hospitalid[known].nunique()),
        ("GCS 合格医院中类型明确", int((known & coh.hospitalid.isin(EH)).sum()), coh.hospitalid[known & coh.hospitalid.isin(EH)].nunique()),
        ("主分析人群：GCS 合格且在用 infusionDrug，类型明确", int((known & prim).sum()), coh.hospitalid[known & prim].nunique())]
pd.DataFrame(flow, columns=["step", "stays", "hospitals"]).to_csv(OUT / "固定名单_人群流程.csv", index=False,
                                                                  encoding="utf-8-sig")
for s, n, h in flow:
    rep("人群", f"{s}：{n}" + (f" 人 / {h} 家" if h else " 人"))

# ---------------------------------------------------------------------------
# 3. 固定输入与 MIMIC 建模集的比较
# ---------------------------------------------------------------------------
d5 = {k: pd.read_csv(FD5 / f, encoding="utf-8-sig", keep_default_na=False) for k, f in
      [("drugs", "terms_drugs.csv"), ("trt", "terms_treatment.csv"), ("resp", "terms_resp_devices.csv"),
       ("io", "terms_intake_output.csv")]}
REPERF_TRT = set(d5["trt"].term[d5["trt"]["class"] == "再灌注"])
OTHER_TRT = set(d5["trt"].term[d5["trt"]["class"].str.startswith("其他适应证")])
LYS_INF = set(d5["drugs"].term[d5["drugs"]["class"].str.startswith("溶栓")])
tr_acc = []
for ch in pd.read_csv(E / "treatment.csv.gz", usecols=["patientunitstayid", "treatmentoffset", "treatmentstring"],
                      chunksize=CH):
    ch = ch[ch.patientunitstayid.isin(IDS) & ch.treatmentstring.isin(REPERF_TRT | OTHER_TRT)]
    tr_acc.append(ch)
tr = pd.concat(tr_acc)
inf_lys = pd.read_csv(E / "infusionDrug.csv.gz", usecols=["patientunitstayid", "infusionoffset", "drugname"])
inf_lys = inf_lys[inf_lys.patientunitstayid.isin(IDS) & inf_lys.drugname.isin(LYS_INF)]
other = set(tr.patientunitstayid[tr.treatmentstring.isin(OTHER_TRT)])
fx = []
for _, r in coh.iterrows():
    sid = r.patientunitstayid
    st = L.map_subtype(r.stroke_subtype)
    if st is None:
        continue
    a = tr[(tr.patientunitstayid == sid) & tr.treatmentstring.isin(REPERF_TRT)] if st == "AIS" else tr.iloc[0:0]
    te = pd.DataFrame({"t_h": a.treatmentoffset / 60,
                       "cls": np.where(a.treatmentstring.str.endswith("mechanical thrombolysis"), "再灌注_R2", "再灌注")})
    b = inf_lys[inf_lys.patientunitstayid == sid] if st == "AIS" else inf_lys.iloc[0:0]
    ie = pd.DataFrame({"t_h": b.infusionoffset / 60, "term": b.drugname})
    rp = L.reperfusion(st, te, ie, sid in other)
    fx.append({"sid": sid, "primary": bool(prim[_]), "age10": L.map_age10(c.loc[sid, "age"]), "subtype": st,
               "entry": L.map_entry(c.loc[sid, "unitadmitsource"]),
               "inter0": c.loc[sid, "unitstaytype"] == "stepdown/other", **rp})
fx = pd.DataFrame(fx)
mi = pd.read_pickle(ROOT / "09_icu_simulator/simulator/work/v1_patients.pkl")
mi = mi[mi.split == "dev"]
INTER = {"Neuro Intermediate", "Neuro Stepdown"}
cmp = []


def add_cmp(name, e_all, e_prim, m):
    cmp.append({"variable": name, "eICU_extended": e_all, "eICU_primary": e_prim, "MIMIC_modelling_set": m})


add_cmp("人数", len(fx), int(fx.primary.sum()), len(mi))
add_cmp("年龄中位数", fx.age10.median() * 10, fx[fx.primary].age10.median() * 10, mi.age_at_adm_capped.median())
for s in ["AIS", "ICH", "SAH"]:
    add_cmp(f"卒中类型 {s} %", round(100 * (fx.subtype == s).mean(), 1), round(100 * (fx[fx.primary].subtype == s).mean(), 1),
            round(100 * (mi.subtype == s).mean(), 1))
for s in ["ED", "OR", "direct", "prior_ICU", "ward"]:
    add_cmp(f"入科来源 {s} %", round(100 * (fx.entry == s).mean(), 1), round(100 * (fx[fx.primary].entry == s).mean(), 1),
            round(100 * (mi.entry == s).mean(), 1))
ais_e, ais_p, ais_m = fx[fx.subtype == "AIS"], fx[(fx.subtype == "AIS") & fx.primary], mi[mi.subtype == "AIS"]
add_cmp("AIS 中再灌注 %", round(100 * ais_e.reperf.mean(), 1), round(100 * ais_p.reperf.mean(), 1),
        round(100 * ais_m.reperfusion.fillna(False).astype(bool).mean(), 1))
add_cmp("AIS 中再灌注 %（S11 不用输注表）", round(100 * ais_e.reperf_S11.mean(), 1), round(100 * ais_p.reperf_S11.mean(), 1), "")
add_cmp("AIS 中再灌注 %（S12 不计 mechanical thrombolysis）", round(100 * ais_e.reperf_S12.mean(), 1),
        round(100 * ais_p.reperf_S12.mean(), 1), "")
add_cmp("再灌注者中 B 级 %", round(100 * (ais_e[ais_e.reperf].grade == "B").mean(), 1),
        round(100 * (ais_p[ais_p.reperf].grade == "B").mean(), 1),
        round(100 * mi[mi.reperfusion.fillna(False).astype(bool)].grade.isin(["A", "B"]).mean(), 1))
add_cmp("起始单元为中间监护 / 过渡 %", round(100 * fx.inter0.mean(), 1), round(100 * fx[fx.primary].inter0.mean(), 1),
        round(100 * mi.first_careunit.isin(INTER).mean(), 1))
pd.DataFrame(cmp).to_csv(OUT / "固定输入_与MIMIC建模集比较.csv", index=False, encoding="utf-8-sig")

# ---------------------------------------------------------------------------
# 4. 冻结词典的匹配记录数与新名称；5. 输注时长
# ---------------------------------------------------------------------------
dr2 = pd.read_csv(FD2 / "terms_drugs.csv")
CLS_INF = {**{t: "升压药（第二篇）" for t in dr2.term[dr2["class"] == "vasoactive"]},
           **{t: "镇静药（第二篇）" for t in dr2.term[dr2["class"] == "sedative"]},
           **{t: k for t, k in zip(d5["drugs"].term, d5["drugs"]["class"]) if k not in ("不计",)}}
inf = pd.read_csv(E / "infusionDrug.csv.gz", usecols=["patientunitstayid", "infusionoffset", "drugname", "drugrate"],
                  low_memory=False)
inf = inf[inf.patientunitstayid.isin(IDS)]
inf["cls"] = inf.drugname.map(CLS_INF)
DUR = []
for k, g in inf.dropna(subset=["cls"]).groupby("cls"):
    durs = []
    for sid, x in g.groupby("patientunitstayid"):
        durs += [e - s for s, e in L.infusion_intervals(x.infusionoffset / 60, x.drugrate)]
    DUR.append({"class": k, "records": len(g), "stays": g.patientunitstayid.nunique(), "intervals": len(durs),
                "median_interval_h": round(float(np.median(durs)), 1) if durs else None,
                "p75_interval_h": round(float(np.percentile(durs, 75)), 1) if durs else None})
pd.DataFrame(DUR).to_csv(OUT / "输注区间重建_时长.csv", index=False, encoding="utf-8-sig")

CAND = r"nicardip|cardene|clevid|labetal|esmolol|nitropruss|insulin|mannitol|osmitrol|hypertonic|3 ?%|23\.4|" \
       r"prbc|transfus|alteplase|\btpa\b|tenecteplase|\bhts\b"
known_names = set(CLS_INF) | set(d5["drugs"].term)
new = sorted({n for n in inf.drugname.dropna().unique() if re.search(CAND, n, flags=re.I)} - known_names)
rep("infusionDrug 中冻结词典以外、像候选术语的新名称", len(new), "; ".join(new[:10]))
for k, n in inf.cls.value_counts().items():
    rep("infusionDrug 匹配记录数", f"{k}：{n}")

pd.DataFrame(REP).to_csv(OUT / "锁定前检查_汇总.csv", index=False, encoding="utf-8-sig")
print(pd.DataFrame(REP).to_string(max_colwidth=90))
print(pd.DataFrame(cmp).to_string())
print(pd.DataFrame(DUR).to_string())
