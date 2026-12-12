"""
第五篇 · 第 4 步提取：组装与第四篇同格式的数据表（work_eicu/），供第四篇的引擎、模块和基线直接使用

与第四篇 simulator/21_build_training_v1.py 的定义逐条对应（模拟器方案 v1.0 第 2.1 节；映射表 v1.0 第 2、5、7、8 节）：
  - 逐小时表 v1_hourly.pkl：k = 0 … K，K = ⌈T⌉ − 1（截断者 719）；fstate 取最后一个已结束窗口的过滤态（k < 6 为 −1）；
    met03 = 六项条件全部满足；run_h、ever_conf、h_since_conf 用 p5lib.derive_readiness（与第四篇相同）；
    inter 为该整点所在单元记录的 stepdown/other；clock_block 为当地钟点 // 4（映射表 2.2 医院偏移）；
    y_death、y_dest（C1：0 留下 / 1 转单元 / 2 离开）、in_C1、y_met_next、in_D3
  - 周末：星期未知（映射表 2.3）。表中另存 day_index（距入科当地日零点的天数），评价时按 7 个起始星期展开；
    weekend 列先置 False，只是占位，不得直接使用
  - v1_d20.pkl、v1_d2.pkl：与第四篇相同的窗口规则（D2-0：第 6 个整点仍在 ICU 段；D2：完整窗口的转移）
  - v1_p1a.pkl、v1_p1b.pkl：存活离开 ICU 段且未截断者；P1a 直接离开医院、P1b 逐小时 4 类，用 p5lib.post_icu
  - v1_patients.pkl：每段一行，含人群标记（主分析 / 扩展）、医院、偏移、结束方式
另存：逐小时表中保留各转出条件组成部分及敏感性分析变体（映射表第 11 节），供敏感性分析组合使用。
输出（个体层面，仅本机）：work_eicu/*.pkl
"""
import os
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
VAR = os.environ.get("P5_VARIANT", "")                 # "S1"：敏感性分析 S1，输出到单独的文件夹
SUF = f"_{VAR}" if VAR else ""
WORKD, OUT = HERE / f"work{SUF}", HERE / f"work_eicu{SUF}"
OUT.mkdir(exist_ok=True)

seg = pd.read_pickle(WORKD / "segments.pkl").set_index("first_id")
fx = pd.read_pickle(WORKD / "fixed_inputs.pkl")
comp = pd.read_pickle(WORKD / "hourly_components.pkl")
W = pd.read_pickle(WORKD / "windows_fstate.pkl").rename(columns={"patientunitstayid": "stay_id"})
coh = pd.read_csv(P2 / "cohort/patient_level_cohort.csv").set_index("patientunitstayid")
pt = pd.read_csv(E / "patient.csv.gz").set_index("patientunitstayid")
offs = pd.read_csv(HERE / "prelock/固定名单_医院钟点偏移.csv", encoding="utf-8-sig").set_index("hospitalid").offset_h
prim_h = pd.read_csv(HERE / "prelock/固定名单_主分析医院.csv", encoding="utf-8-sig")
PRIM = set(prim_h.hospitalid[prim_h.primary_hospital])

# ---------------------------------------------------------------------------
# 病人表
# ---------------------------------------------------------------------------
P = pd.DataFrame(index=seg.index)
P.index.name = "stay_id"
P["hospitalid"] = coh.hospitalid.reindex(P.index)
P["subtype"] = fx.subtype
P["age_at_adm_capped"] = (fx.age10 * 10).round(1)
P["reperfusion"] = fx.reperf.astype(bool)
for c in ["grade", "reperf_S11", "reperf_S12", "grade_S11", "grade_S12"]:
    P[c] = fx[c]
P["entry"] = fx.entry
P["T"] = seg["T"]
P["trunc"] = seg.truncated
P["end_type"] = seg.end_type
P["died"] = seg.end_type.eq("died") & ~P.trunc
P["censored"] = seg.end_type.isin(["censor_sdu", "censor_icu"]) & ~P.trunc
P["K"] = np.where(P.trunc, L.MAXH - 1, np.ceil(P["T"]).astype(int) - 1)
P["exit_location"] = seg.exit_location
t24 = pd.to_datetime(pt.loc[P.index, "unitadmittime24"], format="%H:%M:%S", errors="coerce")
P["adm_utc_h"] = (t24.dt.hour + t24.dt.minute / 60 + t24.dt.second / 3600).values
P["offset_h"] = P.hospitalid.map(offs).astype(int)
P["adm_local_h"] = (P.adm_utc_h + P.offset_h) % 24
# 合成的入科时刻：当地钟点准确；日期取 2000-01-03（星期一），评价时再按起始星期平移
P["intime"] = pd.Timestamp("2000-01-03") + pd.to_timedelta(P.adm_local_h, unit="h")
P["split"] = P["int_split"] = "eicu"
P["primary"] = P.hospitalid.isin(PRIM) & P.subtype.notna()
P["extended"] = P.subtype.notna()

# ---------------------------------------------------------------------------
# 逐小时表
# ---------------------------------------------------------------------------
H = comp.rename(columns={"sid": "stay_id"}).merge(P[["K"]], left_on="stay_id", right_index=True)
H = H[H.k <= H.K].sort_values(["stay_id", "k"]).reset_index(drop=True)
N = H.N_unk | H.N_drop | H.N_sed | H.N_rass | H.N_seiz
M = H.M_lab | H.M_evt | H.M_ins
H["met03"] = ~(H.R | H.C | N | M | H.CBP | H.P)
parts = []
for sid, g in H.groupby("stay_id", sort=False):
    d = L.derive_readiness(g.met03.to_numpy())
    srow = seg.loc[sid]
    inter = L.unit_inter_by_hour(srow)[:len(g)]
    y = L.c1_labels(srow, L.unit_inter_by_hour(srow))
    parts.append(pd.DataFrame({"run_h": d["run_h"], "confirmed_now": d["confirmed_now"], "ever_conf": d["ever_conf"],
                               "h_since_conf": d["h_since_conf"], "inter": inter.astype(bool),
                               "y_c1": y[:len(g)]}, index=g.index))
H = H.join(pd.concat(parts))
H["win_avail"] = H.k // 6 - 1
H = H.merge(W.rename(columns={"window_idx": "win_avail"}), on=["stay_id", "win_avail"], how="left")
H["fstate"] = np.where(H.win_avail < 0, -1, H.fstate)
H = H.join(P[["subtype", "age_at_adm_capped", "reperfusion", "split", "int_split", "died", "trunc", "censored",
              "adm_local_h"]], on="stay_id")
lt = H.adm_local_h + H.k
H["clock_block"] = (np.floor(lt) % 24 // 4).astype(int)
H["day_index"] = (np.floor(lt) // 24).astype(int)
H["weekend"] = False                                           # 占位：评价时按 7 个起始星期展开
last = (H.k == H.K) & ~H.trunc
H["y_death"] = last & H.died
H["y_dest"] = np.where(H.y_death, 0, H.y_c1.fillna(0)).astype(int)
H["in_C1"] = ~H.y_death
H["y_met_next"] = H.groupby("stay_id").met03.shift(-1)
H["in_D3"] = H.k < H.K
H["unit_type"] = np.where(H.inter, "神经中间监护/过渡病房", "正规ICU")
H["careunit"] = ""
H["approx_year"] = 0
H = H.drop(columns=["y_c1", "win_avail", "adm_local_h"])
assert H.fstate.notna().all(), "有整点没有可用的过滤态"
H.to_pickle(OUT / "v1_hourly.pkl")

# ---------------------------------------------------------------------------
# D2-0 与 D2（与第四篇 21_build_training_v1.py 相同）
# ---------------------------------------------------------------------------
W = W.join(P[["T", "subtype", "age_at_adm_capped", "reperfusion", "split", "int_split"]], on="stay_id")
unit_at = H[["stay_id", "k", "inter"]]
d20 = W[(W.window_idx == 0) & (W["T"] > 6)].copy()
d20 = d20.merge(unit_at[unit_at.k == 0][["stay_id", "inter"]], on="stay_id", how="left")
d20 = d20.join(P[["entry"]], on="stay_id")
d20.to_pickle(OUT / "v1_d20.pkl")
W = W.sort_values(["stay_id", "window_idx"])
W["prev_state"] = W.groupby("stay_id").fstate.shift()
d2 = W[(W.window_idx >= 1) & (W["T"] > 6 * (W.window_idx + 1))].copy()
d2["k_eff"] = 6 * (d2.window_idx + 1)
d2 = d2[d2.k_eff <= d2.stay_id.map(P.K)]
d2 = d2.merge(unit_at.rename(columns={"k": "k_eff"}), on=["stay_id", "k_eff"], how="left")
d2.to_pickle(OUT / "v1_d2.pkl")

# ---------------------------------------------------------------------------
# 离开后（P1a、P1b）
# ---------------------------------------------------------------------------
first = pt.loc[P.index]
hosp_dis = (-first.hospitaladmitoffset + first.hospitaldischargeoffset).astype(float)
units_all = pt[pt.patienthealthsystemstayid.isin(set(seg.phss))][["patienthealthsystemstayid", "hospitaladmitoffset"]].copy()
units_all["adm"] = -units_all.hospitaladmitoffset
seg_units = {u for us in seg.unit_ids for u in us}
alive = P[(P.end_type == "exit") & ~P.trunc].copy()
lastrow = H.groupby("stay_id").tail(1).set_index("stay_id")
rows_a, rows_b, excl = [], [], {"出院状态缺失": 0, "事件早于离开": 0}
for sid, r in alive.iterrows():
    t0 = seg.loc[sid, "end_hosp_min"]
    nx = units_all[(units_all.patienthealthsystemstayid == seg.loc[sid, "phss"]) & (units_all.adm > t0)
                   & ~units_all.index.isin(seg_units)]
    nxt = float(nx.adm.min()) if len(nx) else None
    res = L.post_icu(t0, hosp_dis[sid], first.loc[sid, "hospitaldischargestatus"], nxt)
    lr = lastrow.loc[sid]
    exit_h = (r.adm_local_h + r["T"]) % 24
    base = {"stay_id": sid, "exit_fstate": int(lr.fstate),
            "exit_ready": L.exit_ready(bool(lr.ever_conf), bool(lr.met03)), "exit_inter": bool(lr.inter),
            "after_hours": L.after_hours(int(np.floor(exit_h))), "log_los": float(np.log(max(r["T"], 1))),
            "subtype": r.subtype, "age_at_adm_capped": r.age_at_adm_capped, "reperfusion": r.reperfusion,
            "split": "eicu", "int_split": "eicu"}
    rows_a.append({**base, "direct_leave": res["direct"], "entry": r.entry, "T": r["T"]})
    if res["excluded"]:
        excl[res["excluded"]] += 1
    elif not res["direct"]:
        for h, y in enumerate(res["y"]):
            rows_b.append({**base, "h": h, "y_post": int(y)})
A = pd.DataFrame(rows_a).set_index("stay_id")
A = A.join(P[["K", "died", "trunc", "grade", "intime"]])          # 与第四篇 P1a 表同列（模型不使用这些列）
A.to_pickle(OUT / "v1_p1a.pkl")
PB = pd.DataFrame(rows_b)
PB.to_pickle(OUT / "v1_p1b.pkl")
P.to_pickle(OUT / "v1_patients.pkl")
pd.Series(excl).to_csv(OUT / "p1b_excluded.csv")
print("完成：", len(P), "段；逐小时", len(H), "；D2-0", len(d20), "；D2", len(d2), "；P1a", len(A), "；P1b 行", len(PB),
      "；P1b 排除", excl)
