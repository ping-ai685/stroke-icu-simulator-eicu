"""
第五篇 · eICU → 冻结模拟器输入的提取规则（函数库）

逐条实现《eICU到冻结模型输入映射表 v0.3》（Paper5_卒中ICU模拟器eICU外部验证/02_映射表/）。
每个函数只做一件事，输入输出都是普通的 DataFrame / 数组，便于用人为构造的小例子做单元测试
（tests/test_p5lib.py）。本文件不读取任何数据，也不计算任何结局分布。

时间约定（与第四篇 MIMIC 实现相同）：
  - 所有时间换成"距 ICU 段时间零的小时数"（浮点）。
  - 整点网格 k = 0 … K，K = floor(min(T, 720))。
  - "此前 X 小时内有记录" = 记录时刻 t 满足 t ≤ k < t + X  →  k ∈ [ceil(t), ceil(t + X) − 1]
  - "进行中" = 区间 [s, e) 包含 k                          →  k ∈ [ceil(s), ceil(e) − 1]
  这两条与 09_icu_simulator/paper4_formal/01_build_hourly.py 中的 recent_event / active_interval 相同。
"""
import re

import numpy as np
import pandas as pd

MAXH = 720
LINK_GAP_MIN = 60                  # 1.2 节：下一段单元记录在 60 分钟内开始，视为延续
INFUSION_BRIDGE_H = 6              # 6.1 节：同类两条有效记录相隔 ≤ 6 小时连续
RECENT_H = 6                       # 记录后 6 小时
SEIZURE_H = 24                     # MIMIC 规则（eICU 不可观察，见 6.3）
GCS_VALID_H = 6
GCS_BASE_H = 12
GCS_DROP = 2
REPERF_PROXY_H = 24
REPERF_WINDOW = (-24.0, 72.0)      # B 级：首条记录在时间零前 24 小时至后 72 小时
R1_WINDOW = (-24.0, 24.0)          # 规则 R1：输注表阿替普酶首条记录在时间零前后 24 小时内
LABS = {"sodium": (125, 155), "potassium": (3.0, 6.0), "glucose": (54, 400), "pH": (7.25, 7.55),
        "lactate": (None, 4), "Hgb": (7, None), "platelets x 1000": (50, None)}
LOW_DOSE_PAT = r"flush|cathflo|catheter|clearance|dwell|lock|\b[12]\s?mg\b"
ENTRY_MAP = {"Emergency Department": "ED", "Chest Pain Center": "ED",
             "Operating Room": "OR", "Recovery Room": "OR", "PACU": "OR",
             "Floor": "ward", "Acute Care/Floor": "ward",
             "Step-Down Unit (SDU)": "prior_ICU", "Other ICU": "prior_ICU", "ICU": "prior_ICU"}
CENSOR_SDU = {"Step-Down Unit (SDU)"}
CENSOR_ICU = {"Other ICU", "ICU"}
SUBTYPE_MAP = {"AIS": "AIS", "ICH": "ICH", "SAH": "SAH", "ICH+SAH": "ICH"}


# ---------------------------------------------------------------------------
# 网格上的两种时间规则
# ---------------------------------------------------------------------------
def recent_marks(t, hours, K):
    """记录时刻 t（小时）之后 hours 小时内的整点：t ≤ k < t + hours，裁剪到 [0, K]。"""
    t = np.asarray(t, float)
    t = t[np.isfinite(t)]
    out = set()
    for x in t:
        lo, hi = max(int(np.ceil(x)), 0), min(int(np.ceil(x + hours)) - 1, K)
        out.update(range(lo, hi + 1))
    return out


def active_marks(s, e, K):
    """区间 [s, e) 包含的整点，裁剪到 [0, K]。"""
    out = set()
    for a, b in zip(np.asarray(s, float), np.asarray(e, float)):
        if not (np.isfinite(a) and np.isfinite(b)) or b <= a:
            continue
        lo, hi = max(int(np.ceil(a)), 0), min(int(np.ceil(b)) - 1, K)
        out.update(range(lo, hi + 1))
    return out


# ---------------------------------------------------------------------------
# 6.1 infusionDrug 的区间重建
# ---------------------------------------------------------------------------
def infusion_intervals(t, rate, bridge_h=INFUSION_BRIDGE_H):
    """一位病人、一类药物的输注区间 [(s, e), …]（小时）。

    有效记录 = 速率 > 0 或为空；速率 = 0 为停止。每条有效记录覆盖 [t, t+1)；同类两条有效记录相隔
    ≤ bridge_h 且中间没有停止记录，则连续覆盖；停止记录在其时刻结束覆盖。
    """
    d = pd.DataFrame({"t": np.asarray(t, float), "r": pd.to_numeric(pd.Series(rate), errors="coerce").values})
    d = d[np.isfinite(d.t)].sort_values("t", kind="mergesort")
    iv, cur, last_valid = [], None, None
    for x, r in zip(d.t, d.r):
        if r == 0:
            if cur is not None:
                cur[1] = min(cur[1], x) if x >= cur[0] else cur[1]
                if cur[1] > cur[0]:
                    iv.append(tuple(cur))
                cur, last_valid = None, None
            continue
        if cur is not None and last_valid is not None and x - last_valid <= bridge_h:
            cur[1] = max(cur[1], x + 1)
        else:
            if cur is not None:
                iv.append(tuple(cur))
            cur = [x, x + 1]
        last_valid = x
    if cur is not None:
        iv.append(tuple(cur))
    return iv


def medication_intervals(start, stop):
    """第二篇的医嘱区间规则：开始缺失记为 0；停止缺失或不晚于开始时只计开始时刻（覆盖 [s, s+1)）。"""
    out = []
    for s, e in zip(np.asarray(start, float), np.asarray(stop, float)):
        s = 0.0 if not np.isfinite(s) else s
        e = e if (np.isfinite(e) and e > s) else s + 1
        out.append((s, e))
    return out


# ---------------------------------------------------------------------------
# 1.2 ICU 段（串接单元记录）与第 5、7 节的结局 / 删失
# ---------------------------------------------------------------------------
def build_segments(pt, first_ids, sdu_is_exit=False):
    """pt：patient 表（全部单元记录）。first_ids：队列中的首个单元记录 id。

    返回每个 ICU 段一行：first_id、各段单元记录（列表）、每条记录相对时间零的入科 / 离开小时、inter、
    T（段结束小时）、end_type（died / exit / censor_sdu / censor_icu）、truncated、离开去向、t0_hosp_min。
    sdu_is_exit=True：敏感性分析 S1，离开去向为 SDU 即为离开 ICU，不再串接其后的记录。
    """
    p = pt.copy()
    p["adm"] = -p.hospitaladmitoffset.astype(float)
    p["dis"] = p.adm + p.unitdischargeoffset.astype(float)
    by_h = {h: g.sort_values("adm") for h, g in p.groupby("patienthealthsystemstayid")}
    rows = []
    for fid in first_ids:
        r0 = p.loc[p.patientunitstayid == fid].iloc[0]
        g = by_h[r0.patienthealthsystemstayid]
        chain = [r0]
        while True:
            last = chain[-1]
            if sdu_is_exit and last.unitdischargelocation in CENSOR_SDU:
                break
            # 入科时刻与上一段离开时刻相差 ≤ 60 分钟（两侧都算：eICU 中下一段常在上一段离开前几分钟就开始）
            nxt = g[(g.adm > last.adm) & ((g.adm - last.dis).abs() <= LINK_GAP_MIN) &
                    ~g.patientunitstayid.isin([c.patientunitstayid for c in chain])]
            if not len(nxt):
                break
            chain.append(nxt.iloc[0])
        z = r0.adm
        last = chain[-1]
        T = (last.dis - z) / 60
        loc = last.unitdischargelocation if isinstance(last.unitdischargelocation, str) else ""
        if last.unitdischargestatus == "Expired":
            end = "died"
        elif loc in CENSOR_SDU:
            end = "exit" if sdu_is_exit else "censor_sdu"
        elif loc in CENSOR_ICU:
            end = "censor_icu"
        else:
            end = "exit"
        rows.append({"first_id": fid, "unit_ids": [c.patientunitstayid for c in chain],
                     "unit_adm_h": [(c.adm - z) / 60 for c in chain], "unit_dis_h": [(c.dis - z) / 60 for c in chain],
                     "unit_inter": [c.unitstaytype == "stepdown/other" for c in chain],
                     "T": T, "end_type": end, "truncated": T > MAXH, "exit_location": loc,
                     "t0_hosp_min": z, "end_hosp_min": last.dis, "phss": r0.patienthealthsystemstayid})
    return pd.DataFrame(rows)


def unit_inter_by_hour(seg_row):
    """每个整点所在单元记录的 inter（0/1）。整点落在两段之间的空隙时沿用上一段。"""
    K = int(np.floor(min(seg_row["T"], MAXH)))
    adm = np.asarray(seg_row["unit_adm_h"])
    inter = np.asarray(seg_row["unit_inter"], bool)
    ks = np.arange(K + 1)
    idx = np.clip(np.searchsorted(adm, ks, side="right") - 1, 0, len(adm) - 1)
    return inter[idx].astype(int)


def c1_labels(seg_row, inter_h, died_row=None):
    """C1 训练标签（只用于逐模块评价）：0 留下 / 1 转到另一类单元 / 2 离开；ICU 内死亡所在行为 NaN。

    与 MIMIC 相同：K = ceil(T) − 1 的行为结局行；截断者没有结局行。离开去向为 SDU 且没有紧接记录者，
    结局行记为"转到另一类单元"，之后删失；Other ICU / ICU 者结局行记为"留下"，之后删失。
    """
    T, trunc = seg_row["T"], seg_row["truncated"]
    K = MAXH - 1 if trunc else int(np.ceil(T)) - 1
    y = np.zeros(K + 1)
    inter = np.asarray(inter_h)
    for k in range(min(K, len(inter) - 1)):
        if inter[k] != inter[k + 1]:
            y[k] = 1
    if not trunc:
        e = seg_row["end_type"]
        y[K] = {"exit": 2, "censor_sdu": 1, "censor_icu": 0, "died": np.nan}[e]
    return y


# ---------------------------------------------------------------------------
# 第 3 节 固定输入
# ---------------------------------------------------------------------------
def map_entry(src):
    return ENTRY_MAP.get(src, "direct") if isinstance(src, str) else "direct"


def map_age10(age):
    a = 90.0 if str(age).strip() == "> 89" else pd.to_numeric(age, errors="coerce")
    return min(float(a), 90.0) / 10


def map_subtype(s):
    """返回 AIS / ICH / SAH；不明者返回 None（排除）。"""
    return SUBTYPE_MAP.get(s)


def reperfusion(subtype, trt_events, inf_events, other_indication):
    """第 3 节与规则 R1、R2。

    trt_events：DataFrame[t_h, cls]，cls ∈ {"再灌注", "再灌注_R2"}（R2 = mechanical thrombolysis）
    inf_events：DataFrame[t_h, term]，冻结词典中"溶栓（有条件）"类的输注记录
    other_indication：该住院是否有"其他适应证溶栓"类 treatment 记录
    返回 dict：reperf、grade（B / C / ""）、first_h、sources；以及 S11、S12 下的 reperf。
    """
    def first_of(tr, inf):
        ts = list(tr.t_h) + list(inf.t_h)
        return min(ts) if ts else None

    if subtype != "AIS":
        return {"reperf": False, "grade": "", "first_h": None, "reperf_S11": False, "reperf_S12": False,
                "grade_S11": "", "grade_S12": ""}
    tr = trt_events
    inf = inf_events[~inf_events.term.str.contains(LOW_DOSE_PAT, case=False, regex=True)] if len(inf_events) else inf_events
    inf_ok = (not other_indication) and len(inf) and R1_WINDOW[0] <= inf.t_h.min() <= R1_WINDOW[1]
    inf_use = inf if inf_ok else inf.iloc[0:0]

    def result(tr_, inf_):
        f = first_of(tr_, inf_)
        if f is None:
            return False, ""
        return True, ("B" if REPERF_WINDOW[0] <= f <= REPERF_WINDOW[1] else "C")

    main = result(tr, inf_use)
    s11 = result(tr, inf.iloc[0:0])
    s12 = result(tr[tr.cls != "再灌注_R2"], inf_use)
    return {"reperf": main[0], "grade": main[1], "first_h": first_of(tr, inf_use),
            "reperf_S11": s11[0], "grade_S11": s11[1], "reperf_S12": s12[0], "grade_S12": s12[1]}


def reperf_unmet_marks(grade, K):
    """再灌注后监护期：B 级第 0–23 行未满足；C 级不加规则。"""
    return set(range(0, min(REPERF_PROXY_H - 1, K) + 1)) if grade == "B" else set()


# ---------------------------------------------------------------------------
# 6.3 意识：GCS
# ---------------------------------------------------------------------------
def gcs_records(g, invasive_marks_h):
    """g：DataFrame[t_h, name ∈ {Eyes, Motor, Verbal}, value]。同一时刻取最后一条；睁眼和运动都有才算一次记录。
    invasive_marks_h：此前 6 小时内有明确有创记录的时刻判断函数（返回 bool）。
    返回 DataFrame[t_h, em, tot]；语言分不可评估时 tot 为 NaN。"""
    g = g.copy()
    g["v"] = pd.to_numeric(g.value, errors="coerce")
    w = g.dropna(subset=["v"]).pivot_table(index="t_h", columns="name", values="v", aggfunc="last")
    for c in ["Eyes", "Motor", "Verbal"]:
        if c not in w:
            w[c] = np.nan
    w = w.dropna(subset=["Eyes", "Motor"]).sort_index()
    verbal = w.Verbal.where(~pd.Series([invasive_marks_h(t) for t in w.index], index=w.index, dtype=bool))
    out = pd.DataFrame({"t_h": w.index.values, "em": (w.Eyes + w.Motor).values, "tot": (w.Eyes + w.Motor + verbal).values})
    return out.reset_index(drop=True)


def confirmed_drops(rec, thr=GCS_DROP):
    """与 MIMIC confirmed_drops 相同：相对此前 12 小时内（≥ 2 次）的中位数下降 ≥ thr，6 小时内复测仍下降；
    返回确认时刻（复测时刻）列表。"""
    h, em, tot = rec.t_h.values, rec.em.values, rec.tot.values
    out = []
    for i in range(1, len(h) - 1):
        lo = np.searchsorted(h, h[i] - GCS_BASE_H, side="left")
        if i - lo < 2:
            continue
        base_tot, base_em = tot[lo:i], em[lo:i]
        use_tot = not np.isnan(tot[i]) and not np.isnan(tot[i + 1]) and not np.isnan(base_tot).any()
        cur, nxt, base = (tot[i], tot[i + 1], np.median(base_tot)) if use_tot else (em[i], em[i + 1], np.median(base_em))
        if cur <= base - thr and h[i + 1] - h[i] <= GCS_VALID_H and nxt <= base - thr:
            out.append(h[i + 1])
    return out


def gcs_unknown_marks(t_h, K, valid_h=GCS_VALID_H):
    """此前 valid_h 小时内没有 GCS 记录的整点（含从未记录）。记录时刻 ≤ k 才算。"""
    t = np.sort(np.asarray(t_h, float))
    out = set()
    for k in range(K + 1):
        i = np.searchsorted(t, k, side="right") - 1
        if i < 0 or k - t[i] > valid_h:
            out.add(k)
    return out


# ---------------------------------------------------------------------------
# 6.4 代谢：检验危急值的持续规则
# ---------------------------------------------------------------------------
def lab_critical_marks(lab, K):
    """lab：DataFrame[t_h, labname, v]。最近一次结果为危急值即未满足，直到出现正常结果；同一时刻取最异常者。"""
    out = set()
    for name, (lo, hi) in LABS.items():
        x = lab[lab.labname == name].copy()
        if not len(x):
            continue
        x["abn"] = False
        if lo is not None:
            x["abn"] |= x.v < lo
        if hi is not None:
            x["abn"] |= (x.v >= hi) if name == "lactate" else (x.v > hi)
        x = x.sort_values(["t_h", "abn"]).groupby("t_h", as_index=False).abn.last().sort_values("t_h")
        t, a = x.t_h.values, x.abn.values
        for k in range(K + 1):
            i = np.searchsorted(t, k, side="right") - 1
            if i >= 0 and a[i]:
                out.add(k)
    return out


# ---------------------------------------------------------------------------
# 6.6 由条件状态派生的输入；离开时的 exit_ready
# ---------------------------------------------------------------------------
def derive_readiness(met03):
    """met03：长度 K+1 的 bool 数组。返回 run_h、confirmed_now、ever_conf、h_since_conf、conf_cat。"""
    m = np.asarray(met03, bool)
    run = np.zeros(len(m), int)
    for k in range(1, len(m)):
        run[k] = run[k - 1] + 1 if m[k] == m[k - 1] else 0
    conf = m & (run >= 6)
    ever = np.maximum.accumulate(conf) if len(conf) else conf
    first = np.argmax(conf) if conf.any() else None
    hs = np.where(ever, np.arange(len(m)) - (first if first is not None else 0), np.nan)
    cat = np.full(len(m), "none", dtype=object)
    for i, v in enumerate(hs):
        if np.isfinite(v):
            cat[i] = "c0_6" if v < 6 else "c6_24" if v < 24 else "c24_72" if v < 72 else "c72p"
    return {"run_h": run, "confirmed_now": conf, "ever_conf": ever, "h_since_conf": hs, "conf_cat": cat}


def exit_ready(ever_last, met_last):
    return "ready" if (ever_last and met_last) else ("relapsed" if ever_last else "never")


# ---------------------------------------------------------------------------
# 第 8 节 离开 ICU 后
# ---------------------------------------------------------------------------
def post_icu(t0_min, hosp_dis_min, hosp_status, next_adm_min):
    """返回 dict：direct（P1a）、excluded（原因或 None）、y（长度 72 的 P1b 标签，0 都没有 1 再入 2 死亡 3 出院）。
    hosp_status 缺失 → 不进入 P1b；Δ < 0 → 排除；同一行多事件：死亡 > 再入 ICU > 出院。"""
    d_dis = (hosp_dis_min - t0_min) / 60
    direct = d_dis <= 1
    if direct:
        return {"direct": True, "excluded": None, "y": None}
    if not isinstance(hosp_status, str):
        return {"direct": False, "excluded": "出院状态缺失", "y": None}
    ev = []
    if next_adm_min is not None and np.isfinite(next_adm_min):
        ev.append(((next_adm_min - t0_min) / 60, "readmit"))
    if hosp_status == "Expired":
        ev.append((d_dis, "death"))
    else:
        ev.append((d_dis, "discharge"))
    if any(d < 0 for d, _ in ev):
        return {"direct": False, "excluded": "事件早于离开", "y": None}
    ev = [(d, n) for d, n in ev if d <= 72]
    y = np.zeros(72, int)
    if ev:
        dmin = min(d for d, _ in ev)
        pri = {"death": 0, "readmit": 1, "discharge": 2}
        name = sorted([n for d, n in ev if d == dmin], key=pri.get)[0]
        hE = max(0, int(np.ceil(dmin)) - 1)
        y = y[:hE + 1]
        y[hE] = {"readmit": 1, "death": 2, "discharge": 3}[name]
    return {"direct": False, "excluded": None, "y": y}


# ---------------------------------------------------------------------------
# 2.2 钟点偏移
# ---------------------------------------------------------------------------
CANDIDATES = {"Northeast": [-5], "Midwest": [-6, -5], "South": [-6, -5], "West": [-8, -7]}
UNKNOWN_CAND = [-6, -5, -7, -8]
MIN_LABS = 500


def hour_profile(utc_hours):
    h = np.asarray(utc_hours, int) % 24
    c = np.bincount(h, minlength=24).astype(float)
    return c / c.sum() if c.sum() else c


def choose_offset(utc_hours, region, ref_local):
    """ref_local：参照的当地钟点分布（长度 24）。返回 (偏移, 依据, L1 距离)。"""
    cand = CANDIDATES.get(region, UNKNOWN_CAND)
    if len(utc_hours) < MIN_LABS:
        return cand[0], "检验结果少于 500 条，用地区默认值", None
    p = hour_profile(utc_hours)
    best = None
    for o in cand:
        local = np.roll(p, o)          # 当地钟点 u' = (u + o) mod 24 → local[u'] = p[u' − o]
        dist = float(np.abs(local - ref_local).sum())
        if best is None or dist < best[2] - 1e-12:
            best = (o, "检验钟点对齐", dist)
    return best


def local_hour(admit_utc_hour_min, k, offset):
    """ICU 段第 k 个整点的当地钟点（0–23，整数）。admit_utc_hour_min：首个单元入科的 UTC 钟点（小时，可带小数）。"""
    return int(np.floor(admit_utc_hour_min + k + offset)) % 24


def clock_block(h):
    return h // 4


def after_hours(h):
    return h >= 19 or h < 7


# ---------------------------------------------------------------------------
# 冻结词典的使用
# ---------------------------------------------------------------------------
def check_unrecognised(observed, frozen_terms, candidate_pat):
    """eICU 中出现、像候选术语但不在冻结词典中的名称。有则报错（冻结词典的约定）。"""
    obs = {str(x) for x in observed if isinstance(x, str) and re.search(candidate_pat, x, flags=re.I)}
    new = sorted(obs - set(frozen_terms))
    if new:
        raise ValueError(f"冻结词典以外的新名称 {len(new)} 个，例如：{new[:5]}")
    return True
