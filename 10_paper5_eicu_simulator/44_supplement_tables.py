"""
第五篇补充材料：由 results/ 中的汇总结果生成英文表格（Markdown）。只读汇总文件，不读病人行。
医院不写编号（S-a 中排除的医院写作"the hospital without usable GCS values"）。
输出：outputs/_generated_tables.md
每张表前有一行 <!-- S? --> 标记，供组装补充材料时引用。
"""
import ast
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
OUT = HERE / "outputs"
OUT.mkdir(parents=True, exist_ok=True)


def rd(name):
    return pd.read_csv(RES / name, encoding="utf-8-sig")


def f4(x):
    if x != 0 and abs(x) < 0.00005:
        return f"{x:+.5f}".replace("-", "−")
    return f"{x:+.4f}".replace("-", "−")


def p4(x):
    return f"{x:.4f}"


def ci(lo, hi):
    return f"{f4(lo)} to {f4(hi)}"


def verdict(lo, hi, a="first better", b="first worse"):
    if hi < 0:
        return a
    if lo > 0:
        return b
    return "No clear difference"


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


MOD = {"D1": "D1 ICU death", "D2-0": "D2-0 first condition state",
       "D2（当前状态 0）": "D2 from state 0", "D2（当前状态 1）": "D2 from state 1",
       "D2（当前状态 2）": "D2 from state 2", "D2（当前状态 3）": "D2 from state 3",
       "D3a 不满足→满足": "D3a readiness gained", "D3b 满足→不满足": "D3b readiness lost",
       "C1 去向": "C1 destination", "P1a 离开后去向": "P1a direct discharge", "P1b": "P1b post-exit outcomes",
       "GBM": "GBM (direct model)"}
CLS = {"D2-0": "state {}", "D2（当前状态 0）": "state {}", "D2（当前状态 1）": "state {}",
       "D2（当前状态 2）": "state {}", "D2（当前状态 3）": "state {}",
       "C1 去向": ["stay", "move to other unit type", "leave ICU"],
       "P1b": ["no event", "ICU readmission", "in-hospital death", "hospital discharge"]}
parts = []

# ---------------------------------------------------------------- S3
DESC = {
    "S1": "Step-down or other-unit exits counted as ICU exit; no chaining of later records",
    "S2p": "Clock offset +1 hour in all hospitals", "S2m": "Clock offset −1 hour in all hospitals",
    "S3wd": "All days treated as weekdays", "S3we": "All days treated as weekend days",
    "S4": "GCS entries with total score only counted as an assessment",
    "S5": "Verbal score used as recorded (not set to non-assessable under invasive ventilation)",
    "S6": "Bridging interval for interval records 12 hours",
    "S7": "All patients with specified subtype in the 39 GCS-eligible hospitals",
    "S8": "Incomplete or out-of-definition hypertonic saline names interpreted leniently",
    "S9": "Duration of treatment entries 12 hours instead of 6",
    "S10": "Readiness criteria without treatment entries",
    "S11": "Reperfusion without alteplase from the infusion table",
    "S12": "Reperfusion without mechanical thrombolysis entries",
    "S13": "Ventilator-setting labels counted only in stays with definite invasive ventilation and no non-invasive record (added after locking, before outcomes were seen)",
}
ss = rd("sensitivity_summary.csv").set_index("variant")
q = rd("q2_q3_summary.csv")
pr = q[(q.window_h == 24) & q.analysis.str.startswith("主")].iloc[0]
rows = [["Primary analysis", "As locked", f"{int(pr.n):,}", p4(pr.brier_A), p4(pr.brier_GBM),
         f"{f4(pr['diff'])} ({ci(pr.ci_lo, pr.ci_hi)})", "No clear difference",
         f"{pr.exit_bias_A:.3f} / {pr.exit_bias_GBM:.3f}".replace("-", "−")]]
for v in ["S1", "S2p", "S2m", "S3wd", "S3we", "S4", "S5", "S6", "S7", "S8", "S9", "S10", "S11", "S12", "S13"]:
    r = ss.loc[v]
    lab = {"S2p": "S2 (+1 h)", "S2m": "S2 (−1 h)", "S3wd": "S3 (weekdays)", "S3we": "S3 (weekends)"}.get(v, v)
    rows.append([lab, DESC[v], f"{int(r.n):,}", p4(r.brier_A), p4(r.brier_GBM), f"{f4(r['diff'])} ({ci(r.ci_lo, r.ci_hi)})",
                 verdict(r.ci_lo, r.ci_hi, "Simulator better", "Simulator worse"),
                 f"{r.bias_A:.3f} / {r.bias_GBM:.3f}".replace("-", "−")])
for _, r in q[q.window_h == 24].iterrows():
    if r.analysis.startswith("主分析"):
        continue
    lab, desc = ("Q2", "Censored patient-landmarks included with inverse probability of censoring weights") \
        if r.analysis.startswith("Q2") else ("Q3", "First ICU unit a neuro ICU (1,256 patients, 9 hospitals)")
    rows.append([lab, desc, f"{int(r.n):,}", p4(r.brier_A), p4(r.brier_GBM), f"{f4(r['diff'])} ({ci(r.ci_lo, r.ci_hi)})",
                 verdict(r.ci_lo, r.ci_hi, "Simulator better", "Simulator worse"),
                 f"{r.exit_bias_A:.3f} / {r.exit_bias_GBM:.3f}".replace("-", "−")])
rows.append(["Q1", "Patient-level instead of hospital-level bootstrap (for comparison with the development study only)",
             "8,245", "0.1591", "0.1587", "+0.0003 (−0.0016 to +0.0022)", "No clear difference", "—"])
parts.append("<!-- S3 -->\n" + table(
    ["Analysis", "Change from the locked rules", "Patient-landmarks", "Brier, simulator", "Brier, GBM",
     "Simulator − GBM (95% CI)", "Conclusion", "Exit bias, simulator / GBM"], rows))
w = rd("q2_ipcw_weights.csv")
parts.append("<!-- S3b -->\n" + table(
    ["Horizon", "Brier, simulator (unweighted / IPCW)", "Brier, GBM (unweighted / IPCW)",
     "Simulator − GBM, unweighted (95% CI)", "Simulator − GBM, IPCW (95% CI)"],
    [[f"{h} h",
      f"{p4(q[(q.window_h == h) & q.analysis.str.startswith('主')].brier_A.iloc[0])} / {p4(q[(q.window_h == h) & q.analysis.str.startswith('Q2')].brier_A.iloc[0])}",
      f"{p4(q[(q.window_h == h) & q.analysis.str.startswith('主')].brier_GBM.iloc[0])} / {p4(q[(q.window_h == h) & q.analysis.str.startswith('Q2')].brier_GBM.iloc[0])}",
      *[f"{f4(r['diff'])} ({ci(r.ci_lo, r.ci_hi)})" for _, r in
        q[(q.window_h == h) & (q.analysis.str.startswith('主') | q.analysis.str.startswith('Q2'))].iterrows()]]
     for h in (24, 48, 72)]))

# ---------------------------------------------------------------- S4
m = rd("secondary_modules.csv")
rows = []
for _, r in m.iterrows():
    c = CLS.get(r.module)
    cl = "—" if c is None else (c.format(int(r["class"])) if isinstance(c, str) else c[int(r["class"])])
    if r.module in ("D1", "D3a 不满足→满足", "D3b 满足→不满足", "P1a 离开后去向"):
        cl = "event"
    rows.append([MOD[r.module], r.algorithm, cl, f"{int(r.rows):,}", f"{r.observed:.4f}", f"{r.predicted:.4f}",
                 f"{r.cal_intercept:.2f}".replace("-", "−"), f"{r.cal_slope:.2f}", f"{r.C:.3f}"])
parts.append("<!-- S4 -->\n" + table(
    ["Module", "Algorithm", "Outcome class", "Rows at risk", "Observed", "Predicted (mean)", "Calibration intercept",
     "Calibration slope", "C statistic"], rows))

# ---------------------------------------------------------------- S8
b = rd("posthoc_readiness_blockers.csv")
CRIT = ["Respiratory support", "Neurological (any)", "  GCS not recorded >6 h", "  Confirmed GCS decline",
        "  Continuous sedation", "Metabolic", "Vasopressor", "IV antihypertensive", "Within 24 h of reperfusion",
        "All six met"]
GR = ["eICU primary", "eICU primary, S13 coding", "MIMIC development ≤2016", "MIMIC 2017–2019"]
u = b[b.part.str.startswith("1 ")]
rows = []
for c in CRIT:
    lab = c.strip() if not c.startswith("  ") else "– " + c.strip()
    rows.append([lab] + [f"{u[(u.group == g) & (u.criterion == c)].value.iloc[0]:.1f}" for g in GR])
hr = b[b.part.str.startswith("0 ")]
rows.append(["ICU hours, n"] + [f"{int(hr[hr.group == g].value.iloc[0]):,}" for g in GR])
parts.append("<!-- S8a -->\n" + table(["Criterion not met (% of ICU hours)", "eICU (Part 1 rules)", "eICU (S13 rule)",
                                       "MIMIC-IV ≤2016 (development)", "MIMIC-IV 2017–2019"], rows))
s2 = b[b.part.str.startswith("2 ")]
SOLE = ["Respiratory support", "Neurological (any)", "Metabolic", "Vasopressor", "IV antihypertensive",
        "Within 24 h of reperfusion", "Hours with exactly one unmet (% of all)"]
rows = [[c] + [f"{s2[(s2.group == g) & (s2.criterion == c)].value.iloc[0]:.1f}" for g in GR] for c in SOLE]
parts.append("<!-- S8b -->\n" + table(["Sole unmet criterion (% of hours with exactly one unmet)", "eICU (Part 1 rules)",
                                       "eICU (S13 rule)", "MIMIC-IV ≤2016", "MIMIC-IV 2017–2019"], rows))
s3 = b[b.part.str.startswith("3 ")]
rows = [[r.criterion.replace("unmet", "support flagged").replace("Respiratory support flagged, S13 coding",
                                                                 "Respiratory support flagged (S13 rule)"),
         f"{r.value:.1f}", f"{r.q1:.1f} to {r.q3:.1f}", f"{r['min']:.1f} to {r['max']:.1f}"] for _, r in s3.iterrows()]
parts.append("<!-- S8c -->\n" + table(["Measure (% of ICU hours), 28 hospitals with ≥20 patients", "Median",
                                       "Interquartile range", "Range"], rows))
s4 = b[b.part.str.startswith("4 ")]
rows = [[r.criterion, f"{int(r.n):,}", f"{r.value:.3f}", f"{r.pred_sim:.3f}", f"{r.pred_gbm:.3f}"]
        for _, r in s4.iterrows()]
parts.append("<!-- S8d -->\n" + table(["Patient-landmarks not yet confirmed, by criterion at the landmark", "n",
                                       "Observed 24-h live exit", "Simulator", "GBM"], rows))

# ---------------------------------------------------------------- S9
rows = [[f"{int(r.window_h)} h", f"{int(r.person_times):,}", f"{int(r.censored):,} ({r.censored_pct:.1f}%)",
         f"{r.w_median:.3f}", f"{r.w_max_before_cap:.3f}", f"{r.w_p99_cap:.3f}", f"{r.ESS:,.0f}", f"{int(r.n_uncensored):,}"]
        for _, r in w.iterrows()]
parts.append("<!-- S9 -->\n" + table(["Horizon", "Patient-landmarks", "Censored within horizon", "Median weight",
                                      "Maximum weight before capping", "Cap (99th percentile)", "Effective sample size",
                                      "Uncensored patient-landmarks"], rows))

# ---------------------------------------------------------------- S10
iv = rd("secondary_included_vs_excluded.csv")
iv.columns = ["item", "inc", "exc"]
LAB = {"hospitals": "Hospitals, n", "patients": "Patients, n", "age_median": "Age, median (years)",
       "female_pct": "Women, %", "ICU_LOS_median_h": "ICU length of stay, median (hours)",
       "ICU_death_pct": "Died in ICU, %", "reperf_in_AIS_pct": "Reperfusion therapy in ischaemic stroke, %"}
rows = []
for _, r in iv.iterrows():
    it = r["item"]
    if it in LAB:
        lab = LAB[it]
    else:
        k, v = it.split("=", 1)
        kl = {"stroke_subtype": "Stroke subtype", "entry": "Admission source", "unittype": "First ICU unit type",
              "numbedscategory": "Hospital beds", "teachingstatus": "Teaching hospital", "region": "US region"}[k]
        v = {"缺失": "missing", "f": "no", "t": "yes", "AIS": "ischaemic stroke", "ICH": "intracerebral haemorrhage",
             "SAH": "subarachnoid haemorrhage", "ICH+SAH": "ICH and SAH", "unspecified": "unspecified",
             "ED": "emergency department", "direct": "direct admission", "ward": "ward", "OR": "operating room",
             "prior_ICU": "another ICU", ">= 500": "≥500", "250 - 499": "250–499", "100 - 249": "100–249"}.get(v, v)
        lab = f"{kl}: {v}, %"
    fmt = (lambda x: "—" if pd.isna(x) else (f"{x:,.0f}" if it in ("hospitals", "patients") else f"{x:.1f}"))
    rows.append([lab, fmt(r.inc), fmt(r.exc)])
parts.append("<!-- S10 -->\n" + table(["Characteristic", "36 primary hospitals", "140 other hospitals"], rows))

# ---------------------------------------------------------------- S11, S16
def params_cells(mod, p):
    if not isinstance(p, str) or not p:
        return "not updated (too few events)"
    d = ast.literal_eval(p.replace("np.float64(", "(").replace("nan", "None"))
    if "ref" not in d:
        return f"a = {d['a']:.2f}, b = {d['b']:.2f}".replace("-", "−")
    ks = [i for i in range(len(d["a"])) if i != d["ref"]]
    c = CLS.get(mod)
    nm = (lambda i: c.format(i)) if isinstance(c, str) else (lambda i: c[i])
    m = lambda v: f"{v:.2f}".replace("-", "−")
    return "; ".join(f"{nm(i)}: a = {m(d['a'][i])}, b = {m(d['b'][i])}" for i in ks)


uf = rd("update_folds.csv")
rows = [[int(r.fold) + 1, MOD[r.module], f"{int(r.min_class_events):,}", params_cells(r.module, r.params)]
        for _, r in uf.iterrows()]
parts.append("<!-- S11 -->\n" + table(["Fold", "Module", "Events in rarest class", "Intercept a and slope b"], rows))
pf = rd("part2_folds.csv")
rows = []
for _, r in pf.iterrows():
    act = "re-estimated" if str(r.refit) == "True" else ("recalibrated" if str(r.recalibrated) == "True" else "unchanged")
    rows.append([int(r.fold) + 1, r.candidate, MOD[r.module], f"{int(r.min_class_events):,}", act,
                 params_cells(r.module, r.params) if act == "recalibrated" else "—"])
parts.append("<!-- S16a -->\n" + table(["Fold", "Candidate", "Module", "Events in rarest class", "Action",
                                        "Recalibration a and b"], rows))
pm = rd("part2_metrics.csv").set_index("model")
NM = {"A": "Original simulator (Part 1 inputs)", "GBM": "Original GBM", "U1a": "U1a", "U1a-12h": "U1a-12h", "U1": "U1",
      "GBM-U1": "GBM-U1", "U1-GCS12": "U1-GCS12", "U2": "U2", "U3": "U3", "GBM-local": "GBM-local"}
rows = [[NM[k]] + [f"{pm.loc[k, f'brier{h}']:.4f} / {pm.loc[k, f'slope{h}']:.2f} / {pm.loc[k, f'C{h}']:.3f}"
                   for h in (24, 48, 72)] + [f"{pm.loc[k, 'bias24_all']:+.3f}".replace("-", "−")]
        for k in NM]
parts.append("<!-- S16b -->\n" + table(["Model", "24 h: Brier / slope / C", "48 h: Brier / slope / C",
                                        "72 h: Brier / slope / C", "24-h exit bias"], rows))
pc = rd("part2_comparisons.csv")
TY = {"主要": "Primary", "关键次要": "Key secondary", "逐级": "Stepwise (descriptive)", "直接模型": "Direct model",
      "参照": "Reference", "敏感性": "Sensitivity"}
rows = [[TY[r.type], r.comparison.replace("A", "original simulator") if r.comparison.endswith("− A") else r.comparison,
         p4(r.brier_a), p4(r.brier_b), f"{f4(r['diff'])} ({ci(r.ci_lo, r.ci_hi)})",
         verdict(r.ci_lo, r.ci_hi, "First better", "First worse")] for _, r in pc.iterrows()]
parts.append("<!-- S16c -->\n" + table(["Type", "Comparison", "Brier, first", "Brier, second", "Difference (95% CI)",
                                        "Conclusion"], rows))
fr = rd("part2_first_readiness.csv")
rows = [[r.model, f"{100 * r.obs_24:.1f} / {100 * r.obs_48:.1f} / {100 * r.obs_72:.1f}",
         f"{100 * r.sim_24:.1f} / {100 * r.sim_48:.1f} / {100 * r.sim_72:.1f}"] for _, r in fr.iterrows()]
parts.append("<!-- S16d -->\n" + table(["Input rules / model", "Records: first met by 24 / 48 / 72 h (%)",
                                        "Simulated: first met by 24 / 48 / 72 h (%)"], rows))

# ---------------------------------------------------------------- S15
qc = rd("part2_qc.csv")
QC = {
 "0 主分析人群：段数 / ICU 小时": "Primary population: stays / ICU hours",
 "1 呼吸支持小时比例：原规则（第一部分）": "Respiratory support flagged, % of hours: Part 1 rule",
 "1 呼吸支持小时比例：S13（第一部分敏感性分析）": "Respiratory support flagged, % of hours: S13",
 "1 呼吸支持小时比例：U1a（v1.1 连续时间段）": "Respiratory support flagged, % of hours: U1a (plan v1.1, 24-hour rule)",
 "1 呼吸支持小时比例：U1a-12h（v1.0 规则，敏感性分析）": "Respiratory support flagged, % of hours: U1a-12h (plan v1.0, 12-hour rule)",
 "1 U1a 有而 S13 没有的小时": "Hours flagged by U1a but not by S13",
 "1 U1a-12h 有而 U1a 没有的小时（应为 0）": "Hours flagged by U1a-12h but not by U1a (must be 0)",
 "1 S13 有而 U1a 没有的小时": "Hours flagged by S13 but not by U1a",
 "2 呼吸机参数记录（不含 RR 两项）：总数": "Ventilator-setting records (excluding the two respiratory-rate labels): total",
 "2 v1.1 时间段数": "Invasive ventilation periods (v1.1)",
 "2 v1.1 计入": "Ventilator-setting records counted (v1.1)",
 "2 v1.1 不计：尚无已开启的时间段": "Not counted: no open period",
 "2 v1.1 不计：与上一条支持记录间隔 > 24 小时（时间段断开）": "Not counted: >24 hours since last support record",
 "2 v1.1 不计：被非有创记录断开": "Not counted: interrupted by a non-invasive record",
 "2 v1.1 不计：与冲突同一分钟": "Not counted: same minute as a conflict",
 "2 v1.1 不计：住院中有无创记录（保守排除）": "Not counted: stay has a non-invasive record (conservative exclusion)",
 "2 v1.0（12 小时）计入 / 不计：12 小时内无明确有创 / 隔有非有创": "v1.0 (12-hour rule): counted / no definite invasive record within 12 h / interrupted by non-invasive record",
 "2 RR (patient) / Total RR：总数 / 计入（v1.1）/ 计入（12 小时）": "RR (patient) and Total RR labels: total / within a period (v1.1) / within a period (12-hour rule)",
 "2 RR 标签实际新增的呼吸支持小时（v1.1，必须为 0）": "Support hours added by respiratory-rate labels, v1.1 (must be 0)",
 "2 RR 标签实际新增的呼吸支持小时（12 小时，必须为 0）": "Support hours added by respiratory-rate labels, 12-hour rule (must be 0)",
 "2a 作结束边界的记录数": "Records used as period-ending boundaries",
 "2a 有创与非有创同一分钟冲突：记录数 / 受影响小时": "Invasive and non-invasive records in the same minute: records / hours affected",
 "3 因住院中有无创记录而整体不计参数标签：住院数 / 占比": "Stays in which ventilator-setting labels were not counted (non-invasive record present): stays / %",
 "3   这些住院的 ICU 小时数": "ICU hours of these stays",
 "4 GCS 无记录小时比例：6 小时，不计只有总分（原规则）": "GCS not recorded, % of hours: 6-hour window, total-only entries not counted (Part 1 rule)",
 "4 GCS 无记录小时比例：6 小时，计只有总分": "GCS not recorded: 6-hour window, total-only entries counted",
 "4 GCS 无记录小时比例：8 小时，不计只有总分": "GCS not recorded: 8-hour window, total-only entries not counted",
 "4 GCS 无记录小时比例：8 小时，计只有总分（U1）": "GCS not recorded: 8-hour window, total-only entries counted (U1)",
 "4 GCS 无记录小时比例：12 小时，不计只有总分": "GCS not recorded: 12-hour window, total-only entries not counted",
 "4 GCS 无记录小时比例：12 小时，计只有总分（U1-GCS12）": "GCS not recorded: 12-hour window, total-only entries counted (U1-GCS12)",
 "5 全部转出条件满足的小时比例：原规则": "All six criteria met, % of hours: Part 1 rule",
 "5 全部转出条件满足的小时比例：U1a": "All six criteria met: U1a",
 "5 全部转出条件满足的小时比例：U1a-12h": "All six criteria met: U1a-12h",
 "5 全部转出条件满足的小时比例：U1": "All six criteria met: U1",
 "5 全部转出条件满足的小时比例：U1-GCS12": "All six criteria met: U1-GCS12",
 "6 逐小时行（病人·小时）与第一部分完全相同": "Hourly rows (patient-hours) identical to Part 1",
 "6 第一部分使用的原有列无任何变化": "Columns used in Part 1 unchanged",
}
NOTE = {"S13 的“明确有创”不含氧疗设备记录为有创通气，U1a 含": "S13's definite invasive evidence excludes oxygen-therapy devices charted as invasive; U1a includes them",
        "U1a 按时间区间计入参数标签，S13 按整次住院": "U1a counts labels within time periods; S13 counts them over the whole stay",
        "预测时点只取决于病人是否仍在 ICU 且存活，不取决于输入": "Landmarks depend only on whether the patient is alive in the ICU, not on inputs"}
rows = []
for _, r in qc.iterrows():
    v = str(r.value).replace("是", "Yes").replace("True", "Yes")
    if v.isdigit():
        v = f"{int(v):,}"
    rows.append([QC[r["item"]], v, NOTE.get(r.note, "") if isinstance(r.note, str) else ""])
parts.append("<!-- S15 -->\n" + table(["Check (no outcome information used)", "Value", "Note"], rows))

# ---------------------------------------------------------------- S18
cv = rd("part3_curves.csv").set_index(["point", "model"])
PT = [("R0", "R0: development data, retrained"), ("G1_25", "Group 1: 25% of development patients"),
      ("G1_50", "Group 1: 50%"), ("G2a_25", "Group 2a: + 25% of eICU hospitals"), ("G2a_50", "Group 2a: + 50%"),
      ("G2a_75", "Group 2a: + 75%"), ("G2a_100", "Group 2a: + 100% (all data)"),
      ("G2b_25", "Group 2b: + 25% of patients in all hospitals"), ("G2b_50", "Group 2b: + 50%"),
      ("G2b_75", "Group 2b: + 75%"), ("G3", "Group 3: mainly eICU"), ("Sa", "S-a: without the hospital lacking usable GCS values"),
      ("R0_Sb", "R0 under S-b clock offsets"), ("Sb", "S-b: clock offset −8 in eight hospitals, all data")]
for h in (24, 48, 72):
    rows = []
    for k, lab in PT:
        r_s, r_g = cv.loc[(k, "sim")], cv.loc[(k, "gbm")]
        row = [lab, f"{int(r_s.mimic_patients):,}", f"{r_s.eicu_patients_mean:,.0f}", f"{r_s.eicu_hospitals_mean:.1f}",
               f"{r_s[f'brier{h}']:.4f}", f"{r_s[f'slope{h}']:.2f}", f"{r_s[f'C{h}']:.3f}",
               f"{r_g[f'brier{h}']:.4f}", f"{r_g[f'slope{h}']:.2f}", f"{r_g[f'C{h}']:.3f}"]
        rows.append(row)
    parts.append(f"<!-- S18_{h} -->\n" + table(
        ["Training point", "MIMIC-IV patients", "eICU patients (mean per fold)", "eICU hospitals (mean per fold)",
         "Simulator Brier", "Simulator slope", "Simulator C", "GBM Brier", "GBM slope", "GBM C"], rows))
p3 = rd("part3_comparisons.csv")
CMP = {
 "模拟器 G2a_100 − 模拟器 R0": "Primary 1: simulator, all data − simulator, R0",
 "模拟器 G2a_100 − GBM G2a_100": "Primary 2: simulator, all data − GBM, all data",
 "Δ = (模拟器 G2a_100 − R0) − (GBM G2a_100 − R0)": "Key secondary: Δ = (simulator, all − R0) − (GBM, all − R0)",
 "sim G2a_25 − sim G2b_25": "Simulator, group 2a − 2b at 25%", "gbm G2a_25 − gbm G2b_25": "GBM, group 2a − 2b at 25%",
 "sim G2a_50 − sim G2b_50": "Simulator, group 2a − 2b at 50%", "gbm G2a_50 − gbm G2b_50": "GBM, group 2a − 2b at 50%",
 "sim G2a_75 − sim G2b_75": "Simulator, group 2a − 2b at 75%", "gbm G2a_75 − gbm G2b_75": "GBM, group 2a − 2b at 75%",
 "sim G3 − sim G2a_100": "Simulator, group 3 − group 2a 100%", "gbm G3 − gbm G2a_100": "GBM, group 3 − group 2a 100%",
 "sim G1_50 − sim G1_25": "Simulator, group 1 50% − 25%", "sim R0 − sim G1_50": "Simulator, R0 − group 1 50%",
 "gbm G1_50 − gbm G1_25": "GBM, group 1 50% − 25%", "gbm R0 − gbm G1_50": "GBM, R0 − group 1 50%",
 "模拟器 R0 − 冻结模型 A（U1 输入）": "Reference: simulator R0 − frozen simulator with U1 inputs",
 "GBM R0 − GBM-U1": "Reference: GBM R0 − GBM-U1",
 "模拟器 Sa − 模拟器 R0（不含 S-a 医院）": "S-a: simulator, all data − R0", "模拟器 Sa − GBM Sa": "S-a: simulator − GBM, all data",
 "Δ（S-a）": "S-a: Δ", "模拟器 Sb − 模拟器 R0_Sb": "S-b: simulator, all data − R0", "模拟器 Sb − GBM Sb": "S-b: simulator − GBM, all data",
 "Δ（S-b）": "S-b: Δ"}
rows = [[CMP[r.comparison], f"{int(r.n):,}", f"{f4(r.estimate)} ({ci(r.ci_lo, r.ci_hi)})",
         verdict(r.ci_lo, r.ci_hi, "Simulator gained more", "GBM gained more") if "Δ" in CMP[r.comparison]
         else verdict(r.ci_lo, r.ci_hi, "First better", "First worse")] for _, r in p3.iterrows()]
parts.append("<!-- S18c -->\n" + table(["Comparison", "Patient-landmarks", "Difference in 24-h Brier (95% CI)",
                                        "Conclusion"], rows))
pp = rd("part3_paths.csv").set_index("point")
rows = [["Records (U1 inputs)", "—", f"{100 * pp.loc['R0', 'obs_first_ready_24_U1']:.1f} / {100 * pp.loc['R0', 'obs_first_ready_48_U1']:.1f} / {100 * pp.loc['R0', 'obs_first_ready_72_U1']:.1f}", "26.5", "—"]]
for k, lab in PT:
    r = pp.loc[k]
    rows.append([lab, f"{int(r.n_stays):,}",
                 f"{100 * r.sim_first_ready_24:.1f} / {100 * r.sim_first_ready_48:.1f} / {100 * r.sim_first_ready_72:.1f}",
                 f"{100 * r.sim_night_exit:.1f}", f"{100 * r.sim_icu_death:.1f}"])
parts.append("<!-- S18d -->\n" + table(["Training point", "ICU stays", "First met criteria by 24 / 48 / 72 h (%)",
                                        "Exits 19:00–07:00 (%)", "ICU death (%)"], rows))

# ---------------------------------------------------------------- S19
ts = rd("part3_qc_trainsets.csv")
LBL = dict(PT)
rows = []
for _, r in ts.iterrows():
    rows.append([LBL[r.point], "all" if pd.isna(r.fold) else int(r.fold) + 1, f"{int(r.mimic_patients):,}",
                 f"{int(r.eicu_patients):,}", int(r.eicu_hospitals),
                 f"{r.age_median:.0f} ({r.age_q1:.0f}–{r.age_q3:.0f})", f"{r.AIS_pct:.1f} / {r.ICH_pct:.1f} / {r.SAH_pct:.1f}",
                 f"{r.neuro_icu_pct:.1f}",
                 "—" if pd.isna(r.eicu_hosp_size_median) else f"{r.eicu_hosp_size_median:.0f} ({r.eicu_hosp_size_min:.0f}–{r.eicu_hosp_size_max:.0f})"])
parts.append("<!-- S19a -->\n" + table(["Training point", "Fold", "MIMIC-IV patients", "eICU patients", "eICU hospitals",
                                        "Age, median (IQR)", "Ischaemic / ICH / SAH (%)", "Neuro ICU (%)",
                                        "eICU patients per hospital, median (range)"], rows))
ih = rd("part3_qc_inheritance.csv")
n_fit = len(ih)
inh = ih[ih.inherits.astype(str) == "True"]
rows = [[LBL[r.point], "all" if pd.isna(r.fold) else int(r.fold) + 1, MOD[r.module], int(r.min_class_events), r.source]
        for _, r in inh.iterrows()]
parts.append(f"<!-- S19b n_fits={n_fit} inherited={len(inh)} -->\n" + table(
    ["Training point", "Fold", "Module", "Events in rarest class", "Parameters taken from"], rows))
r0 = rd("part3_qc_r0.csv")
rows = [[MOD[r.module], r.pick, str(r.param_diff).replace("逐字节相同", "byte-identical"),
         "—" if pd.isna(r.test_rows) else f"{int(r.test_rows):,}",
         "—" if pd.isna(r.max_pred_diff) else f"{r.max_pred_diff:.1e}", "Yes" if r["pass"] else "No"] for _, r in r0.iterrows()]
parts.append("<!-- S19c -->\n" + table(["Module", "Algorithm", "Largest parameter difference", "Test rows",
                                        "Largest prediction difference", "Pass"], rows))

(OUT / "_generated_tables.md").write_text("\n\n".join(parts) + "\n", encoding="utf-8")
print("written", OUT / "_generated_tables.md", len(parts), "tables")
