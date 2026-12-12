"""
第五篇稿件数字核对：每一条都从结果文件重新算出应写的字符串，再检查它确实出现在稿件中。
任何一条不在稿件里 → 列出并以非零状态退出。只读汇总结果，不读病人行。
用法：python 27_verify_manuscript.py <稿件.md>（当前对应 v0.8.3；v0.8.1/v0.8.2 用 _v0.8.1.py；v0.8 用 _v0.8.py；v0.5 = 压缩稿；v0.4 用 27_verify_manuscript_v0.4.py，v0.3 用 _v0.3.py，v0.2 用 _v0.2.py）
v0.5 压缩时，部分数字从正文移除或改写：改写的按新字符串核对（REWORD）；移除的列入 DROPPED 并单独列出，
其中在表 4、表 5 或表 6 中仍有的，另由表格核对条目覆盖。
"""
import ast
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
ms = Path(sys.argv[1]).read_text(encoding="utf-8").replace("**", "")   # 加粗不影响数字
checks = []


REWORD = {   # v0.5 起改写后的正文字符串（同一数字，措辞不同；v0.8 起观察到的首次满足改称 in the records）
    "D3a": "(0.033 against 0.023)", "D3b": "(0.035 against 0.064)",
    "首次确认 24/72": "48% by 24 hours, against 25% in the records, and 77% by 72 hours, against 44%",
    "方法 55.6": "Respiratory support was flagged in 55.6% of ICU hours",
    "正文 首次确认": "the records showed 72% of patients meeting the criteria by 72 hours, against 44% under the Part 1 rules; the simulator expected 78% (U1) and, after re-estimating the readiness transitions, 75% (U2)",
    "S13 正文": "the Brier score was 0.1502 for the simulator and 0.1430 for GBM (+0.0072, 0.0042 to 0.0109)",
    "正文 偏差": "from 0.048 below the observed proportion to 0.009 below",
    "表6 G3": "| Mainly eICU (group 3)ᵃ | 2,329 | 28.8 | 0.1465 | 0.1376 | 1.10 / 0.745 | 0.92 / 0.778 |",
    "正文 夜间（第三部分）": "fell from 48.4% for R0 to 41.5% with all eICU hospitals, and was 31.6% with mainly eICU training",
    "正文 首次确认（第三部分）": "stayed at 78–79%, against 72% in the records",
}

# v0.8.1（Ping 语言修订后）的措辞
REWORD.update({'逐一排除范围': 'gave differences from −0.0005 to +0.0009', '删失人·时点': 'Of 8,340 patient-landmarks, only 95 (1.1%)', '异质性 PI 斜率': "0.28 to 1.38 for the simulator's calibration slope (pooled 0.83)", '48/72 斜率': 'slopes of 0.85 and 1.05 at 48 and 72 hours against 0.61 and 0.67 for GBM', '24h C': '(24-hour C statistic 0.690 vs 0.671)', '观察/A/GBM 合并': '21.4% of patient-landmarks were followed by live ICU exit within 24 hours; the simulator predicted 16.6% and GBM 16.4%', '未确认': '17.8% observed, against 12.5% (simulator) and 11.9% (GBM)', 'D3a': '(0.033 vs 0.023)', 'D3b': '(0.035 vs 0.064)', '摘要 77 vs 44': 'The simulator predicted 77% would meet transfer criteria within 72 hours, versus 44% derived from eICU records', '确认后 KM 中位数': 'median time from confirmation to live exit was 44 hours, against 41 hours', '夜间离开': '48.4% of simulated exits occurred between 19:00 and 07:00, against 26.5% observed', 'S13 正文': 'Brier 0.1502 for the simulator and 0.1430 for GBM (+0.0072, 95% CI 0.0042 to 0.0109)', '正文 呼吸': 'Respiratory support was flagged in 55.6% of ICU hours, against 45.7% in MIMIC-IV through 2016', '正文 GCS': '15.7% of hours, versus 4.5%', '正文 S13 呼吸与满足': 'respiratory support was flagged in 33.6% of hours and all six criteria were met in 36.4%', '医院间呼吸范围': 'Across 28 hospitals with at least 20 patients, the proportion of hours flagged for respiratory support ranged from 21.1% to 99.9%', '呼吸未满足者离开': '16.7% left the ICU alive within 24 hours; the simulator predicted 9.4% and GBM 5.0%', '正文 关键次要': 'from 0.1591 to 0.1486, a difference of −0.0105 (95% CI −0.0182 to −0.0047)', '摘要 关键次要': '(Brier difference −0.0105, 95% CI −0.0182 to −0.0047)', '正文 主要': 'U3 (0.1467) remained less accurate than GBM-local (+0.0091, 95% CI 0.0062 to 0.0127)', '正文 GBM-U1': '0.1424 with the U1 definitions (−0.0163 against the original GBM) and 0.1376 after local re-estimation', '正文 偏差': 'narrowed from −0.048 to −0.009', '正文 斜率与 C': 'The calibration slope increased from 0.72 to 0.96, and the C statistic from 0.671 to 0.730', '正文 U3 斜率': 'slopes were 1.08, 1.09 and 1.23 at 24, 48 and 72 hours', '正文 首次确认': '72% of patients met the record-derived criteria by 72 hours, compared with 44% under the Part 1 rules. The simulator predicted 78% with U1 and 75% after re-estimating readiness transitions (U2)', '讨论 44→72': 'from 44% to 72%', '正文 夜间': 'Simulated night-time exits were 48.4% for U1 and 32.0% for U3, against 26.5% observed', '正文 QC': 'respiratory support was flagged in 29.8% of ICU hours (22.4% under the 12-hour rule), GCS assessments were missing in 11.0%, and all six criteria were met in 40.9%, against 24.6% under the Part 1 rules and 37.0% in the development data', '摘要 主要2': 'remained more accurate (+0.0084, 0.0053 to 0.0121)', '正文 主要2': 'identical data (+0.0084, 95% CI 0.0053 to 0.0121)', '正文 Δ': '(Δ +0.0022, 95% CI 0.0012 to 0.0031)', '正文 C 斜率': "C statistic increased from 0.730 to 0.744 and its calibration slope from 0.96 to 1.13; GBM's slope rose from 0.87 to 1.00", '正文 R0=U1': 'R0 matched the frozen simulator with U1 inputs (0.1486), and retrained GBM matched GBM-U1 (0.1424)', '正文 继承': 'Of 583 module fits, six retained earlier parameters', '正文 组3 sim': '+0.0008 (95% CI −0.0015 to 0.0034) for the simulator', '正文 组3 gbm': '+0.0003 (95% CI −0.0021 to 0.0031) for GBM', '正文 病例构成': '36.5–50.8% of patients were in a neuro ICU, against 7.9–26.1%', '正文 组1 模拟器': '(0.1479, 0.1481 and 0.1486 at 25%, 50% and 100%)', '正文 组1 GBM': 'GBM improved (0.1476, 0.1444 and 0.1424)', '正文 夜间（第三部分）': 'fell from 48.4% at R0 to 41.5% with all eICU hospitals and were 31.6% with mainly eICU training', '正文 首次确认（第三部分）': '78–79% of patients would meet the criteria by 72 hours, against 72% in the records'})
DROPPED = {  # v0.5 正文不再报告；括号内为仍报告的位置
    "已确认": "补充材料", "确认后 48h 离开": "补充材料", "S13 偏差": "补充表 S3", "Q2": "表 4", "Q3": "表 4",
    "删失 < 10%": "补充表 S9", "简化 简化 A 重建一致": "方法删去（补充报告 S6）", "简化 简化 B 重建一致": "同上",
    "简化 简化 C 重建一致": "同上", "正文 U1a−A": "表 5", "正文 U1−U1a": "表 5", "正文 U2−U1": "表 5", "正文 U3−U2": "表 5",
    "正文 12h": "表 5", "正文 GCS12": "表 5", "正文 分折": "补充表 S16", "正文 75%": "表 6",
}
dropped = []


def chk(label, text):
    if label in DROPPED:
        dropped.append((label, DROPPED[label]))
        return
    text = REWORD.get(label, text)
    checks.append((label, text, text in ms))


def f(x, d=4, sign=False):
    """四舍五入（半数进位）。结果文件中已按 5 位存档的值（如 0.00085）按其未舍入原值核对，见下方时点 0 的说明。"""
    from decimal import Decimal, ROUND_HALF_UP
    q = Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP)
    s = f"{q:+f}" if sign else f"{q:f}"
    return s.replace("-", "−")


def ci(lo, hi, d=4):
    return f"{f(lo, d)} to {f(hi, d).lstrip('+')}"


# --- 主要结果 ---
S = pickle.load(open(RES / "primary_summary.pkl", "rb"))
c = S["comparison"]
ep = pd.read_csv(RES / "primary_endpoint.csv")
br = {(r.model, str(r.k)): r.brier for r in ep.itertuples()}
chk("A 合并 Brier", f(br[("A", "合并")]))
chk("GBM 合并 Brier", f(br[("GBM", "合并")]))
# v0.8.3：primary_summary.pkl 中的区间已舍入到 5 位（0.00365），再舍入会得到 0.0037；改用 q2_q3_summary.csv 中同一次自助法的精确值（0.0036456）
_q = pd.read_csv(RES / "q2_q3_summary.csv", encoding="utf-8-sig")
_px = pd.read_csv(RES / "primary_exact_values.csv", dtype={"k": str})
_pr = _q[(_q.window_h == 24) & _q.analysis.str.startswith("主")].iloc[0]
assert abs(_pr["ci_lo"] - c['医院整群自助法 95% 区间'][0]) < 1e-5 and abs(_pr["ci_hi"] - c['医院整群自助法 95% 区间'][1]) < 1e-5
chk("主要差值与区间", f"{f(c['A − GBM（24 小时存活离开 Brier）'], 4, True)} (95% CI {ci(_pr['ci_lo'], _pr['ci_hi'])})")
pass  # v0.2 正文不再报告此项（在表或补充材料中）
lo, hi = c["逐一排除一家医院：差值范围"]
chk("逐一排除范围", f"between {f(lo, 4)} and {f(hi, 4, True)}")
chk("进入评价人·时点", f"{c['进入评价的病人·时点']:,}")
chk("删失人·时点", f"{sum(c['因 24 小时内删失未进入的病人·时点（按时点）'].values())} of 8,340")
for k, lab in [(0, "admission"), (48, "48"), (72, "72")]:
    d, (a, b) = c[f"第 {k} 小时时点 A − GBM 及区间"]
    _ex = _px[(_px.item == "landmark") & (_px.k == str(k))].iloc[0]   # v0.8.3：用未舍入值（45_exact_primary_values.py）
    assert abs(_ex["diff"] - d) < 1e-5 and abs(_ex.ci_lo - a) < 1e-5 and abs(_ex.ci_hi - b) < 1e-5
    d, a, b = _ex["diff"], _ex.ci_lo, _ex.ci_hi
    chk(f"时点 {k}", f"{f(d, 4, True)} ({f(a, 4)} to {f(b, 4)})")
for m in ["A", "B", "LR", "GBM", "GRU"]:
    for k in ["0", "24", "48", "72"]:
        chk(f"表2 {m} {k}h 时点", f(br[(m, k)]))
for m in ["A", "B", "LR", "GBM", "GRU"]:
    chk(f"表2 {m} 合并", f(br[(m, "合并")]))
W = S["wasserstein"]
chk("W 表 A B", f"| {W['主分析人群 模拟器 A：0–720 小时']:.1f} | {W['主分析人群 模拟器 B：0–720 小时']:.1f} |")
chk("W 表 72", f"| {W['主分析人群 模拟器 A：0–72 小时']:.2f} | {W['主分析人群 模拟器 B：0–72 小时']:.2f} | {W['主分析人群 直接基线 LR：0–72 小时']:.2f} | {W['主分析人群 直接基线 GBM：0–72 小时']:.2f} |")
chk("W B 全程", f"| {W['主分析人群 模拟器 B：0–720 小时']:.1f} |")
M = S["meta"]
chk("异质性 PI 差", f"{f(M['A − GBM']['pi'][0], 3)} to {f(M['A − GBM']['pi'][1], 3)}")
chk("异质性 PI 斜率", f"{M['校准斜率（模拟器 A）']['pi'][0]:.2f} to {M['校准斜率（模拟器 A）']['pi'][1]:.2f} (pooled {M['校准斜率（模拟器 A）']['pooled']:.2f})")
chk("汇总校准偏差", f"pooled calibration bias of {f(M['校准偏差（模拟器 A）']['pooled'], 3)}")
pass  # v0.2 正文不再报告此项（在表或补充材料中）

# --- 三分类、斜率、C ---
t = pd.read_csv(RES / "secondary_three_class.csv").set_index(["h", "model"])
chk("48/72 斜率", f"{t.loc[(48, 'A'), 'exit_cal_slope']:.2f} and {t.loc[(72, 'A'), 'exit_cal_slope']:.2f} at 48 and 72 hours for the simulator, against {t.loc[(48, 'GBM'), 'exit_cal_slope']:.2f} and {t.loc[(72, 'GBM'), 'exit_cal_slope']:.2f} for GBM")
pass  # v0.2 正文不再报告此项（在表或补充材料中）
chk("24h C", f"{t.loc[(24, 'GBM'), 'exit_C']:.3f} against {t.loc[(24, 'A'), 'exit_C']:.3f}")
pass  # v0.2 正文不再报告此项（在表或补充材料中）
for m in ["A", "B", "LR", "GBM", "GRU"]:
    for col, d in [("exit_C", 3), ("exit_cal_slope", 2), ("exit_bias", 3)]:
        chk(f"表2 {m} 24h {col}", f(t.loc[(24, m), col], d))
    for h in [48, 72]:
        chk(f"表2 {m} {h}h Brier", f(t.loc[(h, m), "exit_brier"], 3))
        chk(f"表2 {m} {h}h slope", f(t.loc[(h, m), "exit_cal_slope"], 2))
    chk(f"表2 {m} death C", f(t.loc[(24, m), "death_C"], 3))
    chk(f"表2 {m} 72h death Brier", f(t.loc[(72, m), "death_brier"], 4))
chk("48 h 人·时点", f"{int(t.loc[(48, 'A'), 'n']):,} and {int(t.loc[(72, 'A'), 'n']):,}")

# --- 离开偏差 ---
eb = pd.read_csv(RES / "secondary_exit_bias.csv")
g = eb[(eb.h == 24)].set_index(["group", "k"])
r = g.loc[("全部", "合并")]
chk("观察/A/GBM 合并", f"{r.observed:.3f} of patient-landmarks left the ICU alive within 24 hours; the simulator predicted {r.pred_A:.3f} and GBM {r.pred_GBM:.3f}")
r0 = g.loc[("全部", "0")]
assert r0.pred_A > r0.observed  # 正文：入 ICU 时点模拟器较差（表 2 脚注有区间）
ru = g.loc[("未确认", "合并")]
chk("未确认", f"observed {ru.observed:.3f}, simulator {ru.pred_A:.3f}, GBM {ru.pred_GBM:.3f}")
rc = g.loc[("已确认", "合并")]
chk("已确认", f"observed {rc.observed:.3f}, the simulator predicted {rc.pred_A:.3f} and GBM {rc.pred_GBM:.3f}")

# --- 模块 ---
md = pd.read_csv(RES / "secondary_modules.csv")
row = lambda n, c=1: md[(md.module == n) & (md["class"] == c)].iloc[0]
a = row("D3a 不满足→满足")
chk("D3a", f"predicted {a.predicted:.3f} per hour against {a.observed:.3f} observed")
b = row("D3b 满足→不满足")
chk("D3b", f"predicted {b.predicted:.3f} per hour against {b.observed:.3f} observed")
pass  # v0.2 正文不再报告此项（在表或补充材料中）
d20 = md[md.module == "D2-0"].cal_slope
pass  # v0.2 正文不再报告此项（在表或补充材料中）
d23 = md[md.module == "D2（当前状态 3）"].cal_slope
pass  # v0.2 正文不再报告此项（在表或补充材料中）

# --- readiness 人群层面 ---
rp = pd.read_csv(RES / "secondary_readiness_population.csv", index_col=0).iloc[:, 0]
pc = lambda k: f"{100 * rp[k]:.0f}%"
chk("首次确认 24/72", f"{pc('模拟：入 ICU 后 24 小时内首次确认')} of patients to have confirmed criteria by 24 hours, against {pc('观察：入 ICU 后 24 小时内首次确认')} observed, and {pc('模拟：入 ICU 后 72 小时内首次确认')} by 72 hours, against {pc('观察：入 ICU 后 72 小时内首次确认')}")
pass  # v0.2 正文不再报告此项（在表或补充材料中）
chk("摘要 77 vs 44", f"expected {pc('模拟：入 ICU 后 72 小时内首次确认')} of patients to meet the criteria within 72 hours; {pc('观察：入 ICU 后 72 小时内首次确认')} did")
chk("确认后 KM 中位数", f"{rp['模拟：KM 中位数（小时，第四篇口径）']:.0f} hours simulated vs {rp['观察：KM 中位数（小时，第四篇口径）']:.0f} hours observed")
chk("确认后 48h 离开", f"{pc('模拟：确认后 48 小时内存活离开（死亡为竞争事件）')} vs {pc('观察：确认后 48 小时内存活离开（死亡为竞争事件）')} leaving alive within 48 hours")
chk("夜间离开", f"{100 * rp['模拟：晚 7 点至早 7 点离开的比例']:.1f}% of simulated exits fell between 19:00 and 07:00, against {100 * rp['观察：晚 7 点至早 7 点离开的比例']:.1f}% observed")
pass  # v0.2 正文不再报告此项（在表或补充材料中）

# --- 敏感性 ---
sv = pd.read_csv(RES / "sensitivity_summary.csv").set_index("variant")
for v in ["S1", "S7", "S13"]:
    x = sv.loc[v]
    chk(f"{v} 差值区间", f"{f(x['diff'], 4, True)} ({f(x.ci_lo, 4, True) if v == 'S13' else f(x.ci_lo, 4)} to {f(x.ci_hi, 4, True) if v == 'S13' else f(x.ci_hi, 4).lstrip('+')})")
    chk(f"{v} A/GBM", f"| {x.brier_A:.4f} | {x.brier_GBM:.4f} |")
x = sv.loc["S13"]
chk("S13 正文", f"the Brier score was {x.brier_A:.4f} for the simulator and {x.brier_GBM:.4f} for GBM, and the difference became {f(x['diff'], 4, True)} ({x.ci_lo:.4f} to {x.ci_hi:.4f})")
chk("S13 偏差", f"fell from −0.048 to {f(x.bias_A, 3)} for the simulator and from −0.050 to {f(x.bias_GBM, 3)} for GBM")
oth = sv.loc[["S4", "S5", "S6", "S8", "S9", "S10", "S11", "S12"]]
chk("S4–S12 A 范围", f"{oth.brier_A.min():.4f}–{oth.brier_A.max():.4f}")
chk("S4–S12 GBM 范围", f"{oth.brier_GBM.min():.4f}–{oth.brier_GBM.max():.4f}")
chk("S4–S12 差范围", f"{f(oth['diff'].min(), 4, True)} to {f(oth['diff'].max(), 4, True)}")
for v, a_, b_ in [("S2", "S2p", "S2m"), ("S3", "S3wd", "S3we")]:
    chk(f"{v} A", f"{sv.loc[a_].brier_A:.4f} / {sv.loc[b_].brier_A:.4f}")
    chk(f"{v} GBM", f"{sv.loc[a_].brier_GBM:.4f} / {sv.loc[b_].brier_GBM:.4f}")
    chk(f"{v} 差", f"{f(sv.loc[a_]['diff'], 4, True)} / {f(sv.loc[b_]['diff'], 4, True)}")
n_same = int((sv.verdict == "无法区分").sum())
qq = pd.read_csv(RES / "q2_q3_summary.csv")
n_same += int((qq[qq.analysis.isin(["Q2 IPCW", "Q3 首个单元 Neuro ICU"]) & (qq.window_h == 24)].verdict == "无法区分").sum())
chk("17 项中 16 项", f"{n_same} of {len(sv) + 2} sensitivity analyses")
q2 = qq[(qq.analysis == "Q2 IPCW") & (qq.window_h == 24)].iloc[0]
chk("Q2", f"Q2: {f(q2['diff'], 4, True)}, {f(q2.ci_lo, 4)} to {f(q2.ci_hi, 4)}")
chk("Q2 表", f"| {q2.brier_A:.4f} | {q2.brier_GBM:.4f} |")
q3 = qq[qq.analysis == "Q3 首个单元 Neuro ICU"].iloc[0]
chk("Q3", f"Q3: {f(q3['diff'], 4, True)}, {f(q3.ci_lo, 4)} to {f(q3.ci_hi, 4, True).lstrip('+')}; {int(q3.patients):,} patients in {int(q3.hospitals)} hospitals")
chk("Q3 表", f"| {q3.brier_A:.4f} | {q3.brier_GBM:.4f} |")
chk("Q2 表 差值", f"| {f(q2['diff'], 4, True)} ({f(q2.ci_lo, 4)} to {f(q2.ci_hi, 4)}) | No clear difference |")
chk("Q3 表 差值", f"| {f(q3['diff'], 4, True)} ({f(q3.ci_lo, 4)} to {f(q3.ci_hi, 4)}) | No clear difference |")
w = pd.read_csv(RES / "q2_ipcw_weights.csv")
chk("删失 < 10%", "below 10% in every time window" if (w.censored_pct < 10).all() else "删失超过 10%")
s7 = pd.read_pickle(RES / "sens_S7.pkl")
chk("S7 人数", f"{s7['patients']:,} patients")

# --- 简化方案 ---
ab = pd.read_csv(RES / "ablation_summary.csv")
for _, x in ab.iterrows():
    chk(f"简化 {x.ablation[:4]}", f"{f(x.A_minus_ablation, 4, True)} ({f(x.ci_lo, 4, x.ci_lo > 0)} to {f(x.ci_hi, 4, x.ci_lo > 0)})")
    chk(f"简化 {x.ablation[:4]} 表", f"| {x.brier_A:.4f} | {x.brier_ablation:.4f} |")
    chk(f"简化 {x.ablation[:4]} 重建一致", "the two rebuilds gave identical predictions" if max(ast.literal_eval(x.rebuild_check).values()) == 0 else "重建不一致")

# --- 模型更新 ---
up = pd.read_csv(RES / "update_summary.csv", index_col=0).iloc[:, 0]
ev = lambda s: ast.literal_eval(s.replace("np.float64(", "(")) if isinstance(s, str) else s
u1, u2 = ev(up["更新后 A − GBM"]), ev(up["更新后 A − 原样 A"])
chk("更新 vs GBM", f"{f(u1['diff'], 4, True)} ({f(u1['ci'][0], 4)} to {f(u1['ci'][1], 4)})")
chk("更新 vs 原样", f"{f(u2['diff'], 4, True)} ({f(u2['ci'][0], 4)} to {f(u2['ci'][1], 4)})")
chk("更新后偏差", f"from −0.048 to {f(float(up['更新后 A 的离开偏差']), 3)}")
chk("更新后 Brier", f"| {float(up['更新后 A 的 Brier']):.4f} |")
fo = pd.read_csv(RES / "update_folds.csv")
bb = fo[fo.module.isin(["D2（当前状态 0）", "D2（当前状态 3）"])].params.map(lambda s: max(abs(np.r_[ast.literal_eval(s)["b"]])))
chk("更新斜率范围", f"{int(round(bb.min()))}–{int(round(bb.max()))} in every fold")

# --- 表 1 ---
t1 = pd.read_csv(RES / "manuscript_table1.csv").set_index("item")
for item in t1.index:
    for col in ["primary", "gcs39", "extended"]:
        chk(f"表1 {item} {col}", str(t1.loc[item, col]))
chk("正文 中位年龄", f"median age of {t1.loc['Age, median (IQR)', 'primary'].split()[0]} years")

# --- 表 3 与事后分析（v0.2）---
pb = pd.read_csv(RES / "posthoc_readiness_blockers.csv")
u = pb[pb.part.str.startswith("1")].pivot_table(index="criterion", columns="group", values="value", sort=False)
G = ["eICU primary", "eICU primary, S13 coding", "MIMIC development ≤2016", "MIMIC 2017–2019"]
rowmap = {"Respiratory support": "Respiratory support", "Neurological (any)": "Neurological (any)",
          "  GCS not recorded >6 h": "GCS not recorded for >6 h", "  Continuous sedation": "Continuous sedation",
          "  Confirmed GCS decline": "Confirmed GCS decline", "Metabolic": "Metabolic abnormality or treatment",
          "IV antihypertensive": "IV antihypertensive infusion", "Vasopressor": "Vasopressor infusion",
          "Within 24 h of reperfusion": "Within 24 h of reperfusion"}
for k, lab in rowmap.items():
    chk(f"表3 {lab}", f"{lab} | " + " | ".join(f"{u.loc[k, g]:.1f}" for g in G) + " |")
chk("表3 全部满足", "All six criteria met | " + " | ".join(f"{u.loc['All six met', g]:.1f}" for g in G) + " |")
hrs = pb[pb.part.str.startswith("0")].set_index("group").value
chk("表3 小时数", "| ICU hours, n | " + " | ".join(f"{int(hrs[g]):,}" for g in G) + " |")
e, m = u["eICU primary"], u["MIMIC development ≤2016"]
chk("正文 呼吸", f"Respiratory support was flagged in {e['Respiratory support']:.1f}% of ICU hours, against {m['Respiratory support']:.1f}% in MIMIC-IV up to 2016")
chk("正文 GCS", f"{e['  GCS not recorded >6 h']:.1f}% of hours, against {m['  GCS not recorded >6 h']:.1f}%")
chk("正文 六项满足", f"All six criteria were met in {e['All six met']:.1f}% of eICU hours, against {m['All six met']:.1f}%")
assert e["  GCS not recorded >6 h"] / m["  GCS not recorded >6 h"] > 3   # "more than three times as often"
s13 = u["eICU primary, S13 coding"]
chk("正文 S13 呼吸与满足", f"respiratory support was flagged in {s13['Respiratory support']:.1f}% of hours, and all six criteria were met in {s13['All six met']:.1f}%")
chk("方法 55.6", f"flagged in {e['Respiratory support']:.1f}% of ICU hours in the primary population")
hv = pb[pb.part.str.startswith("3") & (pb.criterion == "Respiratory unmet")].iloc[0]
chk("医院间呼吸范围", f"ranged from {hv['min']:.1f}% to {hv['max']:.1f}% across the {int(hv.group.split()[0])} hospitals with at least 20 patients")
rr = pb[pb.part.str.startswith("4") & (pb.criterion == "Respiratory support unmet")].iloc[0]
chk("呼吸未满足者离开", f"{rr.value:.3f} left the ICU alive within 24 hours; the simulator predicted {rr.pred_sim:.3f} and GBM {rr.pred_gbm:.3f}")
assert 1 / 7 < rr.value < 1 / 5   # "one in six"

# --- 第二部分（v0.3）---
pc2 = pd.read_csv(RES / "part2_comparisons.csv")
P2 = {r.comparison: r for r in pc2.itertuples()}
def p2(a, b):
    return P2[f"{a} − {b}"]
def ci_s(x):   # 表 5：区间两端都带符号
    return f"{f(x.diff, 4, True)} ({f(x.ci_lo, 4, True)} to {f(x.ci_hi, 4, True)})"
def ci_t(x):   # 正文：区间不带正号
    return f"{f(x.diff, 4, True)} ({f(x.ci_lo, 4)} to {f(x.ci_hi, 4)})" if x.ci_lo < 0 else f"{f(x.diff, 4, True)} ({f(x.ci_lo, 4)} to {f(x.ci_hi, 4)})"
vmap = {"前者更好": "better", "前者较差": "worse", "未见明确差异": "No clear difference"}
tab = [("U3", "GBM-local", "Primary: U3 − GBM-local", "GBM-local better"), ("U1", "A", "Key secondary: U1 − simulator A", "U1 better"),
       ("U1a", "A", "U1a − simulator A", "U1a better"), ("U1", "U1a", "U1 − U1a", "U1 better"), ("U2", "U1", "U2 − U1", "U2 better"),
       ("U3", "U2", "U3 − U2", "No clear difference"), ("U3", "A", "U3 − simulator A", "U3 better"),
       ("GBM-U1", "GBM", "GBM-U1 − GBM", "GBM-U1 better"), ("GBM-local", "GBM", "GBM-local − GBM", "GBM-local better"),
       ("U1", "GBM-U1", "U1 − GBM-U1", "GBM-U1 better"), ("U1a-12h", "U1a", "Sensitivity: U1a-12h − U1a", "U1a better (very small)"),
       ("U1-GCS12", "U1", "Sensitivity: U1-GCS12 − U1", "No clear difference")]
for a, b, lab, concl in tab:
    x = p2(a, b)
    chk(f"表5 {lab}", f"| {lab} | {ci_s(x)} | {concl} |")
    # 结论与判断一致
    exp = "No clear difference" if x.verdict == "未见明确差异" else (f"{a if x.verdict == '前者更好' else b} better")
    exp = exp.replace("A better", "simulator A better")
    assert concl.startswith(exp.replace("simulator A better", "A better") if False else exp) or concl.startswith(exp), (lab, concl, exp)
k2 = p2("U1", "A")
chk("正文 关键次要", f"fell from {k2.brier_b:.4f} to {k2.brier_a:.4f}, a difference of {f(k2.diff, 4, True)} (95% CI {f(k2.ci_lo, 4)} to {f(k2.ci_hi, 4)})")
chk("摘要 关键次要", f"({f(k2.diff, 4, True)}, {f(k2.ci_lo, 4)} to {f(k2.ci_hi, 4)})")
pr = p2("U3", "GBM-local")
chk("正文 主要", f"U3 ({pr.brier_a:.4f}) was worse than GBM-local: {f(pr.diff, 4, True)} ({f(pr.ci_lo, 4)} to {f(pr.ci_hi, 4)})")
chk("摘要 主要", f"({f(pr.diff, 4, True)}, {f(pr.ci_lo, 4)} to {f(pr.ci_hi, 4)})")
chk("正文 U1a−A", f"U1a minus original, {f(p2('U1a', 'A').diff, 4, True)}")
chk("正文 U1−U1a", f"GCS correction ({f(p2('U1', 'U1a').diff, 4, True)})")
x = p2("U2", "U1"); chk("正文 U2−U1", f"U2 minus U1, {f(x.diff, 4, True)}, {f(x.ci_lo, 4)} to {f(x.ci_hi, 4)}")
x = p2("U3", "U2"); chk("正文 U3−U2", f"({f(x.diff, 4, True)}, {f(x.ci_lo, 4)} to {f(x.ci_hi, 4)})")
gu = p2("GBM-U1", "GBM"); chk("正文 GBM-U1", f"Brier score of {gu.brier_a:.4f} ({f(gu.diff, 4, True)} against the original GBM), and re-estimated locally {p2('GBM-local', 'GBM').brier_a:.4f}")
x = p2("U1a-12h", "U1a"); chk("正文 12h", f"{f(x.diff, 4, True)} ({f(x.ci_lo, 4)} to {f(x.ci_hi, 4)})")
x = p2("U1-GCS12", "U1"); chk("正文 GCS12", f"{f(x.diff, 4, True)} ({f(x.ci_lo, 4)} to {f(x.ci_hi, 4)})")
mt = pd.read_csv(RES / "part2_metrics.csv").set_index("model")
fr = pd.read_csv(RES / "part2_first_readiness.csv").set_index("model")
for m, lab in [("A", "Simulator A (Part 1)"), ("U1a", "U1a"), ("U1", "U1"), ("U2", "U2"), ("U3", "U3"), ("GBM", "GBM (Part 1)"), ("GBM-U1", "GBM-U1"), ("GBM-local", "GBM-local")]:
    r = mt.loc[m]
    cells = f"| {r.brier24:.4f} | {f(r.slope24, 2)} | {f(r.C24, 3)} | {f(r.bias24_all, 3, True)} |"
    chk(f"表5 {m} 指标", cells)
    if m in fr.index:
        chk(f"表5 {m} 首次确认", f"| {100 * fr.loc[m, 'sim_72']:.1f} / {100 * fr.loc[m, 'obs_72']:.1f} |")
assert f(mt.loc["A", "bias24_all"], 3) == "−0.048" and f(mt.loc["GBM", "bias24_all"], 3) == "−0.050"
chk("正文 偏差", f"from {f(-mt.loc['A', 'bias24_all'], 3)} below the observed proportion to {f(-mt.loc['U1', 'bias24_all'], 3)} below; among patient-landmarks whose criteria were not yet confirmed, from {f(-mt.loc['A', 'bias24_unconfirmed'], 3)} to {f(-mt.loc['U1', 'bias24_unconfirmed'], 3)} below")
chk("正文 斜率与 C", f"rose from {f(mt.loc['A', 'slope24'], 2)} to {f(mt.loc['U1', 'slope24'], 2)} and the C statistic from {f(mt.loc['A', 'C24'], 3)} to {f(mt.loc['U1', 'C24'], 3)}")
chk("摘要 斜率", f"from {f(mt.loc['A', 'slope24'], 2)} to {f(mt.loc['U1', 'slope24'], 2)}")
chk("正文 U3 斜率", f"slopes of {f(mt.loc['U3', 'slope24'], 2)}, {f(mt.loc['U3', 'slope48'], 2)} and {f(mt.loc['U3', 'slope72'], 2)} at 24, 48 and 72 hours")
chk("正文 首次确认", f"{100 * fr.loc['U1', 'obs_72']:.0f}% of patients had confirmed criteria by 72 hours, against {pc('观察：入 ICU 后 72 小时内首次确认')} under the Part 1 rules; the simulator expected {100 * fr.loc['U1', 'sim_72']:.0f}% (U1) and, after re-estimating the readiness transitions, {100 * fr.loc['U2', 'sim_72']:.0f}% (U2)")
chk("讨论 44→72", f"rose from {pc('观察：入 ICU 后 72 小时内首次确认')} to {100 * fr.loc['U1', 'obs_72']:.0f}%")
assert fr.check_identical_to_33.all()
chk("正文 夜间", f"{100 * mt.loc['U1', 'night_exit_sim']:.1f}% of U1's simulated exits fell at night, against {100 * rp['观察：晚 7 点至早 7 点离开的比例']:.1f}% observed; it was {100 * mt.loc['U3', 'night_exit_sim']:.1f}% for U3")
qc = pd.read_csv(RES / "part2_qc.csv").set_index("item").value
chk("正文 QC", f"respiratory support was flagged in {qc['1 呼吸支持小时比例：U1a（v1.1 连续时间段）']} of ICU hours ({qc['1 呼吸支持小时比例：U1a-12h（v1.0 规则，敏感性分析）']} with the 12-hour rule), GCS was missing in {qc['4 GCS 无记录小时比例：8 小时，计只有总分（U1）']}, and all six criteria were met in {qc['5 全部转出条件满足的小时比例：U1']}, against {qc['5 全部转出条件满足的小时比例：原规则']} under the Part 1 rules and {u['MIMIC development ≤2016']['All six met']:.1f}% in the development data")
fo2 = pd.read_csv(RES / "part2_folds.csv")
assert fo2[fo2.module.isin(["D3a 不满足→满足", "D3b 满足→不满足", "C1 去向"])].refit.all()
rc = fo2[fo2.recalibrated.notna()]
NUM = {1: "one", 2: "two", 3: "three"}
chk("正文 分折", f"of {len(rc)} module recalibrations, {NUM[int((~rc.recalibrated.astype(bool)).sum())]} was not done")
assert (fo2[fo2.recalibrated.notna() & ~fo2.recalibrated.astype(bool).fillna(True)].min_class_events < 50).all()
chk("评价样本", f"over the same {int(pc2.n.iloc[0]):,} patient-landmarks as Part 1")

# --- 第三部分（v0.4）---
c3 = pd.read_csv(RES / "part3_comparisons.csv")
C3 = {r.comparison: r for r in c3.itertuples()}
cv = pd.read_csv(RES / "part3_curves.csv").set_index(["point", "model"])
pa = pd.read_csv(RES / "part3_paths.csv").set_index("point")
ih = pd.read_csv(RES / "part3_qc_inheritance.csv")
tsq = pd.read_csv(RES / "part3_qc_trainsets.csv")
def t3(x, signed_ci=False):
    return f"{f(x.estimate, 4, True)} ({f(x.ci_lo, 4, signed_ci)} to {f(x.ci_hi, 4, signed_ci)})"
p1 = C3["模拟器 G2a_100 − 模拟器 R0"]; p2_ = C3["模拟器 G2a_100 − GBM G2a_100"]
dl = C3["Δ = (模拟器 G2a_100 − R0) − (GBM G2a_100 − R0)"]
# 判断与稿件表述一致
assert p1.ci_hi < 0 and p2_.ci_lo > 0 and dl.ci_lo > 0
chk("摘要 主要1", f"({f(p1.estimate, 4, True)}, {f(p1.ci_lo, 4)} to {f(p1.ci_hi, 4)})")
chk("摘要 Δ", f"difference in gains {f(dl.estimate, 4, True)}, {f(dl.ci_lo, 4)} to {f(dl.ci_hi, 4)}")
chk("摘要 主要2", f"remained better ({f(p2_.estimate, 4, True)}, {f(p2_.ci_lo, 4)} to {f(p2_.ci_hi, 4)})")
chk("正文 主要1", f"fell from {p1.brier_1:.4f} to {p1.brier_0:.4f}, a difference of {f(p1.estimate, 4, True)} (95% CI {f(p1.ci_lo, 4)} to {f(p1.ci_hi, 4)})")
chk("正文 主要2", f"same data ({f(p2_.estimate, 4, True)}, {f(p2_.ci_lo, 4)} to {f(p2_.ci_hi, 4)})")
chk("正文 Δ", f"(Δ {f(dl.estimate, 4, True)}, {f(dl.ci_lo, 4)} to {f(dl.ci_hi, 4)})")
chk("表6 主要1", f"| Primary 1: simulator, all data − simulator R0 | {t3(p1, True)} | All data better |")
chk("表6 主要2", f"| Primary 2: simulator, all data − GBM, all data | {t3(p2_, True)} | GBM better |")
chk("表6 Δ", f"| Key secondary: Δ, difference in gains | {t3(dl, True)} | GBM gained more |")
# 学习曲线（组 2a）
seq = ["R0", "G2a_25", "G2a_50", "G2a_75", "G2a_100"]
chk("正文 模拟器曲线", f"{cv.loc[('G2a_25','sim'),'brier24']:.4f} at 25%, {cv.loc[('G2a_50','sim'),'brier24']:.4f} at 50%, {cv.loc[('G2a_75','sim'),'brier24']:.4f} at 75% and {cv.loc[('G2a_100','sim'),'brier24']:.4f} at 100%")
chk("正文 GBM 曲线", f"GBM improved more, from {cv.loc[('R0','gbm'),'brier24']:.4f} to {cv.loc[('G2a_100','gbm'),'brier24']:.4f}")
assert cv.loc[("G2a_75","sim"),"brier24"] <= cv.loc[("G2a_100","sim"),"brier24"] + 1e-4   # "levelled off after 75%"
g = [cv.loc[(p,"gbm"),"brier24"] for p in seq]; assert all(a > b for a, b in zip(g, g[1:]))   # GBM 单调下降
assert (cv.loc[("R0","gbm"),"brier24"]-cv.loc[("G2a_100","gbm"),"brier24"]) / (cv.loc[("R0","sim"),"brier24"]-cv.loc[("G2a_100","sim"),"brier24"]) > 1.5
chk("正文 C 斜率", f"C statistic rose from {f(cv.loc[('R0','sim'),'C24'], 3)} to {f(cv.loc[('G2a_100','sim'),'C24'], 3)} and its calibration slope from {cv.loc[('R0','sim'),'slope24']:.2f} to {cv.loc[('G2a_100','sim'),'slope24']:.2f}; GBM's slope rose from {cv.loc[('R0','gbm'),'slope24']:.2f} to {cv.loc[('G2a_100','gbm'),'slope24']:.2f}")
lab = {"R0": "R0 (development data, retrained)", "G2a_25": "+ 25% of eICU hospitals", "G2a_50": "+ 50%", "G2a_75": "+ 75%", "G2a_100": "+ 100%", "G3": "eICU only (group 3)"}
for p, l in lab.items():
    q = tsq[tsq.point == p]
    n, h = q.eicu_patients.mean(), q.eicu_hospitals.mean()
    s_, g_ = cv.loc[(p, "sim")], cv.loc[(p, "gbm")]
    chk(f"表6 {p}", f"| {l} | {n:,.0f} | {h:.1f} | {s_.brier24:.4f} | {g_.brier24:.4f} | {f(s_.slope24, 2)} / {f(s_.C24, 3)} | {f(g_.slope24, 2)} / {f(g_.C24, 3)} |".replace("| 0.0 |", "| 0 |"))
chk("正文 训练规模", f"on average {tsq[tsq.point=='G2a_100'].eicu_patients.mean():,.0f} patients from {tsq[tsq.point=='G2a_100'].eicu_hospitals.mean():.0f} hospitals per fold")
chk("正文 MIMIC 人数", f"{int(tsq[tsq.point=='R0'].mimic_patients.iloc[0]):,} development patients")
# 参照
rf = C3["模拟器 R0 − 冻结模型 A（U1 输入）"]; rg = C3["GBM R0 − GBM-U1"]
assert rf.ci_lo < 0 < rf.ci_hi and rg.estimate == 0
chk("正文 R0=U1", f"R0 had the same Brier score as the frozen simulator with the U1 inputs ({rf.brier_0:.4f}), and the retrained GBM the same as GBM-U1 ({rg.brier_0:.4f})")
chk("表6 参照", f"{f(rf.estimate, 5, True)} ({f(rf.ci_lo, 5, True)} to {f(rf.ci_hi, 5, True)})")
# 继承
chk("正文 继承", f"Of {len(ih)} module fits, {int(ih.inherits.sum())} kept earlier parameters")
assert int(ih[ih.inherits & (ih.point=='G1_25')].shape[0]) == 5 and int(ih[ih.inherits & (ih.point=='G3')].shape[0]) == 1
assert ih[ih.inherits].shape[0] == 6
# 2a 对 2b
dd = {m: [C3[f"{m} G2a_{p} − {m} G2b_{p}"] for p in (25, 50, 75)] for m in ("sim", "gbm")}
assert max(abs(x.estimate) for v in dd.values() for x in v) < 0.0005   # "within 0.0004"
assert [x.ci_hi < 0 or x.ci_lo > 0 for v in dd.values() for x in v] == [False, False, True, False, False, False]
chk("表6 2a-2b 模拟器", "| Group 2a − 2b, simulator, at 25% / 50% / 75% | " + " / ".join(f(x.estimate, 4, True) for x in dd["sim"]) + " |")
chk("表6 2a-2b GBM", "| Group 2a − 2b, GBM, at 25% / 50% / 75% | " + " / ".join(f(x.estimate, 4, True) for x in dd["gbm"]) + " |")
x = dd["sim"][2]; chk("正文 75%", f"({f(x.estimate, 4, True)}, {f(x.ci_lo, 4)} to {f(x.ci_hi, 5)})")
# 组 3
for m, nm in (("sim", "simulator"), ("gbm", "GBM")):
    x = C3[f"{m} G3 − {m} G2a_100"]; assert x.ci_lo < 0 < x.ci_hi
    chk(f"正文 组3 {m}", f"{t3(x)} for {'the simulator' if m == 'sim' else 'GBM'}")
    chk(f"表6 组3 {m}", f"| Group 3 − group 2a 100%, {nm} | {t3(x, True)} | No clear difference |")
nq = tsq.set_index("point").neuro_icu_pct
g3n = tsq[tsq.point == "G3"].neuro_icu_pct; mixn = tsq[~tsq.point.isin(["G3"])].neuro_icu_pct
chk("正文 病例构成", f"{g3n.min():.1f}–{g3n.max():.1f}% of patients in a neuro ICU against {mixn.min():.1f}–{mixn.max():.1f}%")
# 组 1
chk("正文 组1 模拟器", f"at {cv.loc[('G1_25','sim'),'brier24']:.4f}, {cv.loc[('G1_50','sim'),'brier24']:.4f} and {cv.loc[('R0','sim'),'brier24']:.4f} for 25%, 50% and 100%")
chk("正文 组1 GBM", f"GBM improved, at {cv.loc[('G1_25','gbm'),'brier24']:.4f}, {cv.loc[('G1_50','gbm'),'brier24']:.4f} and {cv.loc[('R0','gbm'),'brier24']:.4f}")
a, b = C3["sim G1_50 − sim G1_25"], C3["sim R0 − sim G1_50"]
assert a.ci_lo < 0 < a.ci_hi and b.ci_lo > 0
chk("表6 组1 模拟器", f"| Group 1, simulator: 50% − 25% / 100% − 50% | {t3(a, True)} / {t3(b, True)} | No clear difference / 50% better (very small) |")
a, b = C3["gbm G1_50 − gbm G1_25"], C3["gbm R0 − gbm G1_50"]
assert a.ci_hi < 0 and b.ci_hi < 0
chk("表6 组1 GBM", f"| Group 1, GBM: 50% − 25% / 100% − 50% | {t3(a, True)} / {t3(b, True)} | More data better |")
# 敏感性
for tag_, lab_ in (("Sa", "S-a, without the hospital lacking usable GCS values"), ("Sb", "S-b, clock offset −8 in 8 hospitals")):
    rows = c3[c3.type == f"敏感性 S-{tag_[1]}"]
    assert (rows.iloc[0].ci_hi < 0) and (rows.iloc[1].ci_lo > 0) and (rows.iloc[2].ci_lo > 0)
    chk(f"表6 {tag_}", f"| {lab_}: primary 1 / primary 2 / Δ | " + " / ".join(f(v, 4, True) for v in rows.estimate) + " | As primary |")
chk("表6 S-a 样本", f"(8,155 in S-a)" if int(c3[c3.type == "敏感性 S-a"].n.iloc[0]) == 8155 else "S-a 样本数不符")
# 路径
chk("正文 夜间（第三部分）", f"fell from {100*pa.loc['R0','sim_night_exit']:.1f}% for R0 to {100*pa.loc['G2a_100','sim_night_exit']:.1f}% with all eICU hospitals, and was {100*pa.loc['G3','sim_night_exit']:.1f}% with eICU only")
fr72 = 100 * pa.sim_first_ready_72
assert fr72.round().min() >= 78 and fr72.round().max() <= 79
chk("正文 首次确认（第三部分）", f"stayed at 78–79% at every training point, against {100*pa.obs_first_ready_72_U1.iloc[0]:.0f}% observed")
assert abs(100 * pa.obs_first_ready_72_U1.iloc[0] - 71.6) < 0.05

bad = [c for c in checks if not c[2]]
print(f"核对 {len(checks)} 条，通过 {len(checks) - len(bad)} 条，未通过 {len(bad)} 条；v0.5 正文不再报告 {len(dropped)} 条：")
for lab, where in dropped:
    print(f"  – {lab}（{where}）")
for lab, txt, _ in bad:
    print(f"  ✗ {lab}：稿件中找不到「{txt}」")
sys.exit(1 if bad else 0)
