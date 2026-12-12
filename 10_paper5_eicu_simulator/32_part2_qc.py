"""
第五篇第二部分 · 补充方案 v1.0 第 9 节：质量控制表（运行任何模拟或评价之前；不涉及任何结局）。
只读逐小时组成（work/hourly_components.pkl）、逐段计数（work/part2_u1a_counts.pkl）和人群名单，只输出汇总数。
输出：results/part2_qc.csv
"""
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
W, RES = HERE / "work", HERE / "results"
H = pd.read_pickle(W / "hourly_components.pkl")
H0 = pd.read_pickle(W / "hourly_components_before_part2.pkl")
Q = pd.read_pickle(W / "part2_u1a_counts.pkl").set_index("sid")
P = pd.read_pickle(HERE / "work_eicu/v1_patients.pkl")
prim = set(P.index[P.primary])
h = H[H.sid.isin(prim)].copy()
q = Q.loc[Q.index.isin(prim)]
rows = []


def add(item, value, note=""):
    rows.append({"item": item, "value": value, "note": note})


n = len(h)
add("0 主分析人群：段数 / ICU 小时", f"{h.sid.nunique():,} / {n:,}")
# 1 呼吸支持
for c, lab in [("R", "原规则（第一部分）"), ("R_S13", "S13（第一部分敏感性分析）"), ("R_U1a", "U1a（v1.1 连续时间段）"), ("R_U1a_12h", "U1a-12h（v1.0 规则，敏感性分析）")]:
    add(f"1 呼吸支持小时比例：{lab}", f"{100 * h[c].mean():.1f}%")
add("1 U1a 有而 S13 没有的小时", int((h.R_U1a & ~h.R_S13).sum()), "S13 的“明确有创”不含氧疗设备记录为有创通气，U1a 含")
add("1 U1a-12h 有而 U1a 没有的小时（应为 0）", int((h.R_U1a_12h & ~h.R_U1a).sum()))
add("1 S13 有而 U1a 没有的小时", int((h.R_S13 & ~h.R_U1a).sum()), "U1a 按时间区间计入参数标签，S13 按整次住院")
# 2 参数标签
add("2 呼吸机参数记录（不含 RR 两项）：总数", int(q.param_total.sum()))
add("2 v1.1 时间段数", int(q.v11_episodes.sum()))
add("2 v1.1 计入", int(q.v11_counted.sum()))
add("2 v1.1 不计：尚无已开启的时间段", int(q.v11_no_episode.sum()))
add("2 v1.1 不计：与上一条支持记录间隔 > 24 小时（时间段断开）", int(q.v11_gap24.sum()))
add("2 v1.1 不计：被非有创记录断开", int(q.v11_crossed.sum()))
add("2 v1.1 不计：与冲突同一分钟", int(q.v11_conflict.sum()))
add("2 v1.1 不计：住院中有无创记录（保守排除）", int(q.v11_niv.sum()))
add("2 v1.0（12 小时）计入 / 不计：12 小时内无明确有创 / 隔有非有创", f"{int(q.param_counted.sum()):,} / {int(q.param_no_inv.sum()):,} / {int(q.param_crossed.sum()):,}")
add("2 RR (patient) / Total RR：总数 / 计入（v1.1）/ 计入（12 小时）", f"{int(q.rr_total.sum()):,} / {int(q.rr_counted.sum()):,} / {int(q.rr_counted_12h.sum()):,}")
add("2 RR 标签实际新增的呼吸支持小时（v1.1，必须为 0）", int(q.rr_added_hours.sum()))
add("2 RR 标签实际新增的呼吸支持小时（12 小时，必须为 0）", int(q.rr_added_hours_12h.sum()))
# 2a 边界与冲突
add("2a 作结束边界的记录数", int(q.boundary_records.sum()))
add("2a 有创与非有创同一分钟冲突：记录数 / 受影响小时", f"{int(q.conflict_records.sum()):,} / {int(q.conflict_hours.sum()):,}")
# 3 无创住院
niv = q.index[q.niv_stay]
add("3 因住院中有无创记录而整体不计参数标签：住院数 / 占比", f"{len(niv):,} / {100 * len(niv) / q.shape[0]:.1f}%")
add("3   这些住院的 ICU 小时数", f"{int(h.sid.isin(niv).sum()):,}")
# 4 GCS
for c, lab in [("N_unk", "6 小时，不计只有总分（原规则）"), ("N_unk_S4", "6 小时，计只有总分"), ("N_unk_8n", "8 小时，不计只有总分"),
               ("N_unk_U1", "8 小时，计只有总分（U1）"), ("N_unk_12n", "12 小时，不计只有总分"), ("N_unk_G12", "12 小时，计只有总分（U1-GCS12）")]:
    add(f"4 GCS 无记录小时比例：{lab}", f"{100 * h[c].mean():.1f}%")
# 5 全部满足（met03 由组成重新计算，与原 met03 核对）
neuro = lambda unk: h[unk] | h.N_drop | h.N_sed | h.N_rass | h.N_seiz  # noqa: E731
metab = h.M_lab | h.M_evt | h.M_ins
rest = h.C | h.CBP | h.P | metab
met = {"原规则": ~(h.R | neuro("N_unk") | rest), "U1a": ~(h.R_U1a | neuro("N_unk") | rest), "U1a-12h": ~(h.R_U1a_12h | neuro("N_unk") | rest),
       "U1": ~(h.R_U1a | neuro("N_unk_U1") | rest), "U1-GCS12": ~(h.R_U1a | neuro("N_unk_G12") | rest)}
for k, v in met.items():
    add(f"5 全部转出条件满足的小时比例：{k}", f"{100 * v.mean():.1f}%")
# 6 评价样本
same = (len(H) == len(H0)) and (H[["sid", "k"]].values == H0[["sid", "k"]].values).all()
unchanged = [c for c in H0.columns if not H0[c].equals(H[c])]   # 第一部分的原有列
add("6 逐小时行（病人·小时）与第一部分完全相同", bool(same), "预测时点只取决于病人是否仍在 ICU 且存活，不取决于输入")
add("6 第一部分使用的原有列无任何变化", "是" if not unchanged else f"否：{unchanged}")
out = pd.DataFrame(rows)
out.to_csv(RES / "part2_qc.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 200, "display.max_colwidth", 80)
print(out.to_string(index=False))
ok = int(q.rr_added_hours.sum()) == 0 and int(q.rr_added_hours_12h.sum()) == 0 and int((h.R_U1a_12h & ~h.R_U1a).sum()) == 0 and same and not unchanged
print("\n质量控制", "通过" if ok else "未通过——停止")
sys.exit(0 if ok else 1)
