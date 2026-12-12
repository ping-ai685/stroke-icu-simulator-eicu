"""
第五篇 · 提取规则的单元测试（人为构造的小例子，不读取任何 eICU 数据）

运行：在项目根目录
    .venv/bin/python -m unittest discover -s 10_paper5_eicu_simulator/tests -v
每个测试对应映射表 v0.3 的一条规则，测试名写明节号。
"""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import p5lib as L  # noqa: E402


class TimeRules(unittest.TestCase):
    def test_recent_marks_same_as_mimic(self):
        # 记录在 2.5 小时：第 3–8 个整点（2.5 ≤ k < 8.5）
        self.assertEqual(L.recent_marks([2.5], 6, 100), set(range(3, 9)))
        # 记录恰在整点 2：2 ≤ k < 8
        self.assertEqual(L.recent_marks([2.0], 6, 100), set(range(2, 8)))
        # 裁剪到 [0, K]
        self.assertEqual(L.recent_marks([-3.0], 6, 100), {0, 1, 2})
        self.assertEqual(L.recent_marks([9.5], 6, 12), {10, 11, 12})

    def test_active_marks(self):
        self.assertEqual(L.active_marks([1.2], [4.0], 100), {2, 3})
        self.assertEqual(L.active_marks([1.0], [4.5], 100), {1, 2, 3, 4})
        self.assertEqual(L.active_marks([3.0], [3.0], 100), set())


class Infusion_6_1(unittest.TestCase):
    def test_single_row_covers_one_hour(self):
        self.assertEqual(L.infusion_intervals([2.0], [5]), [(2.0, 3.0)])

    def test_bridge_within_6h(self):
        self.assertEqual(L.infusion_intervals([1.0, 6.5], [5, 5]), [(1.0, 7.5)])

    def test_no_bridge_beyond_6h(self):
        self.assertEqual(L.infusion_intervals([1.0, 7.5], [5, 5]), [(1.0, 2.0), (7.5, 8.5)])

    def test_zero_rate_stops_and_blocks_bridge(self):
        # 1 小时有效、1.5 小时速率 0、4 小时有效：停止截断第一段，且不跨停止桥接
        self.assertEqual(L.infusion_intervals([1.0, 1.5, 4.0], [5, 0, 5]), [(1.0, 1.5), (4.0, 5.0)])

    def test_null_rate_counts_as_valid(self):
        self.assertEqual(L.infusion_intervals([1.0, 3.0], [np.nan, None]), [(1.0, 4.0)])

    def test_medication_interval_rule_paper2(self):
        self.assertEqual(L.medication_intervals([np.nan, 2.0, 5.0], [3.0, np.nan, 4.0]),
                         [(0.0, 3.0), (2.0, 3.0), (5.0, 6.0)])


def _pt(rows):
    cols = ["patientunitstayid", "patienthealthsystemstayid", "hospitaladmitoffset", "unitdischargeoffset",
            "unitdischargestatus", "unitdischargelocation", "unitstaytype"]
    return pd.DataFrame(rows, columns=cols)


class Segments_1_2_and_5(unittest.TestCase):
    def test_sdu_with_linked_stepdown_stay(self):
        # 首段 0–48 小时，去向 SDU；10 分钟后开始 stepdown/other 段，再 24 小时后离开到 Floor
        pt = _pt([[1, 100, 0, 48 * 60, "Alive", "Step-Down Unit (SDU)", "admit"],
                  [2, 100, -(48 * 60 + 10), 24 * 60, "Alive", "Floor", "stepdown/other"]])
        s = L.build_segments(pt, [1]).iloc[0]
        self.assertEqual(s.unit_ids, [1, 2])
        self.assertEqual(s.end_type, "exit")
        self.assertAlmostEqual(s["T"], 72 + 10 / 60)
        inter = L.unit_inter_by_hour(s)
        self.assertEqual(inter[47], 0)
        self.assertEqual(inter[49], 1)
        y = L.c1_labels(s, inter)
        self.assertEqual(y[48], 1)           # 第 48 行：第 48 与 49 个整点单元类型不同 → 转单元
        self.assertEqual(y[-1], 2)           # 最后一行：离开

    def test_sdu_without_linked_stay_is_censored(self):
        pt = _pt([[1, 100, 0, 30 * 60, "Alive", "Step-Down Unit (SDU)", "admit"]])
        s = L.build_segments(pt, [1]).iloc[0]
        self.assertEqual(s.end_type, "censor_sdu")
        y = L.c1_labels(s, L.unit_inter_by_hour(s))
        self.assertEqual(y[29], 1)

    def test_other_icu_linked_is_continuation_not_event(self):
        pt = _pt([[1, 100, 0, 20 * 60, "Alive", "Other ICU", "admit"],
                  [2, 100, -(20 * 60 - 5), 10 * 60, "Expired", "Death", "transfer"]])
        s = L.build_segments(pt, [1]).iloc[0]
        self.assertEqual(s.end_type, "died")
        inter = L.unit_inter_by_hour(s)
        self.assertTrue((inter == 0).all())
        y = L.c1_labels(s, inter)
        self.assertTrue(np.isnan(y[-1]))     # 死亡行不进入 C1

    def test_gap_over_60_min_is_not_linked(self):
        pt = _pt([[1, 100, 0, 20 * 60, "Alive", "Floor", "admit"],
                  [2, 100, -(20 * 60 + 61), 10 * 60, "Alive", "Floor", "readmit"]])
        s = L.build_segments(pt, [1]).iloc[0]
        self.assertEqual(s.unit_ids, [1])
        self.assertEqual(s.end_type, "exit")

    def test_s1_sdu_is_exit(self):
        # 敏感性分析 S1：离开去向为 SDU 即为离开，不串接其后的 stepdown/other 记录
        pt = _pt([[1, 100, 0, 48 * 60, "Alive", "Step-Down Unit (SDU)", "admit"],
                  [2, 100, -(48 * 60 + 10), 24 * 60, "Alive", "Floor", "stepdown/other"]])
        s = L.build_segments(pt, [1], sdu_is_exit=True).iloc[0]
        self.assertEqual(s.unit_ids, [1])
        self.assertEqual(s.end_type, "exit")
        self.assertAlmostEqual(s["T"], 48)

    def test_truncation(self):
        pt = _pt([[1, 100, 0, 800 * 60, "Alive", "Floor", "admit"]])
        s = L.build_segments(pt, [1]).iloc[0]
        self.assertTrue(s.truncated)
        y = L.c1_labels(s, L.unit_inter_by_hour(s))
        self.assertEqual(len(y), 720)
        self.assertTrue((y == 0).all())


class FixedInputs_3(unittest.TestCase):
    def test_entry(self):
        self.assertEqual(L.map_entry("Emergency Department"), "ED")
        self.assertEqual(L.map_entry("PACU"), "OR")
        self.assertEqual(L.map_entry("Step-Down Unit (SDU)"), "prior_ICU")
        self.assertEqual(L.map_entry("Other Hospital"), "direct")
        self.assertEqual(L.map_entry(np.nan), "direct")

    def test_age_and_subtype(self):
        self.assertEqual(L.map_age10("> 89"), 9.0)
        self.assertEqual(L.map_age10("67"), 6.7)
        self.assertEqual(L.map_subtype("ICH+SAH"), "ICH")
        self.assertIsNone(L.map_subtype("unspecified"))


def _tr(rows):
    return pd.DataFrame(rows, columns=["t_h", "cls"])


def _inf(rows):
    return pd.DataFrame(rows, columns=["t_h", "term"])


class Reperfusion_R1_R2(unittest.TestCase):
    def test_non_ais_never(self):
        r = L.reperfusion("ICH", _tr([[0.5, "再灌注"]]), _inf([]), False)
        self.assertFalse(r["reperf"])

    def test_treatment_grade_b(self):
        r = L.reperfusion("AIS", _tr([[1.0, "再灌注"]]), _inf([]), False)
        self.assertTrue(r["reperf"])
        self.assertEqual(r["grade"], "B")
        self.assertEqual(L.reperf_unmet_marks("B", 100), set(range(24)))

    def test_late_record_grade_c(self):
        r = L.reperfusion("AIS", _tr([[80.0, "再灌注"]]), _inf([]), False)
        self.assertEqual(r["grade"], "C")
        self.assertEqual(L.reperf_unmet_marks("C", 100), set())

    def test_r1_infusion_only_counts_without_treatment_record(self):
        r = L.reperfusion("AIS", _tr([]), _inf([[-0.1, "TPA (ml/hr)"]]), False)
        self.assertTrue(r["reperf"])
        self.assertFalse(r["reperf_S11"])          # S11：不用此来源

    def test_r1_outside_24h_excluded(self):
        r = L.reperfusion("AIS", _tr([]), _inf([[30.0, "Alteplase (mg/hr)"]]), False)
        self.assertFalse(r["reperf"])

    def test_r1_other_indication_excluded(self):
        r = L.reperfusion("AIS", _tr([]), _inf([[0.5, "TPA (ml/hr)"]]), True)
        self.assertFalse(r["reperf"])

    def test_r1_low_dose_flush_excluded(self):
        r = L.reperfusion("AIS", _tr([]), _inf([[0.5, "TPA flush (ml/hr)"], [0.6, "Alteplase 2 mg"]]), False)
        self.assertFalse(r["reperf"])

    def test_r2_mechanical_thrombolysis_and_s12(self):
        r = L.reperfusion("AIS", _tr([[2.0, "再灌注_R2"]]), _inf([]), False)
        self.assertTrue(r["reperf"])
        self.assertFalse(r["reperf_S12"])


class GCS_6_3(unittest.TestCase):
    def _g(self, rows):
        return pd.DataFrame(rows, columns=["t_h", "name", "value"])

    def test_eye_and_motor_required(self):
        rec = L.gcs_records(self._g([[1, "Eyes", "4"], [1, "Motor", "6"], [2, "Eyes", "3"]]), lambda t: False)
        self.assertEqual(list(rec.t_h), [1])

    def test_verbal_not_assessable_when_invasive(self):
        g = self._g([[1, "Eyes", "3"], [1, "Motor", "5"], [1, "Verbal", "1"]])
        self.assertTrue(np.isnan(L.gcs_records(g, lambda t: True).tot[0]))
        self.assertEqual(L.gcs_records(g, lambda t: False).tot[0], 9)

    def test_unknown_after_6h(self):
        u = L.gcs_unknown_marks([2.0], 12)
        self.assertEqual(u, {0, 1, 9, 10, 11, 12})   # 第 0–1 小时尚无记录；第 9 小时距记录 7 小时

    def test_confirmed_drop(self):
        rec = pd.DataFrame({"t_h": [0, 2, 4, 6, 8], "em": [10, 10, 10, 7, 7], "tot": [15, 15, 15, 12, 12]})
        self.assertEqual(L.confirmed_drops(rec), [8])
        rec2 = pd.DataFrame({"t_h": [0, 2, 4, 6, 8], "em": [10, 10, 10, 7, 10], "tot": [15, 15, 15, 12, 15]})
        self.assertEqual(L.confirmed_drops(rec2), [])   # 复测已恢复 → 不确认


class Labs_6_4(unittest.TestCase):
    def test_critical_persists_until_normal(self):
        lab = pd.DataFrame({"t_h": [1.0, 5.0], "labname": ["sodium", "sodium"], "v": [120, 138]})
        self.assertEqual(L.lab_critical_marks(lab, 8), {1, 2, 3, 4})

    def test_worst_value_at_same_time(self):
        lab = pd.DataFrame({"t_h": [1.0, 1.0], "labname": ["potassium", "potassium"], "v": [4.0, 6.5]})
        self.assertEqual(L.lab_critical_marks(lab, 3), {1, 2, 3})

    def test_lactate_threshold_inclusive(self):
        lab = pd.DataFrame({"t_h": [0.0], "labname": ["lactate"], "v": [4.0]})
        self.assertEqual(L.lab_critical_marks(lab, 1), {0, 1})


class Derived_6_6(unittest.TestCase):
    def test_confirmation_after_6h_run(self):
        m = [False, True, True, True, True, True, True, True, False, True]
        d = L.derive_readiness(m)
        self.assertEqual(list(d["run_h"]), [0, 0, 1, 2, 3, 4, 5, 6, 0, 0])
        self.assertEqual(list(d["confirmed_now"]).index(True), 7)
        self.assertEqual(list(d["ever_conf"])[-1], True)
        self.assertEqual(d["h_since_conf"][9], 2)
        self.assertEqual(d["conf_cat"][9], "c0_6")
        self.assertEqual(L.exit_ready(True, False), "relapsed")
        self.assertEqual(L.exit_ready(False, True), "never")


class PostICU_8(unittest.TestCase):
    def test_direct_leave(self):
        self.assertTrue(L.post_icu(0, 50, "Alive", None)["direct"])

    def test_readmit_before_discharge(self):
        r = L.post_icu(0, 100 * 60, "Alive", 30.5 * 60)
        self.assertEqual(len(r["y"]), 31)
        self.assertEqual(r["y"][-1], 1)

    def test_death_wins_tie(self):
        r = L.post_icu(0, 10 * 60, "Expired", 10 * 60)
        self.assertEqual(r["y"][-1], 2)

    def test_no_event_within_72h(self):
        r = L.post_icu(0, 200 * 60, "Alive", None)
        self.assertEqual(len(r["y"]), 72)
        self.assertTrue((r["y"] == 0).all())

    def test_missing_status_excluded(self):
        self.assertEqual(L.post_icu(0, 10 * 60, np.nan, None)["excluded"], "出院状态缺失")


class Clock_2_2(unittest.TestCase):
    def test_offset_choice_recovers_true_zone(self):
        ref = np.zeros(24)
        ref[3] = 1.0                                    # 参照：当地 3 点高峰
        utc = [9] * 600                                 # 某医院 UTC 9 点高峰 → 当地 3 点需要 −6
        o, why, _ = L.choose_offset(utc, "Midwest", ref)
        self.assertEqual(o, -6)
        o2, _, _ = L.choose_offset([8] * 600, "Midwest", ref)
        self.assertEqual(o2, -5)

    def test_few_labs_uses_region_default(self):
        o, why, _ = L.choose_offset([9] * 10, "West", np.ones(24) / 24)
        self.assertEqual(o, -8)

    def test_local_hour_and_blocks(self):
        self.assertEqual(L.local_hour(20.5, 3, -6), 17)   # UTC 23:30 → 当地 17:30
        self.assertEqual(L.clock_block(17), 4)
        self.assertTrue(L.after_hours(19))
        self.assertFalse(L.after_hours(7))


class FrozenDictionary(unittest.TestCase):
    def test_unrecognised_name_fails_loudly(self):
        with self.assertRaises(ValueError):
            L.check_unrecognised(["Nicardipine (mg/hr)", "Nicardipine NEW"], ["Nicardipine (mg/hr)"], r"nicard")
        self.assertTrue(L.check_unrecognised(["Nicardipine (mg/hr)", "Heparin"], ["Nicardipine (mg/hr)"], r"nicard"))


if __name__ == "__main__":
    unittest.main()
