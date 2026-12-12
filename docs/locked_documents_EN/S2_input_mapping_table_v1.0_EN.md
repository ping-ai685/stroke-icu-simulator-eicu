# Supplementary S2. eICU → frozen simulator input-mapping table, version 1.0 (locked)

*English translation of the locked Chinese document `eICU到冻结模型输入映射表_v1.0.md` (locked 11 November 2026). The Chinese original is the locked version; this translation adds nothing and changes nothing. File and code names are given as in the original and refer to the project repository. "Paper 2" is our earlier eICU study of condition states; "Paper 4" is the development study of the simulator; "Paper 1" is the study that built the hidden Markov model.*

11 November 2026 · Ping Lei · **Locked on 11 November 2026**

**Rule for changes after locking**: this table is revised only if a problem is found that would cause data leakage, an outcome-definition error, selection bias or time leakage, and the revision states its effect, reason and version. All other problems are recorded in the implementation log and the limitations, and this table is not changed. At locking, no eICU outcome, condition state or readiness status had been computed.

**Purpose**: before running the frozen simulator of Paper 4 (configuration A, `09_icu_simulator/simulator/work/frozen/`) unchanged in eICU-CRD 2.0, to fix once and for all how every model input, every outcome and censoring are obtained in eICU. This is the "pre-specified data mapping" referred to in section 9 of the Paper 4 simulator plan v1.0.

**Sources**: the Paper 5 eICU data check of 11 November 2026 (the "data check"); the clinical review of new terms (11 November 2026, the same reviewer as in Paper 2, two rounds) and the dictionary frozen from it, `10_paper5_eicu_simulator/frozen_dictionary_p5_v1.1/` (the "Paper 5 frozen dictionary"; after v1.0 was frozen, the pre-lock check added 10 hypertonic saline names, agreed by the reviewer as v1.1); the Paper 4 simulator plan v1.0, ICU time plan v1.2 and the operational definition of transfer readiness v0.3; the Paper 2 frozen dictionary v1.0 (`07_paper2_eicu/frozen_dictionary_v1.0/`) and frozen preprocessing parameters (`07_paper2_eicu/frozen_params/`).

**The MIMIC implementation** is defined by `09_icu_simulator/paper4_formal/01_build_hourly.py` (readiness criteria), `simulator/20_build_training_table.py` (filtered states), `simulator/21_build_training_v1.py` (training tables, post-exit outcomes) and `simulator/simlib.py` (model formulas). "Same as MIMIC" in this table always means the same as these scripts.

---

## 0. Status and rules of this table

1. Before this table is locked, no frozen module is run (complied with), and no distribution of any eICU outcome (ICU death, exit time, destination, post-exit events) is computed, nor the distribution of condition states or readiness status (these are the outcomes of D2-0/D2 and D3).
2. Before locking, only the following may be examined: the distribution of fixed inputs (age, stroke subtype, reperfusion, admission source, first unit), record counts, and the derived clock offsets. None of these is the outcome of any module.
3. After locking, this table is revised only for problems that would cause data leakage, an outcome-definition error, selection bias or time leakage, stating the version, effect and reason. Other problems are recorded in the implementation log and the limitations.
4. The frozen models are always used unchanged: no refitting, no tuning, no recalibration. Recalibration is performed only as a separately labelled "model update" analysis, after the results of the unchanged validation have been reported.
5. Only observable mechanisms are described; no causal interpretation is made and no recommendation on transfer timing is given.

---

## 1. Population and ICU stays

### 1.1 Starting cohort

The Paper 2 frozen cohort: `07_paper2_eicu/cohort/patient_level_cohort.csv`, 8,279 first ICU unit stays (8,279 patients, 176 hospitals, 2014–2015). Its inclusion and exclusion criteria are not changed.

### 1.2 ICU stay (corresponding to one ICU stay in MIMIC)

MIMIC `icustays` merges consecutive ICU-level units (including neuro intermediate care and neuro step-down) into one stay. In eICU, each change of unit creates a new unit record, so unit records are **chained** into one ICU stay by the following rules:

| Rule | Content |
|---|---|
| Time axis | Everything is moved to the hospital time axis: unit admission time = −`hospitaladmitoffset` (minutes); unit discharge time = admission time + `unitdischargeoffset`. Time zero of the ICU stay = admission time of the first unit |
| Chaining | Within the same `patienthealthsystemstayid`, if the next unit record's admission time is ≤ 60 minutes after the previous record's discharge time, it is treated as a continuation of the same ICU stay, regardless of `unitstaytype` and discharge destination |
| End of stay | Discharge time T (hours) of the last chained record. Maximum follow-up 720 hours; longer stays are censored at hour 720 (same as MIMIC) |
| Data of each record in the stay | Offsets in all tables are relative to that record's admission time; (that record's admission time − time zero) is added to all of them |

### 1.3 Analysis populations

| Population | Definition | Patients (data check) | Used for |
|---|---|---|---|
| **Primary population** | Of the 39 GCS-eligible hospitals, the 36 hospitals that use infusionDrug (≥ 10% of the hospital's cohort stays have infusionDrug records); stroke subtype specified | **2,911 patients / 36 hospitals** | All analyses: the four landmarks of the primary measure, key secondary measures, module-level validation, post-exit |
| Extended population | Patients with specified stroke subtype in all 158 hospitals | 5,586 patients | Only simulation **from ICU admission** (which does not depend on observed readiness): the 0-hour landmark of the primary measure, length-of-stay distribution |
| Descriptive population | 8,279 patients | — | Cohort description and flow chart only |

"Uses infusionDrug" at hospital level is computed over all cohort stays (not only those with specified subtype) and has been fixed as `prelock/固定名单_主分析医院.csv` (fixed list of primary hospitals); the population flow is in `prelock/固定名单_人群流程.csv` (fixed population flow: primary 2,911 patients / 36 hospitals, extended 5,586 / 158, consistent with the data check).

### 1.4 Stroke subtype

| eICU `stroke_subtype` | Model input `subtype` |
|---|---|
| AIS | AIS |
| ICH | ICH |
| SAH | SAH |
| ICH+SAH | ICH (same as MIMIC) |
| unspecified | **Excluded** (the frozen model has no such category); numbers shown in the flow chart |

---

## 2. Time, clock time and weekend

### 2.1 Hourly grid

Exactly as in MIMIC (simulator plan v1.0, section 2.1): time zero of the ICU stay is 0; row k = [k, k+1); a patient enters row k only if still in the ICU stay and alive at whole hour k; an event at time T falls in row ⌈T⌉ − 1; 6-hour window w = [6w, 6w+6); row k uses the state of the last completed window, and k < 6 is the "early admission" period (`fstate` = −1).

### 2.2 Local clock time (`clock_block` of C1, `after_hours` of P1b)

The eICU `*time24` fields are UTC clock times (data check, section 3, item 3). Local clock time = UTC clock time + hospital offset o (whole hours, negative).

**Each hospital's offset o** is determined from the times of routine laboratory results (process markers unrelated to outcomes):

1. Candidate offsets are restricted by hospital region: Northeast {−5}; Midwest {−6, −5}; South {−6, −5}; West {−8, −7}; region missing {−6, −5, −7, −8}. The first in each set is the region's default.
2. Reference distribution: the 24-hour distribution r of routine laboratory result times of all Northeast hospitals (single time zone), converted to local clock time (UTC − 5).
3. For each hospital, the 24-hour UTC distribution of its routine laboratory result times is converted to local time under each candidate offset, and the offset with the smallest L1 distance from r is chosen; ties go to the default.
4. Hospitals with fewer than 500 routine laboratory results use the regional default.
5. Routine tests = `sodium`, `potassium`, `glucose`, `Hgb`, `platelets x 1000` in the lab table, numeric results, timed during the unit stay; **all unit stays** of the hospital in eICU are used (not only the stroke cohort). Version 0.3 originally used only the stroke cohort; the pre-lock check showed that 113 of 176 hospitals then had fewer than 500 results and could only use the default; with all stays, only 7 remain (all 36 primary hospitals are determined by laboratory alignment). Laboratory times are process markers unrelated to outcomes.

Local clock time at whole hour k of the ICU stay = (UTC clock time of the first unit's `unitadmittime24` + k hours + o) mod 24. `clock_block` = local clock hour // 4 (0–5). `after_hours` = local clock hour at exit from the ICU stay ≥ 19 or < 7.

The offset chosen for each hospital has been written as the fixed list `10_paper5_eicu_simulator/prelock/固定名单_医院钟点偏移.csv` (fixed list of hospital clock offsets, 11 November 2026) and is not changed after locking.

### 2.3 Weekend (`weekend` of C1)

eICU has no dates or weekdays. Handling:

- **Simulation**: each simulation independently draws a starting weekday for the patient (the local date containing time zero of the ICU stay is Monday to Sunday, 1/7 each); the weekday advances when local clock time passes midnight. With 1,000 simulations per starting point, the weekend is averaged out.
- **Module evaluation on observed rows and starting states** (module-level calibration of C1; inputs when simulating from 24/48/72 hours): each patient is copied 7 times with starting weekdays Monday to Sunday, and the predicted probabilities are averaged over the 7 copies.

Random seeds are fixed, with the same seed rules as the MIMIC simulation.

---

## 3. Fixed inputs

| Input | Modules | eICU source and rule |
|---|---|---|
| `age10` | D1, D2-0, D2, P1a, P1b | `patient.age`; "> 89" is set to 90 (same as Paper 2 and the MIMIC cap of 90); `age10` = age / 10 |
| `subtype` | All | See 1.4 |
| `reperf` (reperfusion) | D2-0, P1b; also generates `reperf_early` of D3 | Only for AIS; yes if any of: (1) an entry of class "reperfusion" in the Paper 5 frozen dictionary `terms_treatment.csv` (`neurologic|ICH/ cerebral infarct|thrombolytics` and its alteplase and tenecteplase entries; **not** reteplase or streptokinase), recorded before or during the ICU stay; mechanical thrombolysis is, by rule R2, only candidate evidence of reperfusion and is not interpreted as thrombectomy (excluded in sensitivity analysis S12); (2) a drug name of class "thrombolysis (conditional)" in `terms_drugs.csv`, by rule R1: first record within 24 hours before or after time zero of the ICU stay, excluding catheter clearance / low-dose flushes, and excluding stays with a record of thrombolysis for another indication (class "thrombolysis for other indications" in `terms_treatment.csv`); absence of a treatment thrombolysis record is not a reason for exclusion (sensitivity analysis S11 does not use this source). ICH and SAH are always no (same as MIMIC). Alteplase in the medication table and "TPA flush" in infusionDrug are **not used** |
| `reperf_early` | D3 | `reperf` and k < 24 (same as MIMIC) |
| `entry` (admission source) | D2-0 | Mapped from the first unit's `unitadmitsource`; see the table below |
| Starting `inter` | All | First unit record with `unitstaytype` `stepdown/other` = "intermediate / step-down" (1); all others = "standard ICU" (0) |

**Admission source mapping** (the five MIMIC categories classify by "last unit before ICU admission"):

| eICU `unitadmitsource` | `entry` |
|---|---|
| Emergency Department, Chest Pain Center | ED |
| Operating Room, Recovery Room, PACU | OR |
| Floor, Acute Care/Floor | ward |
| Step-Down Unit (SDU), Other ICU, ICU | prior_ICU (MIMIC counts neuro step-down as ICU level) |
| Direct Admit, Other Hospital, missing, other | direct (in MIMIC, patients without a preceding in-hospital unit are direct) |

---

## 4. Condition state (`fstate`, `exit_fstate`)

The Paper 2 decoding results in eICU (`results_full_model/eicu_state_assignments_full_A1.csv`) **cannot be used directly**: they cover only the first 72 hours and use decoding over the whole sequence (`predict`), not the filtered states the simulator needs. They are therefore recomputed:

| Step | Rule |
|---|---|
| Windows | With the Paper 2 extraction code and frozen dictionary v1.0, the 6-hour windows are extended from 72 hours to the end of the ICU stay (at most 120 windows), across chained unit records (time converted as in 1.2). The procedure is the same as the extension in MIMIC by Paper 4's `01_extend_states.py` |
| Preprocessing | Paper 2 A1: frozen forward-fill limits, MIMIC training-set medians and z-score parameters (`07_paper2_eicu/frozen_params/`) |
| Model | Paper 1 `.model_k4.pt`, 21 variables, categorical emission probabilities with a 1e-4 floor (same as Papers 2 and 4) |
| Filtered state | For each window, the forward algorithm (using only that window and earlier ones), taking the state with the highest posterior; numbered 0–3 by `canonical_state` in `state_label_mapping.csv` (same as `20_build_training_table.py`) |
| Invasive ventilation, vasopressor, sedation and CRRT flags | Paper 2 frozen dictionary v1.0 and its reconstruction rules, used unchanged |

The state "neurological impairment with low support" did not replicate in Paper 2. Decoding proceeds as usual with the frozen parameters; the share of each state is described in the results, and no rule is changed because of it.

---

## 5. Unit type and C1 destination

| Situation | eICU identification | Handling |
|---|---|---|
| Current unit type `inter` | `unitstaytype` of the current unit record = `stepdown/other` → 1; otherwise → 0 | All eICU `unittype` values (Med-Surg ICU, Neuro ICU and 8 types in all) are "standard ICU" |
| C1 = move to the other unit type | The unit records at whole hours k and k+1 differ in `inter` (same definition as MIMIC) | Occurs mainly as "discharge destination SDU → immediately followed by a `stepdown/other` record" |
| C1 = leave the ICU | The ICU stay ends alive, and the discharge destination at the end is **not** SDU, Other ICU or ICU | Destinations Floor, Acute Care/Floor, Telemetry, Home, other hospital, nursing facility and so on are all exits |
| Discharge destination SDU, but no immediately following unit record | Stay ends at T, destination SDU | Row ⌈T⌉ − 1 is recorded as "move to the other unit type"; thereafter **censored** (the patient is still in ICU-level care but no longer observed) |
| Discharge destination Other ICU / ICU, but no immediately following unit record | As above | That row is recorded as "stay"; thereafter censored |
| Death in the ICU | `unitdischargestatus` = Expired in the last record of the stay | D1 event, time = discharge time of that record |

---

## 6. Hourly assessment of the readiness criteria v0.3

The general rules are as in MIMIC: each criterion is assessed at every whole hour k; "a record within the previous X hours" means record time t satisfies t ≤ k < t + X (hours); "ongoing" means the interval [start, end) contains k. `met03` = all six criteria met: respiratory, circulatory (vasopressor), consciousness, metabolic, continuous intravenous antihypertensive, and post-reperfusion monitoring period.

### 6.1 Reconstructing intervals from infusion records (new rule for eICU)

infusionDrug has only the times at which rates were recorded. Each drug class (vasopressors, sedatives, antihypertensives, insulin, hypertonic saline) is handled separately:

1. A valid record = a drug name in that class with rate > 0, or rate empty (ongoing infusion cannot be excluded); a record with rate 0 is a stop.
2. Each valid record covers [t, t + 1 hour).
3. If two valid records of the same class are ≤ 6 hours apart with no rate-0 record between them, the time between them is covered continuously.
4. A rate-0 record ends coverage at its time.

This rule corresponds to Paper 2's rule "rate > 0 (or empty), bridging ≤ 1 window", with the 6-hour windows replaced by hours.

Order intervals in the medication table (`drugstartoffset`–`drugstopoffset`, intravenous route) are used only for vasopressors and sedatives already in the Paper 2 frozen dictionary, in the same way as Paper 2's `16_extract_ctier_with_reviewed_dict.py` (missing start time recorded as 0; if the stop time is missing or not later than the start, only the start time counts).

### 6.2 The criteria

| Criterion | MIMIC rule | eICU rule |
|---|---|---|
| **Respiratory** not met | Invasive ventilation ongoing; or within the previous 6 hours a record of endotracheal tube, high-flow nasal cannula, BiPAP mask or CPAP mask; or within the previous 6 hours a ventilator mode record (except Standby) | (a) a respiratoryCare `ventstartoffset`–`ventendoffset` interval (both present and start < end) is ongoing; (b) within the previous 6 hours: a treatment INVASIVE vent or NON-invasive entry of the Paper 2 frozen dictionary `terms_ventilation_crrt.csv`, a respiratoryCharting vent-setting evidence or NON-invasive label, or respiratoryCare `airwaytype` Oral ETT / Nasal ETT; (c) within the previous 6 hours an oxygen delivery record of any class counted as respiratory support in the Paper 5 frozen dictionary `terms_resp_devices.csv`: invasive ventilation (including A/C mode setting records), non-invasive ventilation, high-flow nasal cannula, **type unknown** (ventilator + CPAP / bilevel / pressure support, interface unknown). All four classes make this criterion not met; the type need not be distinguished. Tracheostomy itself (trach collar, trach mask), venturi mask, high-flow mask, the ambiguous "mask vent" and "HF 40%" with only an oxygen concentration do not count (rule R3 and the reviewer's final opinion) |
| **Circulatory** not met (vasopressor) | Continuous vasopressor infusion (including dobutamine and milrinone) ongoing | The 65 vasoactive drug names in the Paper 2 frozen dictionary `terms_drugs.csv`, interval reconstructed as in 6.1 ongoing |
| **Continuous intravenous antihypertensive** not met | Continuous infusion of nicardipine, clevidipine, labetalol, esmolol or nitroprusside ongoing | Drug names of class "antihypertensive infusion" in the Paper 5 frozen dictionary `terms_drugs.csv`, interval reconstructed as in 6.1 ongoing. Intravenous antihypertensive entries in the treatment table cannot distinguish infusion from bolus and are **not used** |
| **Consciousness** not met | No GCS record within the previous 6 hours; confirmed GCS decline; continuous sedative infusion ongoing; RASS ≥ +3 within the previous 6 hours; a seizure record within the previous 24 hours | See 6.3 |
| **Metabolic** not met | Most recent laboratory result critical (does not recover by ageing, only when a normal result appears); hypertonic saline / mannitol / transfusion within the previous 6 hours; continuous intravenous insulin ongoing | See 6.4 |
| **Post-reperfusion monitoring period** not met | Grades A and B: 24 hours after ICU admission (or from 00:00 of the treatment date if after ICU admission); no rule for grade C | Patients with `reperf` yes whose first reperfusion record (treatment, or conditionally counted infusionDrug) lies between 24 hours before and 72 hours after time zero of the ICU stay are grade B: rows 0–23 not met. If the first record is earlier or later, grade C, no rule. eICU has no grade A |

### 6.3 Consciousness

| Component | eICU rule |
|---|---|
| GCS record | nurseCharting `Eyes`, `Motor`, `Verbal` under `Glasgow coma score`, numeric; for the same time, the last entry. A record counts only if both eye and motor scores are present (same as MIMIC). `GCS Total` alone does not count |
| Whether the verbal score is assessable | eICU has no "not assessable, intubated" value; when intubated the verbal score is often recorded as 1. Rule: if within the previous 6 hours there is a **definite invasive** record (Paper 2 frozen dictionary INVASIVE vent entry, ETT airway, respiratoryCare interval, or class "invasive ventilation" in the Paper 5 frozen dictionary), the verbal score is treated as not assessable. The "type unknown" class in A1 is **not used** here. This is the eICU counterpart of the MIMIC "No Response-ETT" rule |
| GCS unknown | No GCS record within the previous 6 hours → not met (same as MIMIC, not relaxed) |
| Confirmed GCS decline | Same as MIMIC: a fall of ≥ 2 points from the median of the previous 12 hours (≥ 2 records), still lower on a repeat within 6 hours, is confirmed; total score is used when the verbal score is assessable, otherwise eye + motor; not met for 6 hours after confirmation |
| Continuous sedation | The 47 sedative names in the Paper 2 frozen dictionary `terms_drugs.csv`, interval reconstructed as in 6.1 ongoing; medication as in Paper 2 |
| Agitation | In nurseCharting `Sedation Scale/Score/Goal`, the `Sedation Score` at times when `Sedation Scale` = RASS, and the values of the `RASS` label; ≥ +3 → not met for the next 6 hours. SAS, MAAS and Ramsay are not RASS and are not used |
| Seizure | eICU has no time-stamped seizure observations. Rule: **not observable, treated as "no seizure"** (this component is always met), and stated in the results. Neither the diagnosis problem list nor antiepileptic drugs are used |

### 6.4 Metabolic

| Component | eICU rule |
|---|---|
| Laboratory | lab: `sodium` < 125 or > 155; `potassium` < 3.0 or > 6.0; `glucose` < 54 or > 400 (not `bedside glucose`); `pH` < 7.25 or > 7.55; `lactate` ≥ 4; `Hgb` < 7; `platelets x 1000` < 50. Time = `labresultoffset`; for the same time, the most abnormal; if the most recent result is critical, not met until a normal result appears (same as MIMIC). No laboratory test does not block |
| Hypertonic saline, mannitol, transfusion | A record within the previous 6 hours counted in the Paper 5 frozen dictionary `terms_drugs.csv`, `terms_intake_output.csv` or `terms_treatment.csv` (infusionDrug, intakeOutput, treatment). Hypertonic saline limited to 3% and 23.4%; concentration not stated, and 1.8% and 2% sodium chloride, do not count (sensitivity analysis S8). Transfusion limited to red cells, platelets and fresh frozen plasma; blood-loss records, saline accompanying transfusion, cryoprecipitate, cumulative volumes and unspecified products do not count |
| Continuous intravenous insulin | Drug names of class "insulin infusion" in the Paper 5 frozen dictionary `terms_drugs.csv`, interval reconstructed as in 6.1 ongoing; or within the previous 6 hours an entry of class "insulin infusion" in `terms_treatment.csv` (`endocrine|glucose metabolism|insulin|continuous infusion`, `surgery|glucose control|insulin|continuous infusion`) |

### 6.5 Time mapping of each source (review comment 5)

The term review answers only "what treatment is this"; whether the treatment is "being received" in a given hour is decided by the fixed rules below, separately from the terms.

| Source | Time information | Rule |
|---|---|---|
| infusionDrug | Times of rate records | Interval reconstruction of 6.1 (each record covers 1 hour; same class ≤ 6 hours apart continuous; rate 0 stops) |
| medication (only Paper 2's frozen vasopressors and sedatives) | Order start, stop | Order interval, as in Paper 2 |
| respiratoryCare | Ventilation start, end | Interval ongoing (both present and start < end) |
| nurseCharting, respiratoryCharting, respiratoryCare airway | Charting time | The following 6 hours (same as the MIMIC rule for device and mode records) |
| intakeOutput | Charting time | The following 6 hours (same as MIMIC "hypertonic saline, mannitol, transfusion within the previous 6 hours") |
| treatment | Time of entry by staff, no start or end | The following 6 hours; **continuing treatment is not inferred**. Sensitivity analysis S9 uses 12 hours; S10 does not use treatment entries at all |
| lab | Result time | The persistence rule for critical values in 6.4 |

**Duplicate records**: each criterion takes only "met / not met" at each whole hour. If the same treatment comes from several sources or several records within the same hour, it counts once and is not treated as several treatments.

### 6.6 Inputs derived from the criteria (exactly as in MIMIC)

| Input | Definition |
|---|---|
| `met03` | All six criteria met at whole hour k |
| `run_h` | Hours for which the current met / not-met status has lasted |
| `confirmed_now` / `ever_conf` | `met03` and `run_h` ≥ 6 / whether ever confirmed so far |
| `h_since_conf`, `conf_cat` | Hours since first confirmation; categories none, 0–6, 6–24, 24–72, > 72 |
| `exit_ready` | At exit: ever confirmed and currently met = ready; ever confirmed but currently not met = relapsed; never confirmed = never |

---

## 7. Outcomes within the ICU stay, censoring and the primary measure

| Item | Rule |
|---|---|
| Alive ICU exit | See section 5, "leave the ICU" |
| Death in the ICU | See section 5 |
| Censoring | Truncation at 720 hours; stays with discharge destination SDU / Other ICU / ICU and no immediately following record are censored at the end of the stay |
| Primary measure (Brier score for live exit within the next 24 hours) | Patient-landmarks at four landmarks (ICU admission, 24, 48, 72 hours) pooled, as in Paper 4. **Patient-landmarks censored within 24 hours after the landmark do not enter the primary measure**, and their number is reported separately; sensitivity analysis S1 counts SDU destinations as exits, and then there is no such censoring |
| Simulation from 24/48/72 hours | Only patients still in the ICU stay and alive at that landmark, starting from their actual `fstate`, readiness status and unit type (as in Paper 4) |

---

## 8. After ICU exit (P1a, P1b)

With the end of the ICU stay as t₀, the rules are as in MIMIC (simulator plan v1.0, section 2.1):

| Item | eICU rule |
|---|---|
| Entry into the post-exit phase | Alive ICU exit (section 5) and not truncated |
| P1a direct hospital discharge | Hospital discharge time (`hospitaldischargeoffset` converted to the hospital time axis) − t₀ ≤ 1 hour |
| P1b ICU readmission | The next unit record in the same `patienthealthsystemstayid` with admission time > t₀ (ICU stays are already chained, so an immediately following unit change is not counted as readmission). Only units linked in eICU are visible; stated in the limitations |
| P1b in-hospital death | `hospitaldischargestatus` = Expired, time = discharge time |
| P1b hospital discharge | Discharge time (alive) |
| Event allocation, several events in one row, Δ < 0 | As in MIMIC: h = max(0, ⌈Δ⌉ − 1), Δ ≤ 72; death > ICU readmission > discharge; Δ < 0 excluded and counted |
| `hospitaldischargestatus` missing | Not included in P1b evaluation; number reported (1.2% of the whole cohort in the data check) |
| `exit_fstate`, `exit_ready`, `exit_inter`, `log_los`, `after_hours` | Filtered state, readiness status and unit type of the last row at exit; log(max(T, 1)); local clock time of section 2.2 |

---

## 9. Missing data and scope

| Situation | Handling |
|---|---|
| Stroke subtype unspecified | Excluded (1.4) |
| No GCS record for more than 6 hours | Not met (frozen rule, not relaxed); the primary population is already restricted to GCS-eligible hospitals |
| Seizure | Not observable, treated as no seizure |
| High-flow oxygen or non-invasive ventilation without device records | Treated as "not observed" (as for missing measurements in MIMIC), not inferred |
| Hospital does not use infusionDrug | Not in the primary population; the extended population is used only for simulation from ICU admission, which does not need these inputs |
| Laboratory test not measured | Does not block (same as MIMIC) |
| Clock offset uncertain | Rules of section 2.2; sensitivity analysis S2 |
| Weekday unknown | Averaged as in section 2.3 |
| Outside the model's scope | ICU stays beyond 720 hours are not simulated (same as MIMIC); all eICU unit types can be mapped, so no unit is "out of scope" |

---

## 10. Checks allowed before locking (not involving outcomes)

1. Chaining (section 1.2): number of chained unit records and counts by `unitstaytype`.
2. Clock offsets (section 2.2): the offset chosen and L1 distance for each hospital, by region.
3. Comparison of fixed inputs (age, stroke subtype, reperfusion, admission source, first unit type) with the MIMIC development set.
4. Number of records matched by the term lists in the appendix, and new drug names and entries not yet included (names and counts only).
5. Interval reconstruction (6.1): median reconstructed infusion duration for each drug class (infusion duration is not the outcome of any module).

The distributions of condition states and readiness status, and all outcomes, are produced only after locking, together with the results of the frozen models.

---

## 11. Sensitivity analyses related to the mapping

| No. | Content |
|---|---|
| S1 | Discharge destination SDU counted directly as leaving the ICU (the last two C1 classes merged), without chaining `stepdown/other` records |
| S2 | Clock offsets of all hospitals +1 hour and −1 hour (daylight saving time unknown) |
| S3 | All days treated as weekdays, and all as weekend days, as bounds |
| S4 | Times with only `GCS Total` also count as a GCS record (affects only "GCS unknown") |
| S5 | Verbal score used as recorded (not treated as not assessable under invasive ventilation) |
| S6 | Bridging interval of 6.1 changed to 12 hours |
| S7 | Population changed to all patients with specified stroke subtype in the 39 GCS-eligible hospitals (whether or not the hospital uses infusionDrug) |
| S8 | Incomplete or out-of-definition hypertonic saline names interpreted leniently: counting 1.8% / 2% sodium chloride (concentration outside the definition), hypertonic saline without stated concentration (concentration not stated), and `3% (ml/hr)` (solute not stated). The three groups are flagged separately in `s8_reason` of the frozen dictionary, and results are reported by group. S8 tests whether a lenient interpretation of incomplete drug names changes the results, not only the effect of different concentrations of hypertonic saline (review comment) |
| S9 | Duration of effect of treatment entries changed from 6 to 12 hours (review comment 5) |
| S10 | Readiness criteria without any treatment entries (only sources with intervals or device records) |
| S11 | Reperfusion without the infusion-table alteplase source (rule R1) (reviewer's final opinion, item 3) |
| S12 | Reperfusion without mechanical thrombolysis (rule R2) (reviewer's final opinion, item 4) |

Sensitivity analyses are only reported and do not change the conclusion of the primary analysis.

---

## 12. Data governance

eICU-CRD is controlled-access data: individual-level data are not sent to any external AI service, not redistributed, and no data rows are printed in conversations. The code is in `桌面/卒中流程预测MIMIC IV data/10_paper5_eicu_simulator/`, and data paths are read from `data_paths.cfg`.

---

## Appendix A: new terms (reviewed)

**Supplement (v1.1, reviewed and frozen, 11 November 2026)**: the pre-lock check found 10 spellings of hypertonic saline in infusionDrug (HTS, NSS 3%, 3% NA CL, misspellings and so on) that had not entered the review list. It was proposed that 8 count as hypertonic saline, and that `3% (ml/hr)` and `HTS (ml/hr)`, which state neither the drug nor the concentration, not count in the primary analysis but count in S8 (`review_returned/术语补充_v1.1_待审核人确认`, term supplement v1.1 for the reviewer's confirmation). The reviewer agreed, and asked that NSS 3%, 3%Na and 3% Hyertonic keep their explanatory notes and that items 9 and 10 each be flagged with their source of uncertainty. Frozen as `frozen_dictionary_p5_v1.1` (changes recorded in MANIFEST and CHANGELOG). The new-name check of the extraction code was extended to all infusion names containing 3%, 23.4, hypertonic or HTS; with v1.1 it finds none.

**Review result of 11 November 2026**: the reviewer gave "conditional approval". Each comment and rule has been applied line by line in `10_paper5_eicu_simulator/review_returned/termlist_A1–A4_*_DECIDED.csv` (each line has FINAL_DECISION and its basis); lines differing from the automatic proposal are in `changes_*.csv` in the same folder; the 4 items awaiting the reviewer's final confirmation are in `待审核人确认.csv` (items for the reviewer's confirmation). Final opinions on these 4 items (11 November 2026): mask vent does not count; HF 40% does not count; infusion-table alteplase counts conditionally (rule R1); mechanical thrombolysis counts conditionally (rule R2). **Frozen as `frozen_dictionary_p5_v1.0/` (11 November 2026, with MANIFEST and SHA-256); the current version is the supplemented `frozen_dictionary_p5_v1.1/`.** The frozen files prevail; the draft below is kept only as a historical record.

Main revisions: in A1, venturi masks (venti), "off vent" and high-flow masks do not count; about 70 A/C mode setting records count as invasive ventilation; a dozen or so abbreviations of high-flow nasal cannula count; a new class "type unknown" for "ventilator + CPAP / pressure support" counts as respiratory support but is not used to decide whether ventilation is invasive. In A2, hypertonic saline without stated concentration and non-PRBC do not count; alteplase in the infusion table counts conditionally as reperfusion. In A4, reteplase and streptokinase do not count.

The draft before review follows:

The Paper 2 frozen dictionary already covers vasopressors, sedatives, ventilation and CRRT, and these are used unchanged. The following are the parts added in Paper 5. As in Paper 2, an audit script first lists all matched and unmatched names in the cohort with counts, and after clinical review they are frozen as `frozen_dictionary_p5_v1.0/`. Below is the draft drawn up from the data check.

**A1 Oxygen delivery (respiratory criterion (c))**
- nurseCharting `O2 Admin Device` (case-insensitive): ventilator, vent, modes beginning with vent (such as VENT SIMV), ETT, BiPAP, CPAP, BiPAP/CPAP, HFNC, high flow nasal cannula
- respiratoryCharting `O2 Device`: Ventilator, ETT, Bi-PAP, CPAP, High flow nasal cannula, Heated high flow nasal cannula
- respiratoryCharting `Oxygen Delivery Method`: Mechanical ventilator, CPAP
- Not counted: nasal cannula, room air, trach collar / trach mask, venturi mask, non-rebreather, face mask, aerosol mask, High flow mask (MIMIC counts only high-flow nasal cannula)

**A2 infusionDrug drug names**
- Continuous intravenous antihypertensives: names containing nicardipine / Cardene, clevidipine / Cleviprex, labetalol, esmolol / Brevibloc, nitroprusside / Nipride. Not diltiazem or hydralazine (MIMIC does not count them either)
- Insulin: names containing insulin

**A3 Hypertonic saline, mannitol, transfusion**
- Hypertonic saline: infusionDrug names containing "3%" and sodium chloride (such as `3% Sodium Chloride IVF Infused`, `3% NS`) or containing 23.4%; intakeOutput `Hypertonic saline 3%`, `Volume (mL)-sodium chloride (hypertonic) 3 % solution`, `Volume (ml) 3% NaCl`, `3% saline`; treatment containing `hypertonic saline administration` or `hypertonic fluid`
- Mannitol: infusionDrug and intakeOutput names containing mannitol / Osmitrol; intravenous mannitol in medication; treatment containing `|mannitol`
- Transfusion (as in MIMIC, limited to red cells, platelets and plasma, not cryoprecipitate): intakeOutput `pRBCs`, `FFP`, `Platelets`, `Volume-Transfuse red blood cells`, `Volume-Transfuse platelet pheresis`, `Volume-Transfuse plasma`, `Volume (ml)-Transfuse - Leukoreduced Packed RBCs`; infusionDrug `PRBC`, `Volume-Transfuse RBC`; treatment packed red blood cells, platelet concentrate and fresh frozen plasma under `blood product administration`. Not Blood Loss or NS for Blood Administration

**A4 Reperfusion**
- treatment: `neurologic|ICH/ cerebral infarct|thrombolytics` and its entries (alteplase, tenecteplase, mechanical thrombolysis)
- Not counted: alteplase 2 mg in medication (catheter clearance); TPA flush in infusionDrug; thrombolysis entries under cardiovascular and pulmonary vascular paths

---

## Appendix B: items completed before locking (all completed)

1. ~~Audit, clinical review and freezing of new terms~~ (completed 11 November 2026: `07_freeze_term_dictionary.py` → `frozen_dictionary_p5_v1.0/`).
2. ~~Rules R1–R5 and the time rules of section 6.5 written into the extraction code with unit tests~~ (completed 11 November 2026: `10_paper5_eicu_simulator/p5lib.py`, all 40 unit tests passed, `tests/test_p5lib.py`).
2a. ~~Frozen dictionary v1.1 after the reviewer confirmed the 10 supplementary names~~ (completed 11 November 2026: `07b_freeze_term_dictionary_v1_1.py`).
3. ~~Run the checks of section 10 and write the three fixed lists~~ (completed 11 November 2026: `08_prelock_checks.py` → `prelock/`).
4. ~~This table changed to v1.0 and locked~~ (11 November 2026); then the Paper 5 analysis plan is written (using the evaluation measures of the Paper 4 simulator plan, adding only the analysis of between-hospital heterogeneity).

## Revision record

| Version | Date | Content | eICU outcomes seen? |
|---|---|---|---|
| v0.1 | 11 Nov 2026 | First draft, based on the data check | No |
| v0.2 | 11 Nov 2026 | Term review applied: "type unknown" class of respiratory support; verbal-score rule uses only definite invasive records; conditional infusion-table source for reperfusion, reteplase / streptokinase excluded; boundaries of hypertonic saline and transfusion; new section 6.5 on time mapping of each source and duplicate records; new sensitivity analyses S8–S10 | No |
| v0.3 | 11 Nov 2026 | Reviewer's final opinions on the 4 pending terms applied (mask vent, HF 40% not counted; infusion-table alteplase rule R1; mechanical thrombolysis rule R2); new terms frozen as `frozen_dictionary_p5_v1.0`; new sensitivity analyses S11, S12; step for code implementation and unit tests added to Appendix B | No |
| v0.4 | 11 Nov 2026 | Two revisions after the pre-lock checks (no outcome seen): clock offsets in 2.2 use laboratory times of all eICU stays in the hospital (113 hospitals had too few data under the original rule); 10 hypertonic saline spellings added to the frozen dictionary (v1.1, pending the reviewer's confirmation). Fixed lists, extraction code and unit tests completed | No |
| **v1.0** | **11 Nov 2026** | **Locked.** Relative to v0.4: the Paper 5 frozen dictionary changed to v1.1 (10 hypertonic saline names added, agreed by the reviewer); the explanation of S8 rewritten after review, with the three sources of uncertainty flagged separately | **No** |
