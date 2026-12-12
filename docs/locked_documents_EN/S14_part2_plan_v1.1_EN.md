# Supplementary S14. Part 2: model updating based on error diagnosis · Supplementary analysis plan, version 1.1 (locked), with amendment record and the frozen list of non-invasive boundary devices

*English translation of the locked Chinese document `第五篇_第二部分_基于误差诊断的模型更新方案_v1.1.md` (locked 13 November 2026). The Chinese original is the locked version; this translation adds nothing and changes nothing. Version 1.0 is kept permanently and differs only as set out in section 11. "Plan v1.0" in this document means the statistical analysis plan of Part 1 (Supplementary S5); "Paper 2" is our earlier eICU study of condition states.*

*Two items in the text refer to figures from Part 1 that appear in the manuscript: "Table 3" is the post hoc breakdown of the readiness criteria (manuscript Table 3; Supplementary S8). The quality-control table of section 9 is reported in Supplementary S15.*

# Paper 5 · Part 2: model updating based on error diagnosis · Supplementary analysis plan v1.1 (locked, 13 November 2026; revision of v1.0)

Drafted on 13 November 2026; on the same day, the clinical review (section 6) and the plan reviews (sections 6.1 and 6.2) were incorporated. On 13 November 2026 the plan review was passed and the plan locked as v1.0 (content identical to v0.4, kept permanently). On the same day it was revised to v1.1 following findings of the outcome-blind quality control (revision record in section 11). After locking, only coding errors may be corrected, and corrections are recorded in the implementation log; the boundary device list and the code version are frozen at the same time (see appendix).

## 0. Why there is a Part 2, and how it relates to Part 1

Part 1 (analysis plan v1.0, locked, completed) validated the frozen simulator unchanged: no clear difference from GBM; both models predicted too few exits; the error was concentrated **before** patients met the readiness criteria; the coding of respiratory support (S13) and missing GCS were related to this error (post hoc breakdown, Table 3).

Part 2 asks: **after correcting the causes found, can the simulator's predictions improve? Can it outperform a direct model that has also been updated locally?**

Its relation to Part 1 is stated in advance:

1. **The results and conclusions of Part 1 do not change**; Part 2 neither replaces nor modifies Part 1. The manuscript presents the two parts separately, and Part 2 is labelled "model updating designed after the external validation results had been seen".
2. Section 7 of the locked plan states that "no update other than recalibration of intercept and slope is made". Part 2 goes beyond this; it is **new study content**, specified and locked separately by this supplementary plan, and explained in the methods of the manuscript.
3. **Part 2 is not an independent external validation.** The candidate corrections were chosen after the diagnostic results of the 36 hospitals had been seen; evaluation still uses these 36 hospitals, only split into hospital folds with out-of-fold evaluation. The results may therefore be optimistic; this is stated in the limitations. To limit this bias, all candidates are listed once in this plan and are not added to or adjusted after locking, and the results of all candidates are reported.
4. The criterion for an update to count as an "improvement" is fixed in advance (section 5), not decided after seeing the results.

## 1. Data and folds

- Population: the Part 1 primary population, 36 hospitals, 2,911 patients, with the same four landmarks and the same censoring rules.
- Folds: the same 5 hospital folds as the Part 1 model update (plan v1.0, section 7; seed 20261111, stratified by hospital size), not re-split.
- In each fold: any parameter is estimated using only the data of hospitals in the 4 training folds; hospitals of the test fold take no part in any estimation; the complete simulation (1,000 runs) is rerun for patients of the test fold. Out-of-fold predictions of the 5 folds are pooled and evaluated.

## 2. Candidate corrections (listed once, in cumulative order)

Following the review, **input correction and re-estimation are tested separately**: first only the inputs are changed and no parameter is re-estimated (U1a, U1), then re-estimation is done on the corrected inputs (U2, U3). This separates improvement from the input mapping from improvement from re-estimation.

| ID | Correction | Cause addressed (Part 1 finding) | Parameters re-estimated with eICU data? |
|---|---|---|---|
| U1a | **Respiratory-support input correction** (rules in 2.1) | Respiratory support flagged in 55.6% of hours (development period 45.7%); in 32% of stays the only ventilation evidence was ventilator-setting labels | No, inputs only |
| U1 | U1a + **GCS input correction** (rules in 2.2) | GCS not recorded in 15.7% (development period 4.5%) | No, inputs only |
| U2 | U1 + **re-estimation of the readiness modules** (D3a criteria met, D3b criteria lost again): same algorithms, variables, hyperparameters and numbers of iterations as the frozen modules, re-estimating only the parameters and calibrators in training hospitals | In simulation the criteria were met too quickly (77% against 44% within 72 hours), and loss of readiness was too rare (0.035 against 0.064) | Yes, D3a and D3b only |
| U3 | U2 + **re-estimation of the destination module C1** (again parameters only) + intercept and slope recalibration of the other modules as in plan v1.0, section 7 | Exit clock time poorly reproduced (night 48.4% against 26.5%); two condition-state transitions hardly separated patients in eICU | Yes |

- Module structure, variables, algorithms and hyperparameters are not changed; there is no tuning and no new variable.
- If a module has fewer than 50 events in the training hospitals of a fold, it is not updated in that fold, keeps the parameters of the previous level, and this is recorded (as in plan v1.0, section 7).
- Sensitivity analyses (inputs only, no re-estimation): U1 with a GCS window of 12 hours (U1-GCS12); U1a with the 12-hour ventilator-setting rule of v1.0 (U1a-12h). U1a-12h tests the effect of the choice of input rule on the frozen simulator's predictions; it is not used to choose the main analysis, and U2 and U3 are not rerun with it.

### 2.1 Respiratory support (review comments 1a, 1b; plan review comments 1, 2)

**Time information available in eICU (checked, no outcomes involved)**: eICU has no definite extubation record. The ventilation end time in respiratoryCare (`ventendoffset`) is always 0 and cannot be used; treatment has only "weaning" entries, which do not mark when ventilation ended. The end of invasive ventilation can therefore be established only by **later records showing that the patient is no longer on invasive ventilation**.

Definitions:

- **Definite invasive record**: a treatment entry for invasive ventilation; a respiratoryCare airway of endotracheal tube or tracheostomy; an oxygen device record of invasive ventilation.
- **Non-invasive record (end boundary)**: a non-invasive ventilation record (treatment non-invasive entry or respiratoryCharting non-invasive label); or an oxygen device record listed in the **frozen boundary device list** `frozen_boundary_devices_v1.0.csv` (generated by `31_boundary_device_list.py` from the reviewed device vocabulary by keyword rules written in advance, with a reason for each item):
  - Boundary: non-invasive ventilation and high-flow nasal cannula (72 items); items in the "not counted" class identifiable as a non-ventilator oxygen method in use at the time, or no oxygen (130 items, about 73,700 records): nasal cannula, room air, simple / venturi / non-rebreather / aerosol / high-flow masks and face tents, reservoir nasal cannula, trach mask / trach collar, oxygen hood, "off vent". A trach mask or collar only shows that the patient was not receiving invasive ventilation through a ventilator at that time, not that the tracheostomy tube had been removed.
  - Not a boundary (64 items, about 1,040 records): numbers, oxygen concentration or flow only, without a device name; ambiguous entries such as "other" or "none"; manual ventilation (ambu, BVM); entries that may still mean ventilation (MV, vnt, prs support, mask vent); T-tube / T-piece (artificial airway still present); "trach" or "tm" only; high-flow records not confirmable as nasal cannula.
  - These device records come from nursing and respiratory therapy charting in nurseCharting (`O2 Admin Device`) and respiratoryCharting (`O2 Device` and others); they record devices observed in use at the time, not orders. The charting time is not necessarily the exact time of the change in treatment; stated in the limitations.
- Device records of the frozen dictionary class "respiratory support: type unknown (ventilator, interface unknown)" count neither as definite invasive records nor as end boundaries (they still count as respiratory support under the original rules).
- **Invasive period**: from a definite invasive record until the earlier of: 6 hours later (the same time rule as for other records); the first non-invasive record thereafter. Hours within an invasive period are classified as "with definite invasive evidence".

**Order and conflicts**: the times in all these tables (treatment, respiratoryCare, respiratoryCharting, nurseCharting) are offsets to the minute, and are processed in their actual order. When a definite invasive record and a non-invasive record occur in **the same minute**, this is a **conflict**: that definite invasive record does not open an invasive period, and ventilator-setting labels in the same minute are not counted (ventilator-setting labels may not prove invasive ventilation on their own); the existing rules for other sources are unchanged. The number of conflicting records and of hours affected is reported in the quality-control table.

Rules:

1. **Other ventilator-setting labels** (`PEEP`, `Vent Rate`, `Tidal Volume (set)`, `TV/kg IBW`, `Pressure Support`, `Mean Airway Pressure`, `Exhaled TV (patient)`, `Exhaled MV`, `Peak Insp. Pressure`) are judged by **continuous periods** (v1.1):
   - **Opening**: a valid definite invasive record (not in the same minute as a non-invasive record) opens or continues a period.
   - **Continuation**: within a period, a label is counted if it is ≤ 24 hours after the previous valid support record (a definite invasive record or an already counted label) with no non-invasive record between them, and it becomes the new "previous valid support record".
   - **Interruption**: a non-invasive record (end boundary), or a gap of > 24 hours between consecutive valid support records, ends the period; a new definite invasive record is then required to open a new period. Labels before a period opens, or after it is interrupted, are not counted.
   - **Coverage is not filled in automatically**: each valid support record covers only the following 6 hours (cut off by a non-invasive record). The 24 hours decide only whether later labels can continue to support the same period; they **do not** mean that all hours between two records had respiratory support.
   - 24 hours is an exploratory operational threshold, not a validated clinical threshold.
2. **`RR (patient)`, `Total RR`**: do not open or continue a period. They are counted only when the hour in which they are recorded already has definite invasive evidence (covered by a definite invasive record or an already counted label), and they cover only that hour. Under this rule these two labels in effect **never add any hour of respiratory support on their own**.
3. **Stays with any non-invasive record**: none of the above labels is counted. This is the **conservative exclusion rule** from review comment 1a; it may miss labels during true invasive periods in stays that moved from non-invasive to intubation, or from invasive to non-invasive. Excluding by time interval would be a further change and is not adopted in this plan; the numbers of stays and hours excluded are therefore reported in the quality-control table (section 9).
4. Other sources (airway, oxygen devices, treatment entries, non-invasive setting labels) are unchanged.

Note: item 1 of v1.0 required a definite invasive record within the previous 12 hours for a label to be counted; that rule is kept as sensitivity analysis U1a-12h (see below).

### 2.2 GCS (review comments 2a, 2b)

1. **Window of 8 hours**: if there is no GCS record within the previous 8 hours, the neurological criterion is not met (original rule: 6 hours). Eight hours is an exploratory choice, not a validated clinical safety threshold; 12 hours is a sensitivity analysis only.
2. **GCS with total score only**: used only to judge "whether there has been a recent GCS record"; a "confirmed GCS decline" is still judged only from the eye, motor (and assessable verbal) components, and the total score is not used in their place.
3. The other rules for GCS decline are unchanged.

### 2.3 The evaluation sample is fixed (plan review comment 3)

All candidate models (U1a, U1a-12h, U1, U1-GCS12, U2, U3) and comparators use the same patient-landmarks and the same outcome predefined in Part 1: the same 2,911 patients, the same four landmarks (ICU admission, and 24, 48 and 72 hours if still in the ICU and alive), the same censoring rules and outcome definition. Changing the input rules changes only the states and variables needed for prediction (such as whether the readiness criteria are met), **not the patient-landmarks evaluated**. The program checks that each candidate's list of patient-landmarks is identical to Part 1, and stops if not.

## 3. Comparators (fair comparison)

If the simulator is updated with eICU data, the direct model must get the same opportunity:

| Name | Content |
|---|---|
| GBM-U1 | The frozen GBM with inputs corrected as in U1, not re-estimated (compared with U1, to test the effect of input correction on the direct model) |
| **GBM-local** | GBM with the U1-corrected inputs, re-estimated in the training hospitals of each fold (same hyperparameters and numbers of iterations as the frozen GBM, no tuning) |
| Original simulator A, original GBM | Part 1 results, as reference |

## 4. Primary and secondary comparisons

- **Primary measure**: as in Part 1, the Brier score of 24-hour live ICU exit, four landmarks pooled, out-of-fold predictions.
- **Single primary comparison**: **U3 − GBM-local** (the fully updated simulator against the direct model also updated locally). 95% confidence interval from 2,000 hospital-cluster bootstrap samples (seed 20261111).
- **Key secondary comparison: U1 − original simulator A** (whether the original simulator improves by correcting the inputs only, without re-estimating any parameter). Same interval method and decision rule as the primary comparison, reported separately.
- The two questions are answered and presented separately: (1) whether the original simulator can be improved by input correction, from U1a and U1 against original A; (2) whether a locally updated simulator can outperform a locally updated GBM, from U3 against GBM-local. U3 both corrects inputs and re-estimates several modules, and its improvement is not attributed to any single correction.
- **Secondary comparisons** (not used for the main conclusions):
  1. U3 − original simulator A (whether updating improved the simulator itself);
  2. Stepwise contributions: U1a − original A, U1 − U1a, U2 − U1, U3 − U2; effect of input correction on the direct model: GBM-U1 − original GBM;
  3. GBM-local − original GBM;
  4. Whether the Part 1 diagnostic measures improve: predicted exit bias (all, not confirmed, confirmed); proportion first meeting the criteria within 72 hours (simulated against observed); time from confirmation to exit; proportion of night exits; calibration slope and C statistic (24 / 48 / 72 hours); between-hospital prediction intervals.

## 5. Decision rules (fixed in advance)

- "The simulator improved after updating": the upper limit of the 95% CI of U3 − original A < 0.
- "The updated simulator outperforms the equally updated direct model": the upper limit of the 95% CI of U3 − GBM-local < 0; a lower limit > 0 means "worse"; otherwise "no clear difference".
- "Input correction improved the original simulator": the upper limit of the 95% CI of U1 − original A < 0.
- Stepwise comparisons (U1a, U1, U2, U3) compare cumulative candidates, and the change in Brier score at each step is not interpreted as a strict causal contribution.
- Whatever the results, the results of all four candidates (U1a, U1, U2, U3), the sensitivity analyses and the two comparators are reported.

## 6. Clinical review (13 November 2026) and how it was handled

| Question | Reviewer's opinion | Handling in this plan |
|---|---|---|
| 1a Ventilator-setting labels | Agrees to count them only in stays with definite invasive and no non-invasive records, but the basis should be the **time intervals** supported by definite invasive evidence, not the whole stay | 2.1: definite invasive evidence judged at each time; labels require definite invasive evidence within 12 hours |
| 1b `RR (patient)`, `Total RR` | Count conditionally: concurrent definite invasive evidence is required; where this cannot be reliably established, these two labels must not extend ventilation time on their own | 2.1, item 2: counted only when there is definite invasive evidence at the time of the record |
| 2a GCS window | Prefers 8 hours and does not directly approve 12 hours; 8 hours is not a validated clinical safety threshold either; as an adaptation of a prediction model, candidate comparisons may be pre-specified | 2.2: 8 hours in the main analysis; 12 hours only as a sensitivity analysis; the manuscript states that 8 hours is an exploratory choice |
| 2b GCS with total score only | Count conditionally: only as evidence that a record exists, not in place of the components for judging decline | 2.2, item 2 |
| Other | Suggests testing input correction and re-estimation separately | Section 2: U1a and U1 change inputs only; U2 and U3 then re-estimate |
| Other | The Paper 5 v1.0 mapping did not apply the restriction attached during the Paper 2 review, which may have led to over-identification of respiratory support; Part 1 keeps its original results, and this is stated in the discussion and limitations | Part 1 unchanged; discussion and limitations of the manuscript supplemented (section 8) |

The reviewer also noted that the correction of the ventilator-setting mapping has a clear basis in the earlier review and should take priority, whereas relaxing the GCS window is a new modelling choice and cannot be regarded as clinically reasonable merely because records are sparse.

### 6.1 Plan review (13 November 2026, of v0.2) and how it was handled

| Comment | Handling |
|---|---|
| The 12-hour rule may misclassify time after extubation as invasive ventilation; labels must not cross a recorded extubation, end of ventilation or change to non-invasive | 2.1: eICU has no definite extubation record, so the first subsequent non-invasive record is the end boundary; neither the counting nor the coverage of labels crosses this boundary |
| "A definite invasive record within the previous 6 hours" is not quite the same as "definite invasive evidence at the time"; can RR be counted on the strength of a record 6 hours earlier? | 2.1: "invasive period" defined; RR labels count only when the hour itself already has definite invasive evidence, cover only that hour, and do not extend ventilation time |
| Excluding all labels whenever a stay has any non-invasive record may be too strict | 2.1, item 3: kept as a conservative exclusion rule with its limitation stated; the numbers of stays and hours excluded are reported in the quality-control table; not changed to exclusion by time interval after running |
| All candidates must use the same evaluation sample | 2.3: stated, and checked by the program |
| Answer the two questions separately; do not interpret stepwise changes as causal contributions; do not attribute all of U3's improvement to respiratory coding | Sections 4 and 5 |
| Fix an outcome-blind quality-control table before running | Section 9 |

### 6.2 Plan review (13 November 2026, of v0.3) and how it was handled

| Comment | Handling |
|---|---|
| Can all 194 non-invasive device labels serve as evidence that invasive ventilation ended? A trach mask does not mean the tube was removed; it must be confirmed that these are devices in use, not orders or standby | Checked item by item: 130 items are boundaries and 64 are not, with rules and reasons frozen as `frozen_boundary_devices_v1.0.csv`; the meaning of trach masks and the source of the records (nursing / respiratory therapy charting, not orders) are stated; charting time may differ from the time of change, stated in the limitations |
| Priority when invasive and non-invasive records occur in the same hour | Times are to the minute and processed in order; the same minute is a conflict, and labels may not prove invasive ventilation on their own; the quality-control table reports the number of conflicts |
| Lock first, run quality control first, and only then run all candidates | Section 9: quality control completed and reported before any simulation or evaluation |
| A respiratory support proportion under U1a that differs from S13 need not be treated as an error straight away | Stated in section 9 |

## 7. What is not done

- Folds are not re-split, and folds are not chosen by results.
- No parameter is tuned on test folds.
- No candidate correction beyond this plan is added; new problems found while running are recorded in the implementation log and the limitations and left for later studies.
- Part 2 is not called an external validation.

## 8. Presentation in the manuscript

- The title and abstract present both parts: the unchanged external validation (Part 1) and the update based on error diagnosis (Part 2).
- The methods state that Part 2 was designed after the Part 1 results had been seen, locked separately, and is not an independent validation.
- The limitations state that the candidate corrections were chosen from the diagnostic results of the same hospitals, so the evaluation may be optimistic, and that validation in other databases is needed.
- The discussion and limitations state that the Paper 5 v1.0 ventilator-setting mapping did not apply the restriction attached during the Paper 2 clinical review, which may have led to over-identification of respiratory support and affected the readiness criteria; Part 1 is still reported according to the locked v1.0.
- It is stated that the 8-hour GCS window is an exploratory modelling choice, not a validated clinical threshold.

## 9. Quality-control table (generated before running; no outcomes involved)

After re-extracting the hourly inputs and before running any simulation or evaluation, the following quality-control table is generated and saved to confirm that the program applied the pre-specified rules:

1. Share of hours in the primary population classified as having respiratory support: original rule, S13, U1a (v1.1), U1a-12h (v1.0); no "acceptable range" is set for this share;
2. Ventilator-setting records (v1.1 and v1.0 rules separately): total, counted, and reasons for not counting (no open period, > 24 hours since the previous support record, interrupted by a non-invasive record, same-minute conflict, excluded as a non-invasive stay); number of periods; hours actually added by counting `RR (patient)` / `Total RR` (should be 0);
2a. End boundaries: number of device records used as boundaries under the list; number of same-minute conflicts between definite invasive and non-invasive records, and hours affected;
3. Number of stays and hours in which labels were not counted at all because the stay had a non-invasive record;
4. Share of hours without a GCS record: 6 hours (original rule), 8 hours, 12 hours, before and after counting total-score-only records;
5. Share of hours with all readiness criteria met: original rule, U1a, U1, U1-GCS12;
6. Whether each candidate's list of evaluated patient-landmarks is identical to Part 1 (must be identical).

If the share of respiratory-support hours under U1a differs from Part 1's S13 (33.6%), this is not treated as an error: the two rule sets differ (S13 works on whole stays, U1a on time intervals with end boundaries); the source of the difference is explained first, and work then continues.

The quality-control table contains only summary figures and is written into the implementation log. If the RR labels add any hours in item 2, or item 6 is not identical, work stops and the cause is found.

## 10. Estimated run time

U1a, U1 and U1-GCS12 each need re-extraction of hourly inputs (about 0.5 hours) and re-simulation; U2 and U3 need re-estimation in 5 folds plus re-simulation. About 6–8 hours in total, run in the background on the local machine, not at the same time as other memory-intensive tasks.

## 11. Revision record (v1.0 → v1.1)

| Item | Content |
|---|---|
| Time | 13 November 2026, after locking v1.0 and before running any simulation or evaluation |
| Trigger | The outcome-blind quality control required by v1.0 (section 9): the rules were applied correctly (RR added 0 hours; evaluation sample unchanged), but respiratory-support hours under U1a fell to 22.4%; diagnostics showed that definite invasive records were sparse: of 473 relevant stays, 126 had only one definite invasive record, the median time from a ventilator-setting label to the nearest definite invasive record was 20.9 hours, and 63% were > 12 hours. A fixed 12-hour window does not fit the way eICU records data and may miss true invasive ventilation time |
| Basis | The revision rests on the sparseness of definite invasive records and the large number of setting records excluded by the fixed window; that 22.4% is lower than MIMIC does not in itself prove undercounting (hospitals' case mix and clinical practice may differ) |
| Change | Section 2.1, item 1: the fixed 12-hour window changed to continuous periods (opened only by a definite invasive record; continued when consecutive valid support records are ≤ 24 hours apart with no non-invasive record; each record covers only 6 hours, without automatic filling); section 2 adds sensitivity analysis U1a-12h; the quality-control items of section 9 extended accordingly |
| Unchanged | RR labels do not extend periods; handling of same-minute conflicts; exclusion of whole non-invasive stays; GCS rules; candidates, comparators, primary comparison, decision rules, folds |
| Approval | Ping Lei, 13 November 2026 (including the plan reviewer's opinion) |
| Disclosure | This revision was made before outcomes were examined but used information on the distribution of inputs in the study data, and so is not fully independent pre-specification; the manuscript states this. U1a and U1a-12h are not chosen between on the basis of Brier scores |
| Version | v1.0 kept permanently, not overwritten; v1.1 hash recorded separately (appendix) |

## Appendix: file hashes at locking of v1.1 (SHA-256)

The first line is the v1.1 text before this appendix was written.

```
4b3a4d7e81b6b77e48a6862c8f8a9f8fafc325fd341d1547e1cc357d7e74f019  第五篇_第二部分_基于误差诊断的模型更新方案_v1.1.md
e1f63683061bc59d82697c7c331f52a8bf1fada6576b6ef90b641df682c739b4  第五篇_第二部分_基于误差诊断的模型更新方案_v1.0.md
6d736d5ac54b3af6e914240ff8dac0f87e256f9eb109fcb451f987a735094929  frozen_boundary_devices_v1.0.csv
```

---

# Frozen list of non-invasive boundary devices (summary of `frozen_boundary_devices_v1.0.csv`)

The frozen list classifies each of the 368 reviewed oxygen-device values in nurseCharting and respiratoryCharting (fields `O2 Admin Device`, `O2 Device`, `Oxygen Delivery Method` and `Respiratory Device`) as an end boundary of invasive ventilation or not, with a reason. The full item-by-item list contains values taken from eICU records and is shared with the frozen term dictionaries through PhysioNet under credentialed access. Record counts are numbers of charted records in the eICU cohort.

| Frozen dictionary class | Boundary | Reason | Values | Records |
|---|---|---|---|---|
| Non-invasive ventilation | Yes | Non-invasive ventilation / high-flow nasal cannula (non-invasive respiratory support) | 49 | 2,544 |
| High-flow nasal cannula | Yes | As above | 23 | 1,816 |
| Not counted | Yes | Nasal cannula | 23 | 32,191 |
| Not counted | Yes | Room air (no oxygen) | 31 | 33,521 |
| Not counted | Yes | Trach mask / trach collar | 7 | 4,023 |
| Not counted | Yes | Venturi mask | 10 | 1,370 |
| Not counted | Yes | Non-rebreather mask | 12 | 972 |
| Not counted | Yes | Aerosol mask / face tent | 19 | 839 |
| Not counted | Yes | Reservoir nasal cannula | 10 | 417 |
| Not counted | Yes | Simple face mask | 15 | 353 |
| Not counted | Yes | High-flow mask (non-invasive mask oxygen, distinct from high-flow nasal cannula) | 1 | 20 |
| Not counted | Yes | Oxygen hood | 1 | 1 |
| Not counted | Yes | Off the ventilator | 1 | 1 |
| Not counted | No | Ambiguous meaning | 7 | 558 |
| Not counted | No | Numbers, oxygen concentration or flow only, no device name | 33 | 373 |
| Not counted | No | T-tube: artificial airway still present | 5 | 33 |
| Not counted | No | May still be ventilation | 6 | 32 |
| Not counted | No | "Trach" only, without mask or collar | 5 | 25 |
| Not counted | No | Manual ventilation | 5 | 13 |
| Not counted | No | High flow, but not confirmable as nasal cannula | 3 | 5 |
| Invasive ventilation | No | Invasive or unknown-type respiratory support, not a boundary | 89 | 53,330 |
| Ventilator, interface unknown | No | As above | 13 | 101 |

In total, 202 values are boundaries (72 non-invasive ventilation or high-flow nasal cannula values, and 130 values of the "not counted" class covering 73,708 records) and 166 are not (64 values of the "not counted" class covering 1,039 records, and 102 invasive or unknown-type values).
