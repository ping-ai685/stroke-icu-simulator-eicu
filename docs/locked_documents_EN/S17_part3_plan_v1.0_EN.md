# Supplementary S17. Part 3: does more data make the models more accurate? · Supplementary analysis plan, version 1.0 (locked), with the outcome-blind input check (Part 3a)

*English translation of the locked Chinese document `第五篇_第三部分_数据量与模型学习方案_v1.0.md` (locked 14 November 2026) and of the Part 3a report `第五篇_第三部分a_输入核实报告_2026-11-14.md`. The Chinese originals are the authoritative versions; this translation adds nothing and changes nothing, with two exceptions of wording only: hospital identifiers are withheld, as elsewhere in this supplement; and the sentences in which the plan rules out claims of models that learn by themselves after deployment are paraphrased without naming those terms. "Part 1", "Part 2" and "Part 3" are the three parts of this study; "Paper 2" is our earlier eICU study of condition states. "Supplementary report S6" refers to Supplementary S6 of this study.*

# Paper 5 · Part 3: does adding more data make the models more accurate? · Supplementary analysis plan v1.0 (locked, 14 November 2026; content identical to v0.5, with the locking record of section 11 added)

## 0. Why there is a Part 3

Paper 5 answers two questions:

1. **Can the simulator be used in other hospitals?** This is answered by Part 1 (unchanged validation of the frozen models) and Part 2 (correcting two inputs and re-estimating in held-out hospitals); the conclusions rest on the formal results of the locked analyses of those two parts, which this plan neither restates nor takes as a premise. The design of Part 3 does not depend on whether Part 2 "improved" anything: whatever the Part 2 results, Part 3 answers only the second question.
2. **Does adding more data make the models more accurate?** Neither earlier part tested this: Part 1 does not learn from eICU; Part 2 re-estimated only some modules on some eICU hospitals, never trained on MIMIC and eICU together, and did not change the amount of data. Part 3 is designed to answer this question.

The premise is "a solid foundation": every input used for learning has been checked. Part 3 therefore has two steps: first 3a (checking inputs without looking at outcomes), then, after locking, 3b (learning curves under data expansion).

**What Part 3 tests and does not test.** Part 3 tests "pre-specified batch retraining": re-estimating the models once on fixed training data and evaluating them in held-out hospitals, to describe learning curves under data expansion (the ability to learn from additional data). It does not test whether a model can update itself automatically, continuously and safely after clinical deployment, and the manuscript does not describe the models as learning by themselves or continuously.

Relation to the earlier parts: Part 3 was designed after the results of Parts 1 and 2 had been seen and is not an independent validation; the results of Parts 1 and 2 are reported according to their own locked plans and do not change because of Part 3.

## 1. Part 3a: checking the remaining inputs (without looking at any outcome)

Part 2 checked only respiratory support and GCS. The other inputs had only been compared as proportions and had not been checked item by item. 3a is completed before any Part 3 outcome is computed, looking only at input distributions, term lists and recording patterns.

| Input | Current issue | Checking method (without outcomes) |
|---|---|---|
| Local clock time | Time offset inferred from blood-draw patterns; simulated night exits 48.4% against 26.5% observed (seen in Part 1, disclosed as such) | Check the offsets with other records unrelated to outcomes: daily patterns of nursing assessments, GCS records and drug administration times; compare with the same patterns in MIMIC; list the inferred offset and the result of the check for each hospital |
| Weekday | Not available in eICU; assigned at random | Cannot be checked; kept as is, listed as a limitation |
| Sedation, metabolic, vasopressor, intravenous antihypertensive, 24 hours after reperfusion | Only hourly proportions compared | Compare components with MIMIC item by item; spot-check the most frequent values in the term lists; confirmation by the clinical reviewer |
| Inputs of the destination module (unit type, admission source) | Not checked | Check the correspondence of eICU unit types with MIMIC categories |

Rules:
- Any correction may be based only on input distributions and terms, with the reason stated, confirmed by the clinical reviewer, and then locked as input version v1.2 (Part 2's v1.1 kept permanently).
- A correction of clock time relates to the difference in night exits, which was seen in the Part 1 outcomes. This is disclosed in the manuscript.
- If 3a finds no input needing correction, 3b uses the v1.1 inputs directly (that is, the inputs of U1).

### 1.1 3a results and handling (14 November 2026; report: `05_结果/第五篇_第三部分a_输入核实报告_2026-11-14.md`, translated below; review: 3a passed)

No input-mapping error was found. Handling of each item:

| Issue | Main analysis | Sensitivity analysis |
|---|---|---|
| Local clock time: can be checked only to ±1 hour; for 7 hospitals in the West and 1 with unknown region, both markers agree on −8 (locked −7) | Locked offsets kept. Current evidence is insufficient to establish a systematic one-hour error | S-b: offsets of these 8 hospitals changed to −8 |
| One hospital [ID withheld]: GCS entries have almost no values (99.4% of hours classified as GCS not recorded) | Hospital kept. The pre-set inclusion rule is not changed after the fact because of data quality | S-a: this hospital excluded |
| Seizures: not observable in eICU | Frozen mapping kept; the manuscript states "not observable", which cannot be interpreted as truly no seizures | — |
| Admission source: direct 18.2% against 7.2% in MIMIC, in particular Other Hospital classified as direct | Pending clinical review (see 1.2) | — |
| GCS in physicalExam | Not used as an hourly source for now, pending clinical review | — |

### 1.2 Clinical review comments that must be handled before locking

- The 3a report and this plan are sent together to the clinical reviewer. Comments are handled one by one before 3b is locked.
- If the reviewer considers a mapping unreasonable (in particular the classification of Other Hospital), it is revised before any Part 3 outcome is examined, with the reason stated, refrozen as input version v1.2 (v1.1 kept permanently), and the affected quality control is redone. Nothing is changed after running.
- If the reviewer agrees with the current mapping, 3b uses the v1.1 inputs, and this is stated in the locking record.

## 2. Part 3b: learning curves under data expansion

### 2.1 Test hospitals

The same 5 eICU hospital folds as in Parts 1 and 2. The test hospitals of each fold are used only for evaluation and never enter any training in that fold. The evaluation sample is the same as in Part 1 (8,340 patient-landmarks; those censored within 24 hours are not included).

### 2.2 Training data

| Group | Training data | Question answered |
|---|---|---|
| Group 1: MIMIC only, increasing patients | 25%, 50% and 100% of the MIMIC development data (sampled by patient, fixed seed, nested) | Does more data from the same single hospital make predictions in other hospitals more accurate? |
| Group 2a: MIMIC + eICU, hospitals added in batches | MIMIC 100% + 25%, 50%, 75% and 100% of the fold's eICU training hospitals (whole hospitals added; the order of addition fixed once in advance with a fixed seed and not changed; nested) | How do predictions change as data from more hospitals are added (patients and hospitals increasing together)? |
| Group 2b: MIMIC + eICU, hospitals fixed, patients increasing | MIMIC 100% + **all** eICU training hospitals of the fold, with 25%, 50%, 75% and 100% of patients sampled in each hospital (stratified by hospital, fixed seed, nested) | How do predictions change as patients increase while the hospitals stay the same? |
| Group 3: eICU only | 100% of the fold's eICU training hospitals | Separates "more data" from "data from the same database" |

The 100% points of groups 2a and 2b are the same training set. At 25%, 50% and 75%, the numbers of eICU patients in the two groups are similar and they differ mainly in the number of hospitals: 2a has all patients of some hospitals, 2b some patients of all hospitals. Comparing the two separates "more patients" from "more hospitals". Differences between the two groups are descriptive only; because hospitals differ in size, the numbers of patients at the same percentage are not exactly equal, and the actual numbers of patients and hospitals are listed point by point.

### 2.2a Reference models: frozen and retrained models kept apart

"Group 1 at 100%" is not the same model as the frozen model. The Part 1 rebuild check showed that, when rebuilt with the same code and data, the coefficients of two L2 modules (D2 from current states 0 and 3) differed from the frozen files by up to 0.00035 (largest module prediction difference 1.0 × 10⁻⁵), so Part 1 wrote the frozen coefficients back after rebuilding (Supplementary report S6). Therefore:

- **Frozen model A (U1 inputs)**: U1 of Part 2, reported as is, not retrained.
- **MIMIC-retrained model R0**: retrained on 100% of the MIMIC development data with the same Part 3 training procedure (exactly the same code, input mapping, state definitions, data processing and seeds as all other training points).
- **Reproduction check (before any eICU evaluation)**: compare each module's parameters of R0 with the frozen model, the GBM model text, and module predictions on the MIMIC temporal validation set. Report the largest difference module by module.
- Decision rule: all comparisons between training points use **R0** as reference (same procedure, differing only in training data); frozen model A is listed only as a reference linking to Parts 1 and 2. If the reproduction check shows a difference between R0 and the frozen model beyond the range seen in the Part 1 rebuild check (largest module prediction difference > 10⁻⁴ for any module), stop and find the cause first, without proceeding to 3b.

### 2.3 What is re-estimated at each training point

- **Simulator:** all modules (D1, D2-0, D2 by state, D3a, D3b, C1, P1a, P1b) are re-estimated on that training data. Algorithms, model types and hyperparameters are fixed as selected at development (sel_fitted); no model is reselected. The condition states (hidden Markov model) stay frozen, because they define the states themselves.
- **GBM:** re-estimated on the same training data, with formula, hyperparameters and numbers of iterations fixed as at development.
- **Inheritance of parameters when a module has too few events (decided per module and fold).** If the rarest class of a module has fewer than 50 events in the training data of a training point (fold), the module is not re-estimated at that point and inherits parameters as in the table below; all other modules are re-estimated as usual.

  | Group | Source of inherited parameters |
  |---|---|
  | R0 | Not applicable (100% of the MIMIC development data; if any module has fewer than 50, stop and find the cause, since the same data were used at freezing) |
  | Group 1 (25%, 50%) | The next smaller training point in the group; the first point (25%) inherits R0. That is, 25% inherits R0 and 50% inherits 25% (if 25% itself is inherited, both are R0) |
  | Group 2a (25%, 50%, 75%, 100%) | The next smaller training point of the same fold in the group; the first point (25%) inherits R0 |
  | Group 2b (25%, 50%, 75%) | The next smaller training point of the same fold in the group; the first point (25%) inherits R0. Never inherits from group 2a |
  | Group 3 (eICU only) | May inherit R0. Every module and fold where inheritance occurs is listed; if any module inherits, the point is called in the report "mainly eICU, with individual modules keeping MIMIC-retrained parameters", not a strictly eICU-only model (approved by Ping Lei, 14 November 2026) |

  - What is inherited is the parameters themselves (the module's fitted result), not training data; after inheritance, nothing is recalibrated on the new training point's data.
  - In the pre-run quality control, the number of events in the rarest class is listed point by point, fold by fold and module by module from the training data, marking where inheritance will occur (using only event counts in the training data, not test hospitals, and computing no evaluation measure). The actual inheritance is reported after running, and the two must agree.
  - The inheritance rules are not adjusted according to results; no training point is dropped or replaced because of inheritance.
- eICU has no weekdays: training patient-landmarks are assigned random starting weekdays with a fixed seed, as in Part 2.

### 2.4 Primary and secondary comparisons (fixed in advance)

The primary measure is the same as in Part 1: the 24-hour live exit Brier score, with 2,000 hospital-cluster bootstrap samples (seed 20261111), and the same decision rule as Part 1 (a clear difference only if the interval excludes 0).

| Category | Comparison | Answers |
|---|---|---|
| Primary comparison 1 | Simulator (group 2, 100%) − simulator R0 | Whether the simulator is more accurate in held-out hospitals after all data of the eICU training hospitals are added to MIMIC |
| Primary comparison 2 | Simulator (group 2, 100%) − GBM (group 2, 100%) | Which is more accurate on the same training data, the simulator or the direct model |
| Secondary | Groups 2a and 2b at 25%, 50% and 75%, for the simulator and GBM separately | Whether improvement follows mainly the number of hospitals or of patients (descriptive) |
| **Key secondary** | **Relative learning gain Δ = (B_simulator,all − B_simulator,R0) − (B_GBM,all − B_GBM,R0)** | Which of the simulator and GBM gains more from the added data (see below) |
| Reference | R0 − frozen model A (U1 inputs) | The difference caused by the retraining procedure itself, linking to Parts 1 and 2 |
| Secondary | Learning curves: Brier score, calibration slope and C statistic at each training point (one curve each for the simulator and GBM, drawn separately for groups 1, 2a and 2b) | How they change as data increase, and whether the two change differently |
| Secondary | Group 3 − group 2a (100%), once for the simulator and once for GBM | Comparison of two training schemes (mainly eICU against MIMIC plus eICU); no claim to fully isolate the effect of the data source |
| Secondary | Between the points of group 1 | Whether adding data from a single hospital alone helps |
| Diagnostic | Brier score and calibration at 48 / 72 hours; cumulative incidence of first meeting the readiness criteria; time from meeting the criteria to exit; proportion of night exits; distance between length-of-stay distributions; ICU death | Whether the path measures in which the simulator is strong improve with more data |

The two primary comparisons are judged separately and are not combined into one conclusion.

**Relative learning gain (key secondary comparison).** Δ = (B_simulator,all − B_simulator,R0) − (B_GBM,all − B_GBM,R0), where B is the 24-hour live exit Brier score (lower is better) and "all" means 100% of group 2a. Δ < 0 means the simulator gained more improvement from the added data; Δ > 0 means GBM gained more; a 95% confidence interval containing 0 means there is not enough evidence to judge which model gained more. The interval is computed from 2,000 hospital-cluster bootstrap samples (seed 20261111): in each resample, the four Brier scores and Δ are computed together on the same set of hospitals, preserving the pairing, rather than subtracting the four separate confidence intervals. No model training or simulation is added.

Learning curves are descriptive only, and trends are not tested. Changes in group 2a include increases in both patients and hospitals and are not attributed to data volume alone; only changes in group 2b (hospitals fixed) can be described as "changes as the number of patients increases", and even these are not interpreted causally.

### 2.4a Sensitivity analyses S-a and S-b (scope fixed in advance)

| | Content | Scope |
|---|---|---|
| S-a | Exclude one hospital [ID withheld] (35 patients) | Only at 100% of group 2a (the complete-data training point) and its references R0 and GBM (group 2a 100% and R0). The hospital is excluded from both training and evaluation; R0 is trained only on MIMIC, so only its evaluation sample is affected |
| S-b | Clock offsets of the 7 hospitals in the West and the 1 with unknown region changed to −8 | Same scope. Training and evaluation inputs of the hospitals concerned both use the new offset (hourly clock blocks and local clock time at admission recomputed with the new offset; weekdays still random); for R0, only evaluation inputs are affected |

- Each sensitivity analysis reports the two primary comparisons, the relative learning gain Δ, and the difference from the main analysis.
- Both serve only to test whether the conclusions depend on these two inputs; they are not used to reselect the rules of the main analysis, and the main analysis is not changed according to their results.
- They are not repeated at the other 10 training points.

### 2.5 What is not done

- Model types or hyperparameters are not reselected (if more data call for more complex models, this is listed as a limitation and next step).
- Inputs, training points or comparisons are not changed after Part 3 outcomes have been seen.
- Training-data combinations are not selected by Brier score.
- No causal interpretation is made and no recommendation on transfer timing is given.
- No claim is made that the models learn by themselves or continuously; only learning curves under pre-specified batch retraining are reported.

## 3. Pre-run quality control (no outcomes involved)

- MIMIC and eICU patient identifiers do not overlap (preliminary check on 14 November 2026: no overlap in any of the six tables); columns are consistent after merging.
- Numbers of patients and hospitals at each training point, and the number of events in the rarest class of each module.
- Test hospitals never appear in the corresponding training set (program assertion).
- The evaluation sample is identical to Part 1 (program assertion).
- Reproduction check of R0 against the frozen model (section 2.2a), written into the quality-control table; stop if not passed.
- The order in which group 2a adds hospitals and the patient sampling of group 2b are generated and archived before running (identifiers and counts only, no outcomes) and not changed afterwards.
- Numbers of patients and hospitals listed for each training point; patients of groups 2a and 2b at the same percentage shown side by side.
- **Case mix of training sets**: for each training point and fold, report age (median and quartiles), stroke subtype mix, proportion with a neuro ICU as first unit, hospital size (median and range of patients per hospital), and the actual numbers of patients and hospitals. Used only to interpret differences between groups 2a and 2b; not used to adjust the order of hospital addition, resample, or select training points after the fact.

## 4. Estimated run time

Eleven simulator training points (R0; group 1: 25%, 50%; group 2a: 25%, 50%, 75%, 100%; group 2b: 25%, 50%, 75%; group 3: 100%). Groups 2a, 2b and 3 are trained separately in each of 5 folds; R0 and group 1 are trained once but still evaluated by fold. Each simulation runs 1,000 times; at the speed of Part 2, about 16–22 hours in total, GBM about 2 hours, run over two nights. Sensitivity analyses S-a and S-b about 2 hours each (5 folds of the complete-data point plus evaluation of the references). The computer is kept awake, and no other memory-intensive task is run at the same time.

## 5. Presentation in the manuscript

- Paper 5 becomes three parts: unchanged external validation; input correction; learning curves under data expansion. The terms used are "ability to learn from additional data" or "learning curves under data expansion", not terms implying that the models learn by themselves. Title, abstract and conclusions are rewritten for three parts; the exact wording is decided after the results are available.
- The methods state that Part 3 was designed after the results of Parts 1 and 2 had been seen and was locked separately.
- Limitations: test hospitals and eICU training hospitals come from the same database (2014–2015), so improvement in group 2 may partly come from "being more like the test hospitals", which group 3 partly separates; in group 2a, patients and hospitals increase together, which group 2b partly separates; hyperparameters are fixed; this is pre-specified batch retraining, not learning by the models themselves after deployment.

## 6. Decisions taken (review comments, 14 November 2026)

1. 3a first; 3b after locking.
2. Group 1 is kept.
3. The order in which group 2a adds hospitals is fixed once in advance with a fixed seed (one order); several orders are not repeated.
4. This plan and the 3a results are sent to the clinical reviewer.
5. 3a passed (14 November 2026); clock time and the hospital without usable GCS values are unchanged in the main analysis, each with a sensitivity analysis; the scope of 3a is not extended further, and the learning curves are not redesigned.

## 7. Revisions (v0.1 → v0.2, following review)

| Review comment | v0.1 | v0.2 |
|---|---|---|
| 1. Data volume and hospital source mixed together | Group 2 only added hospitals in batches | Kept as group 2a; new group 2b (all training hospitals fixed, patients increasing by percentage); changes in group 2a not attributed to data volume alone |
| 2. Group 1 at 100% is not necessarily the frozen model | Written as "group 1 at 100% is the frozen model itself" | Deleted; frozen model A and MIMIC-retrained model R0 distinguished; reproduction check before running, stop if not passed; comparisons between training points use R0 as reference |
| 3. Better performance is not models learning by themselves | Learning by the model itself stated as the aim of the test | States explicitly that only pre-specified batch retraining is tested; wording changed to "ability to learn from additional data / learning curves under data expansion"; "what is not done" adds that no claim is made that the models learn by themselves or continuously |
| Part 2 conclusions cannot be a premise | Section 0 restated the Part 2 conclusions | Section 0 changed to "the conclusions rest on the formal results of the locked analyses"; the design of Part 3 does not depend on the Part 2 results |
| The four other decisions | To be decided | Written into section 6 following review |

## 8. Revisions (v0.2 → v0.3, 14 November 2026, both additions approved in review)

| Addition | Content |
|---|---|
| 1. Relative learning gain | New key secondary comparison Δ (section 2.4); interval computed in pairs by hospital-cluster bootstrap; the two primary comparisons unchanged; no training or simulation added |
| 2. Case mix of training sets | The quality-control table reports age, stroke subtype, neuro ICU proportion, hospital size, numbers of patients and hospitals for each training point (section 3); not used for adjustment after the fact |

Order of work (review comment): 3a first (checking only input terms, mappings, distributions and timing patterns of records); v0.3 sent to the clinical reviewer together with the 3a results; whether to lock 3b decided only after review; no Part 3 model training or outcome evaluation before locking.

## 9. Revisions (v0.3 → v0.4, 14 November 2026, following review)

| Content | v0.4 |
|---|---|
| 3a results and handling | New section 1.1: main analysis keeps clock offsets and the hospital without usable GCS values; seizures stated as not observable; admission source and physicalExam GCS pending clinical review |
| Conditions before locking | New section 1.2: clinical review comments handled before locking; if a mapping must be revised, it is revised and refrozen as v1.2 first, then the plan is locked |
| Sensitivity analyses | New section 2.4a: S-a (excluding the hospital without usable GCS values) and S-b (offset −8 in 8 hospitals), carried out only at 100% of group 2a and the R0 and GBM references; not used to reselect the rules of the main analysis |
| Estimated run time | S-a and S-b about 2 hours each added |

## 10. Revisions (v0.4 → v0.5, 14 November 2026, following methodological review)

| Content | v0.5 |
|---|---|
| Inheritance of parameters for modules with too few events (section 2.3) | "Previous training point" changed to a fixed source per group: groups 1, 2a and 2b inherit from the next smaller point in the group, the first point from R0; group 2b never inherits from 2a; group 3 may inherit R0 and is then not called a strictly eICU-only model; expected inheritance listed before running and checked after |
| Interpretation of group 3 (section 2.4) | Group 3 − group 2a (100%) interpreted as a comparison of training schemes, without claiming to fully isolate the effect of the data source (review comment, 14 November 2026) |
| Other | Unchanged |

## 11. Locking record (14 November 2026)

| Item | Content |
|---|---|
| Methodological review | v0.5 approved methodologically, with no further changes requested; methodological review closed (14 November 2026) |
| Clinical review | The three questions of the review document `10_paper5_eicu_simulator/review/PART3A_INPUT_CHECK_FOR_REVIEW`. Ping Lei relayed: "the reviewer has confirmed; entirely correct" (14 November 2026). That is: (1) eICU Other Hospital and Direct Admit classified as direct, kept; (2) the hospital without usable GCS values kept in the main analysis, with its exclusion as sensitivity analysis S-a; (3) GCS from physicalExam not used as an hourly source |
| Input version | No mapping revision needed; 3b uses the Part 2 v1.1 inputs (the inputs of U1); no v1.2 is produced |
| Order of work (approved by Ping Lei) | Pre-run quality control (R0 reproduction check, expected inheritance, case mix) → small-sample test → formal run (over two nights) |
| Status before locking | No Part 3 model training or outcome evaluation had been done |
| Version | v0.1–v0.5 kept; v1.0 read-only, hashes below |

## Appendix: file hashes at locking of v1.0 (SHA-256)

The first line is the v1.0 text before this appendix was written; the others are input files used by 3b (`10_paper5_eicu_simulator/`).

```
054c67d498d734c6fc1201de51b5ed122d297e72bbc15625744b224691d9e5d6  第五篇_第三部分_数据量与模型学习方案_v1.0.md
07fbe8a051b92d22c5c66b4e61c607d1c84f0d77b3111870f13769f706146513  work/hourly_components.pkl
8009cb431bb0d89f76a1c3399887927ec8496289c27e1fa7f868d32ef04f5881  work_var/P2_U1/v1_hourly.pkl
4a4f20d25aa56e8087f7a2783b5315862281ffdb44fffcc2dab2406f2668e153  prelock/固定名单_医院钟点偏移.csv
6d736d5ac54b3af6e914240ff8dac0f87e256f9eb109fcb451f987a735094929  frozen_boundary_devices_v1.0.csv
```

---

# Part 3a: report on checking the remaining inputs (14 November 2026, without looking at any outcome)

Basis: Part 3 plan v0.3, section 1. Only input terms, mappings, distributions and timing patterns of records were used; no Part 3 outcome was computed, and exit times and deaths were not used.
Scripts: `36_part3a_clock.py`, `37_part3a_inputs.py`, `38_part3a_mimic_gcs_clock.py` (`10_paper5_eicu_simulator/`). Summary tables: `audit/t36_*.csv`, `audit/t37_*.csv`, `audit/t38_*.csv`.
Population: primary population (36 hospitals, 2,911 patients); inputs are Part 2 v1.1 (the inputs of U1); comparator is the MIMIC-IV development period (≤2016).

## Conclusion (in one sentence)

**No input-mapping error requiring change was found.** Two issues need the clinical reviewer's judgement: one hospital has almost no usable GCS values; clock time can be checked only to ±1 hour. It is proposed that the main-analysis inputs of 3b stay at v1.1, and that these two issues become pre-specified sensitivity analyses (see section 5).

## 1 Local clock time

**Method.** The locked offsets were inferred from the clock times of laboratory blood draws, with candidates only within the region's time zones (±1 hour, corresponding to daylight saving time). This check used two independent kinds of records, unrelated to laboratory tests and to outcomes: times of GCS records and times of order entry. With Northeast hospitals (offset fixed at −5) as reference, the best offset for each hospital was chosen by the same method as at locking; MIMIC-IV (Boston) clock times of GCS records and laboratory tests served as an external reference.

**Results.**

| Region | Hospitals | Both markers agree with the locked offset | Both markers agree on another offset | Markers contradict each other |
|---|---|---|---|---|
| Northeast | 4 | 4 | 0 | 0 |
| South | 11 | 6 | 1 | 4 |
| Midwest | 13 | 3 | 2 | 8 |
| West | 7 | 0 | 6 (all pointing to −8; locked −7) | 1 |
| Region unknown | 1 | 0 | 1 (pointing to −8; locked −7) | 0 |

In 13 hospitals, both markers could be assessed and both agreed with the locked offset.

**Interpretation.** Both markers are influenced by each hospital's working habits and cannot be precise to 1 hour:
- GCS is usually recorded every 2 hours. The MIMIC reference shows that the L1 distance alternates between odd and even shifts (for example, shifting the Northeast reference by 0 / ±1 / ±2 hours gives 0.691 / 0.514–0.609 / 0.691), reflecting whether each hospital records at odd or even hours, not the time offset. Western hospitals are closest to MIMIC GCS clock times under the locked offset (0.456; shifted ±1 hour, 1.09–1.10), the opposite of the conclusion given by the Northeast reference.
- Order entry is influenced by ward-round times; for Western hospitals, the best of all offsets from −9 to −3 was mostly −9, outside any time zone, showing that it reflects the working rhythm, not the clock.
- External check of laboratory clock times: eICU Northeast laboratory clock times are closest to MIMIC when shifted by −6 (0.268; 0.388 at −5), which may likewise reflect different blood-draw habits.

**Judgement.** Current records cannot verify the time offset more precisely than ±1 hour; there is no evidence that the locked offsets are wrong by more than 1 hour. Part 1 already has a ±1-hour sensitivity analysis (S2). The difference in night exits seen in Part 1 is about 22 percentage points; a one-hour offset moves only 1 hour at each end of the night period, and is inferred to be insufficient to explain this difference on its own (this is reasoning, not tested with outcomes).

## 2 Remaining readiness criteria (share of ICU hours, eICU against the MIMIC development period)

Screening rule (written in advance, used only to highlight items): ratio > 1.5 or < 0.67, and absolute difference ≥ 2 percentage points.

| Criterion not met | eICU (%) | MIMIC (%) | Ratio | eICU hospital median (range) | Screen |
|---|---|---|---|---|---|
| Respiratory support (U1) | 29.8 | 45.7 | 0.65 | 29.6 (10.6–68.1) | Flagged |
| Vasopressor infusion | 7.4 | 10.8 | 0.69 | 6.5 (0.6–29.2) | — |
| Intravenous antihypertensive infusion | 9.0 | 7.3 | 1.23 | 6.9 (0.4–31.3) | — |
| Within 24 hours of reperfusion | 3.8 | 3.1 | 1.23 | 4.0 (0.8–13.9) | — |
| Metabolic abnormality or treatment | 18.3 | 13.4 | 1.37 | 15.4 (1.8–53.1) | — |
| Continuous sedation | 19.9 | 18.3 | 1.09 | 19.6 (2.6–47.3) | — |
| RASS agitation | 0.2 | 0.7 | 0.34 | 0.0 (0.0–0.9) | — |
| Seizure | 0.0 | 1.0 | 0 | 0.0 | — (see below) |
| Confirmed GCS decline | 3.5 | 5.5 | 0.64 | 3.6 (0.0–9.1) | — |
| GCS not recorded (eICU 8 hours; MIMIC 6 hours) | 11.0 | 4.5 | 2.45 | 6.9 (0.4–99.4) | Flagged |
| GCS not recorded (eICU 8 hours; MIMIC 8 hours) | 11.0 | 3.3 | 3.32 | As above | Flagged |
| All six met (U1) | 40.9 | 37.0 | — | — | — |

Hospitals: the 28 with ≥ 20 patients. Components of the eICU metabolic criterion: abnormal laboratory results 7.7%, events (such as transfusion, hypertonic saline, mannitol) 6.3%, insulin infusion 7.4% (MIMIC has only the combined value).

*Translator's note: the row "RASS agitation" translates "RASS 深镇静" (literally "RASS deep sedation") as it appears in the original; under the mapping table (S2, section 6.3) this component is RASS ≥ +3.*

**Item by item.**
- **Respiratory support.** After the Part 2 correction it is lower than in the MIMIC development period (29.8% against 45.7%) but close to MIMIC 2017–2019 (27.7%). Being lower than MIMIC does not in itself prove undercounting (already recorded at the Part 2 revision). No further change is proposed.
- **GCS not recorded.** Concentrated in a few hospitals. **One hospital [ID withheld] (35 patients) has 99.4% of hours classified as GCS not recorded**: it has GCS entries in nurseCharting, but almost none have values (numeric records make up only 0.2% of the eye, verbal and motor entries). This is not a mapping error but essentially missing GCS values in that hospital. It passed the locked rule for primary hospitals (taken from Paper 2's "GCS charting coverage" criterion), possibly because that criterion counts entries rather than values. The other hospitals with high shares of GCS not recorded (32–36%) also have a few GCS records in the physicalExam table (about 4–9 per stay), far fewer than hourly assessment requires, insufficient as an hourly source; adding them is not proposed.
- **Seizures.** eICU has no time-stamped seizure observations; mapping table v1.0, section 6.3, specified in advance "not observable, treated as no seizure", which is disclosed in the manuscript. Not an error.
- **All other items** are within the screening range.

## 3 Inputs of the destination module

| Input | Value | eICU (%) | MIMIC (%) | Screen |
|---|---|---|---|---|
| Unit type (hourly) | Standard ICU / neuro intermediate care | 97.1 / 2.9 | 96.3 / 3.7 | — |
| Clock block (hourly, 6 blocks) | Each block | 16.3–17.0 | 16.3–17.0 | — |
| Admission source (per patient) | Emergency department | 67.9 | 72.7 | — |
| | Operating room | 5.3 | 5.3 | — |
| | Direct admission | 18.2 | 7.2 | Flagged |
| | Ward | 7.5 | 14.8 | Flagged |
| | Another ICU | 1.1 | 0.1 | — |

"Direct admission" in eICU comes from Direct Admit (388 patients) and Other Hospital (143 patients), classified as direct by the rules of mapping table v1.0; "ward" comes from Floor (191 patients) and Acute Care/Floor (26 patients). The rules were applied correctly; the difference may reflect different admission practices in the two settings, or the way of classifying, and needs the clinical reviewer's judgement.

## 4 Not checked

- Weekday: not available in eICU, assigned at random; cannot be checked.
- Inputs of the condition states (hidden Markov model): externally validated in Paper 2; not repeated here.

## 5 Proposals (for confirmation by the clinical reviewer)

1. **Keep the main-analysis inputs of 3b at v1.1** (no change to clock offsets, GCS sources or the admission-source mapping). Reasons: no mapping error was found; clock time can be checked only to ±1 hour; the problem of the hospital without usable GCS values is missing data, not a rule.
2. **Add two pre-specified sensitivity analyses to the 3b plan** (written into v0.4, fixed before locking):
   - S-a: exclude the hospital without usable GCS values, from both training and evaluation;
   - S-b: change the offset of the 7 Western hospitals and the 1 hospital with unknown region to −8 (the direction on which both markers agree).
   Both are based only on input distributions and are fixed before any Part 3 outcome is examined.
3. Questions for the clinical reviewer: (a) whether classifying eICU admission sources "Direct Admit" and "Other Hospital" as direct is appropriate; (b) whether the handling of the hospital without usable GCS values is agreed; (c) whether not using GCS from physicalExam as an hourly source is agreed.
