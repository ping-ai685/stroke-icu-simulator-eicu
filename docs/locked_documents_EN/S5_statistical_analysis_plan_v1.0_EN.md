# Supplementary S5. Multicentre external validation of a stroke ICU trajectory simulator · Statistical analysis plan, version 1.0 (locked)

*English translation of the locked Chinese document `第五篇_外部验证分析方案_v1.0.md` (locked 11 November 2026). The Chinese original is the locked version; this translation adds nothing and changes nothing. File and code names are given as in the original and refer to the project repository. "Paper 2" is our earlier eICU study of condition states; "Paper 4" is the development study of the simulator. "Readiness" refers to the pre-specified transfer-readiness criteria.*

11 November 2026 · Ping Lei · **Locked on 11 November 2026**

**Rule for changes after locking**: this plan is revised only if a problem is found that would cause data leakage, an outcome-definition error, selection bias or time leakage, and the revision states its effect, reason and version. All other problems are recorded in the implementation log and the limitations, and this plan is not changed. At locking, no eICU outcome, condition state, readiness status or model prediction had been computed.

Version 0.2 applied the methodological review of v0.1 of 11 November 2026 (item-by-item record in Appendix B).

To be used with: the eICU → frozen model input-mapping table v1.0 (locked; the **mapping table**, Supplementary S2); the Paper 4 statistical analysis plan for the single-centre ICU trajectory simulator v1.0 (locked; the **Paper 4 plan**); and the Paper 5 eICU data check of 11 November 2026.

**Status of this plan**: the authors have seen all results of Paper 4 in MIMIC-IV. At locking, no eICU outcome, condition state, readiness status or model prediction had been computed. The plan is run for the first time only after locking. How the data correspond to model inputs is governed entirely by the mapping table; this plan neither repeats nor changes it.

---

## 0. Research questions and general principles

**Primary question**: when the stroke ICU trajectory simulator developed and frozen in MIMIC-IV (single centre) is applied unchanged to ICUs in 36 US hospitals (eICU-CRD, 2014–2015), how well does it predict live ICU exit within the next 24 hours, and how does it compare with the strongest direct prediction model, also frozen?

**What is validated**: this study validates the overall performance of "**the frozen simulator + the pre-locked eICU input-mapping rules**" in external hospital data. The model parameters do not change, but eICU and MIMIC record data differently (incomplete GCS charting, inconsistent recording of respiratory devices, treatment entries without start and stop times, and so on), so measurement error and definitional differences in the inputs enter the predictions. A loss of performance therefore cannot be attributed entirely to the model itself, and the discussion separates the part that may come from the mapping.

**Scope**: the 36 hospitals of the primary analysis were selected for completeness of recording (GCS, infusionDrug) and do not represent all eICU hospitals. The conclusions apply first to hospitals meeting these recording conditions; the comparison with non-included hospitals is in section 6, item 6.

**Secondary questions**:

1. How much does performance differ between hospitals? Do the differences move with hospital characteristics, unit type and completeness of data interfaces?
2. In the Paper 4 temporal validation, all models overestimated ICU exit, with the bias concentrated after the readiness criteria were met. The care structure of eICU 2014–2015 is close to the simulator's development period (little step-down care). Does this bias persist in eICU?
3. Where does each module (death, condition state, readiness, destination, post-exit) lose accuracy?
4. How much does recalibrating only the intercept and slope (clearly labelled as a "model update") improve performance?

**General principles**:

1. **Unchanged validation first.** Results of the frozen models without any update are reported first; updating is a separately labelled analysis reported after them.
2. **This is a validation across hospitals (geographic), not a temporal validation.** eICU overlaps in time with the development data and does not test drift over calendar time.
3. **One run.** The main results are computed once. A programming error (code inconsistent with the mapping table or this plan) may be corrected and the results recomputed; the correction is recorded in the implementation log, with the difference before and after. Analyses are not rerun, nor rules changed, because results are good or bad.
4. **Only observable mechanisms are described; no causal inference is made and no recommendation on transfer timing is given.** The time from meeting the readiness criteria to exit is called "time not covered by the pre-specified clinical-need criteria", not "waiting".
5. **Hospitals are not ranked, and no inference about quality of care is made.**

---

## 1. Data and study population

| Item | Content |
|---|---|
| Data | eICU-CRD v2.0 (2014–2015, US multicentre); paths read from `data_paths.cfg` |
| Starting cohort | Paper 2 frozen cohort, 8,279 patients / 176 hospitals |
| **Primary population** | Mapping table section 1.3: of the 39 GCS-eligible hospitals, the 36 that use infusionDrug; patients with specified stroke subtype; **2,911 patients** (fixed list `prelock/固定名单_主分析医院.csv`) |
| Extended population | Patients with specified stroke subtype in 158 hospitals, 5,586 patients; **used only for simulation from ICU admission**, because such simulation does not need observed readiness status (mapping table 1.3; data check, section 2) |
| ICU stays, outcomes, censoring | Mapping table sections 1, 5, 7 and 8 |
| Model inputs | Mapping table sections 2–6 |

The study flow chart is drawn from `prelock/固定名单_人群流程.csv` (fixed population flow), adding "patients still in the ICU and alive at each landmark" and "patient-landmarks not evaluated in each window because of censoring". The distribution of patients per hospital in the primary population (minimum, quartiles, maximum) is also reported.

---

## 2. The models validated: rebuilding and checking the frozen package

### 2.1 Why rebuild

The Paper 4 frozen folder (`09_icu_simulator/simulator/work/frozen/`) holds each module's coefficients, the LightGBM model files and the GRU parameters. The spline knots used to build design matrices, the L3 calibrators and the GRU scaling parameters are not included, so predictions cannot be reproduced from these files alone. The Paper 4 additional validation (`53_test2020.py`) handled this by refitting deterministically on the same development set with the same code, settings and random seeds, and comparing the result with the frozen files. Paper 5 follows this approach.

**Rebuilding is not redevelopment**: rebuilding only restores the model structure, variables, hyperparameters, numbers of iterations, preprocessing and calibration already fixed in Paper 4, re-estimating the parameters with the same code and seeds; no structure, feature or hyperparameter is selected again. Paper 4 already performed one such rebuild: 11 of 13 models were identical to the frozen files, and the two elastic-net modules differed by at most 3×10⁻⁷ in coefficients (floating-point differences of the solver), showing that the criteria below are attainable.

### 2.2 Rebuilding and checking (completed before any eICU outcome is touched)

1. With the Paper 4 code (`final_lib.py`, `baseline_lib.py`; software versions as in the manifest: Python 3.9.6, scikit-learn 1.6.1, LightGBM 4.6.0, PyTorch 2.8.0), rebuild on the MIMIC development set (3,131 patients): all modules of configuration A, configuration B (all L1), the direct prediction baselines (LR, GBM, GRU) and simplified simulators A / B / C.
2. **Checking criteria**:
   - LightGBM model files byte-identical to the frozen files;
   - logistic / elastic-net coefficients differing from the frozen files by at most 10⁻⁶;
   - GRU parameters identical;
   - **System level**: on the MIMIC temporal validation set, the predicted probabilities of the rebuilt simulators A and B and the three direct baselines, at four landmarks, for 24 / 48 / 72-hour windows and three outcome classes, differ by at most 10⁻⁶ from the predictions saved in Paper 4 (`tv_predictions.pkl`);
   - **Module level**: on observed rows of the MIMIC temporal validation set, the predicted probabilities of each module (D1, D2-0, each D2 state, D3a, D3b, C1, P1a, P1b) differ by at most 10⁻⁶ from those computed directly from the frozen coefficients / model files (for L3 modules, the raw output before calibration is also checked);
   - software versions and threads (LightGBM 8 threads, deterministic = true) identical to the Paper 4 manifest.
   - Simplified simulators A / B / C and configuration B have no frozen files to compare with: they are rebuilt twice with the Paper 4 code and seeds, and the two sets of predictions must differ by at most 10⁻⁶.
3. If any criterion is not met → **stop**, find the cause, record it in the implementation log, and do not proceed to eICU.
4. After passing, serialise the complete rebuilt model objects (including spline knots, calibrators and scaling parameters) as `10_paper5_eicu_simulator/frozen_full/`, record SHA-256 hashes, and treat them as read-only from then on.
5. Write a separate **rebuild verification report**: software environment and versions, the hash of every file, parameter differences of each module, and the maximum and distribution of prediction differences at each level. Only after the report is complete does work proceed to eICU.

### 2.3 Models compared

| Name | Content | Role in this study |
|---|---|---|
| **Simulator A** | The configuration finally chosen in Paper 4 (D1 L1, D2-0 L1, D2 by state L2/L3/L1/L2, D3a L3, D3b L3, C1 L1, P1a L1, P1b L3) | Main model validated |
| Simulator B | All L1 | Secondary comparison |
| **Direct baseline GBM** | Paper 4's "strongest direct prediction baseline" (determined beforehand in the MIMIC internal validation period) | Comparator in the primary comparison |
| Direct baselines LR, GRU | The other two Paper 4 direct baselines | Secondary comparisons |
| Simplified A / B / C | Without the readiness layer / destination module without clock time, weekend and unit / readiness not lost once confirmed | Secondary comparisons |

Baseline 0 (empirical length-of-stay distribution by stroke subtype) is descriptive only.

---

## 3. Simulation and prediction

Exactly as in section 5 of the Paper 4 plan, with only the eICU handling specified by the mapping table:

- The engine advances hour by hour in the six-step order of section 2.1 of the Paper 4 plan; each patient and starting point is simulated **1,000 times**, with random seeds fixed by the Paper 4 rules.
- Landmarks: ICU admission, 24, 48 and 72 hours; the last three include only patients still in the ICU stay and alive, starting from their **actual** condition state (filtered state), readiness status and unit type.
- Clock time: converted to local clock time using the hospital offsets of mapping table section 2.2.
- Weekend: in simulation, the starting weekday is drawn at random in each run (7 days, equal probability); predictions of the direct baselines and of observed rows are averaged over the 7 starting weekdays (mapping table section 2.3; the inputs of the direct baselines also include weekend and are handled the same way).
- Inputs of the direct baselines (condition state, readiness status and its duration, whether confirmed, unit type, respiratory support, vasopressor, clock time, weekend, age, stroke subtype) all come from the mapping table; "respiratory support" and "vasopressor" are the respiratory and circulatory criteria of mapping table section 6.2.

---

## 4. Primary measure and primary comparison

### 4.1 Single primary measure

**Brier score of the predicted probability of leaving the ICU alive within the next 24 hours**, in the primary population, with patient-landmarks of the four landmarks pooled (as in Paper 4).

- Observed outcome: leaving the ICU stay alive within 24 hours after the landmark (mapping table section 5, "leave the ICU") = 1; otherwise = 0.
- **Weighting**: each eligible **patient-landmark** has equal weight, BS = (1/N) Σᵢ,ₜ (pᵢₜ − yᵢₜ)², where N is the number of patient-landmarks evaluated. Not averaged by patient or by hospital. A patient may contribute several landmarks; the 24-, 48- and 72-hour landmarks include only patients still alive and in the ICU, so there is conditional selection: patients staying longer contribute more, and each hospital's length-of-stay structure also affects the pooled value. Only this one algorithm is used.
- **Reporting by landmark**: the Brier score of each of the four landmarks, the A − GBM difference (interval as in 4.2) and the number evaluated are reported with the pooled value. The primary conclusion rests only on the pooled value.
- **Censoring**: patient-landmarks censored within 24 hours after the landmark (discharge destination SDU / Other ICU with no immediately following record; mapping table section 7) do not enter the primary measure. Censoring is reported by landmark, hospital, stroke subtype and condition state at the landmark (numbers and percentages). Sensitivity analysis and interpretation rules for censoring are in section 8.3.

### 4.2 Primary comparison (single)

**Simulator A versus direct baseline GBM**: the difference in the primary measure (A − GBM) and its 95% confidence interval.

- Confidence interval: **hospital-cluster bootstrap** (36 hospitals sampled with replacement, all patient-landmarks of sampled hospitals included, **2,000 samples**, random seed 20261111), taking the 2.5% and 97.5% quantiles. Patients in the same hospital are not independent in multicentre data, and cluster resampling gives a more honest interval. Each resample still weights patient-landmarks equally, so the interval describes overall performance weighted by patient-landmark, not the average performance of hospitals weighted equally. Predictions are not regenerated in the bootstrap (only evaluation units are resampled).
- A model is called "better" or "worse" only if the interval excludes 0; otherwise "no clear difference" (the same decision rule as Paper 4).
- A patient-level bootstrap interval is also reported, for comparison with Paper 4 only, and not used for conclusions.
- **Influence of single hospitals**: exclude one hospital at a time (36 times) and recompute the A − GBM difference, reporting its range; for any hospital whose exclusion changes the direction of the conclusion (whether the interval contains 0), list its number of patients and characteristics. Only the measures are recomputed; no model is refitted. More bootstrap samples only reduce computational error and cannot compensate for the limited number of hospitals; this is stated in the limitations.

### 4.3 Key secondary measure

Wasserstein distance (hours) between length-of-stay distributions: the length-of-stay distribution simulated from ICU admission compared with the observed distribution, over 0–720 hours.

- **Same event definition on both sides**: event = end of the ICU stay; both alive exit and ICU death count as events (death is not treated as censoring); simulation and observation are both truncated at 720 hours.
- The observed distribution includes censoring (SDU / Other ICU without an immediately following record), so the cumulative distribution F̂(t) = 1 − Ŝ(t), t ∈ [0, 720], is estimated by Kaplan–Meier. Patients still in the ICU at 720 hours enter as "not ended" at 720 hours (the part where F̂(720) < 1); after the last observed event, F̂ keeps its last value; if the risk set is empty before 720 hours, F̂ likewise keeps its value after that point, and the time at which the risk set became empty is reported. The simulated distribution F_sim is the empirical distribution pooled over the 1,000 simulations, also truncated at 720 hours.
- Wasserstein distance = ∫₀⁷²⁰ |F_sim(t) − F̂(t)| dt. Without censoring it equals the truncated first-order Wasserstein distance and is comparable with Paper 4.
- The distance "up to 72 hours" is also reported, so that the simulator and direct baselines can be compared (as in the Paper 4 implementation log).
- Reported separately for the primary and extended populations.

---

## 5. Secondary measures

### 5.1 System level (primary population)

1. For the three outcomes alive exit, ICU death and still in ICU, at 24 / 48 / 72 hours: Brier score, calibration intercept, calibration slope and calibration curve; C statistic for alive exit and death. Censoring within each window is handled as in 4.1.
2. **Exit overestimation** (calibration bias, a probability-scale description of calibration-in-the-large): mean predicted probability of alive exit at 24 / 48 / 72 hours minus the observed proportion; reported separately by whether the patient had confirmed readiness at the landmark (secondary question 2).
3. Remaining ICU time: mean absolute error of the predicted median (separately by type of ending); coverage of the 80% prediction interval (reference 75%–85%). Censored patients are not included.
4. **Time from meeting the readiness criteria to exit** (corresponding to Paper 4's "simulated 40 hours against observed 68 hours"):
   - **What is compared**: observed values come from "patients observed to reach first confirmation of the criteria", counted from the time of confirmation; simulated values come from "the simulated paths, simulated from ICU admission, in which the criteria were first confirmed", counted from the simulated time of confirmation. This is a comparison at population level, not a paired comparison of the same patients; differences reflect the whole simulated system (time to meeting the criteria, relapses, destination decisions) and cannot be attributed to any single module.
   - **Result consistent with Paper 4**: the median, with observed values by Kaplan–Meier (ICU death and censoring treated as censoring), only for comparison with Paper 4. The resulting curve cannot be interpreted as the cumulative probability of actual alive exit.
   - **Supporting result**: cumulative incidence of alive exit with ICU death as a competing event (Aalen–Johansen, censoring treated as censoring), reporting cumulative incidence at 24 / 48 / 72 hours; on the simulated side, computed directly from simulated paths with the same definition.
   - First meeting of the criteria is affected by missing GCS, respiratory device and infusion records (data check); interpretation takes account of the coverage reported in section 5.2.
5. Population-level reproduction: shares of the four condition states at each landmark; cumulative incidence of first meeting the readiness criteria (death as competing event); proportion losing readiness after confirmation; distribution of local clock time of ICU exit; proportion and timing of ICU death.
6. Extended population (5,586 patients): only item 1 at the ICU admission landmark and the length-of-stay distribution of 4.3.

### 5.2 Module level (primary population, observed rows)

As in the "external validation" column for each module in the Paper 4 plan:

| Module | Reported |
|---|---|
| D1 ICU death | Calibration slope, intercept, C statistic |
| D2-0, D2 condition state | Predicted and observed proportions for each state / transition |
| D3a, D3b gaining and losing readiness | Calibration slope, intercept, C statistic; coverage of each component of the mapping table reported first |
| C1 destination | Calibration of each class; "move to the other unit type" described only (no candidate qualified for this class in Paper 4) |
| P1a, P1b after exit | Calibration and discrimination; P1b ICU readmission sees only units linked in eICU and may be undercounted; noted in interpretation |

### 5.3 Secondary comparisons (as in section 6.3 of the Paper 4 plan)

Simulator A versus B; A versus simplified A / B / C; the three direct baselines among themselves. Measures are the primary and key secondary measures, with confidence intervals as in 4.2.

Simplified B (destination without clock time, weekend and unit) is especially relevant here: eICU clock time must be converted and weekends can only be averaged. If simplified B performs like A in eICU, this part of the information in the care-decision layer transfers poorly across hospitals. This comparison is descriptive only, and the model is not changed on that basis.

---

## 6. Heterogeneity between hospitals (secondary question 1)

1. **Performance in each hospital**: in the primary population, for each hospital compute the primary measure, the A − GBM difference, the **calibration bias** of 24-hour alive exit (mean predicted minus observed, probability scale), and the logistic calibration intercept and slope.
   - **Precision**: the variance of each hospital's measures is estimated by a within-hospital patient-level bootstrap (1,000 samples), used as the within-hospital variance in random-effects pooling.
   - **Non-estimable cases**: if a hospital has fewer than 10 events or non-events of 24-hour alive exit, or its predicted probabilities do not vary, its calibration slope and intercept are recorded as non-estimable, excluded from pooling of these two measures, and counted separately; its Brier score and calibration bias are still computed.
2. **Random-effects pooling**: a random-effects model (REML) pools the hospital-level A − GBM differences, calibration biases, calibration intercepts and calibration slopes, reporting the pooled value, between-hospital standard deviation τ and **95% prediction interval** (the likely range of performance in the next similar hospital).
3. **Descriptive stratification only**: hospital characteristics (`numbedscategory`, `teachingstatus`, `region`), first unit type (Neuro ICU versus other), stroke subtype, interface completeness (share of hours with GCS within 6 hours, infusionDrug coverage, in tertiles).
4. Hospitals with fewer than 20 patients in the primary population are not given separate hospital estimates; they enter only the random-effects pooling and the overall results, and are grouped as "small hospitals" in figures.
5. Differences between hospitals are not tested for "significance", and hospitals are not ranked. Differences between hospitals may come from three sources: case mix, completeness of data interfaces, and the model's ability to transfer itself. To help separate them, each hospital's case mix (age, stroke subtype, first unit type, distribution of condition state at ICU admission) and interface completeness are reported alongside; where differences move with these factors, this is stated as such and not interpreted as differences in quality of care.
6. **Primary hospitals versus non-included hospitals (external scope)**: the 36 primary hospitals are compared with the other 140 hospitals (including those not GCS-eligible and those not using infusionDrug) on observable characteristics: hospital size (`numbedscategory`), teaching status, region, first unit type mix, and patients' age, sex, stroke subtype, admission source, reperfusion proportion, ICU length of stay and ICU death proportion. Descriptive only; the cohort is not changed.

---

## 7. Model update (separately labelled, reported after the unchanged results)

The only update pre-specified in section 9 of the Paper 4 plan: **recalibration of the intercept and slope of each module** (for L3 modules, intercept and slope recalibration on the logit of their already calibrated output; for multiclass modules, separately for each non-reference class).

- **Out-of-fold procedure**: the primary population is split by hospital into 5 folds (random seed 20261111, stratified by hospital size). In each fold:
  1. Using only the hospitals of the 4 training folds, estimate **all** calibration parameters allowed to be updated (each module separately); hospitals of the test fold take no part in estimating any parameter;
  2. With the updated modules, **rerun the complete simulation** (1,000 runs) and the direct baselines for patients of the test-fold hospitals to obtain out-of-fold predictions; this is not post-processing of the final 24-hour probabilities;
  3. Rotate 5 times, pool the out-of-fold predictions of the 5 folds, and compute the measures of section 4.
- **Multiclass modules** (D2-0, D2, C1, P1b): the intercept and slope of the log-odds of each non-reference class are adjusted separately, and the output passes through softmax, ensuring probabilities are non-negative and sum to 1. Binary modules are adjusted on the logit scale.
- **Too few events**: if a module has fewer than 50 events in the training hospitals of a fold (for multiclass modules, the smallest class), that module is not updated in that fold, keeps its frozen parameters, and this is recorded.
- Measures as in section 4; results are labelled "model update", presented separately from the unchanged validation, and do not replace its conclusions.
- No other update is made (no refitting, no tuning, no change of variables).

---

## 8. Sensitivity analyses

### 8.1 Related to the mapping (mapping table section 11, carried out as written)

S1 SDU destination counted as exit (no censoring); S2 clock offsets ±1 hour; S3 all days as weekdays / all as weekend days; S4 GCS total score also counts as a GCS record; S5 verbal score used as recorded; S6 infusion bridging 12 hours; S7 population changed to the 39 GCS-eligible hospitals; S8 lenient interpretation of hypertonic saline names (reported separately for the three sources of uncertainty); S9 treatment entries effective for 12 hours; S10 no treatment entries; S11 reperfusion without infusion-table alteplase; S12 reperfusion without mechanical thrombolysis.

Each reports only the primary measure, the difference of the primary comparison and the 24-hour exit overestimation, and does not change the conclusion of the primary analysis.

### 8.2 Plan level

| No. | Content | Purpose |
|---|---|---|
| Q1 | Patient-level bootstrap interval for the primary comparison | Comparison with Paper 4 |
| Q2 | Censored patient-landmarks included in the primary measure by inverse probability of censoring weighting (IPCW); settings in section 8.3 | Whether excluding censored patient-landmarks causes bias |
| Q3 | Only patients whose first unit was a Neuro ICU | The subset closest to the MIMIC neuro ICU setting |

---

### 8.3 Censoring: IPCW settings and interpretation rules

- **Censoring model**: logistic regression with censoring within 24 hours after the landmark as the outcome; variables: landmark (0 / 24 / 48 / 72), first unit type, condition state at the landmark, whether readiness had been confirmed, stroke subtype, and the hospital-level "share of discharges to SDU" (hospitals in three groups). **No 36 hospital dummy variables**: censoring events are few, and hospital dummies would make the estimates unstable; hospital differences are represented by the hospital-level variable above. The 48- and 72-hour windows are modelled separately with the same variables.
- **Weights**: weight of an uncensored patient-landmark = 1 / (1 − predicted probability of censoring), truncated at the 99th percentile. The distribution of weights (minimum, median, 99th percentile, maximum) and the effective sample size (Σw)² / Σw² are reported.
- **Assumption**: IPCW reduces bias only under the assumption that, given these variables, censoring is unrelated to the outcome; it cannot resolve all informative censoring. Stated in the limitations.
- **Two bounds**: S1 (SDU destination counted as exit, no censoring) and Q2 are handlings in different directions and are reported together.
- **Interpretation rule**: if more than 10% of patient-landmarks in a window are censored, or the primary analysis, Q2 and S1 disagree on the direction of the primary comparison's conclusion (whether the interval contains 0, sign of the difference), the primary conclusion is labelled "sensitive to the handling of censoring" and the three are reported side by side.

## 9. What is not done (stated beforehand)

- **Unit-level "expected exits per day"** (Paper 4 plan 7.2, item 5): eICU has no dates, so patients of the same hospital cannot be placed on the same calendar day. Not done.
- **Parameter uncertainty intervals** (the 200 resamples of Paper 4 plan 4.6): not repeated. They reflect sampling error in the MIMIC development set, a different question from the one external validation answers; only prediction intervals are reported.
- **Test of temporal drift**: eICU covers only 2014–2015. Not done.
- **Reselecting algorithms, retuning, or changing the mapping or models according to eICU results**: not done.

---

## 10. Order of implementation and checkpoints

| Step | Content | Checkpoint |
|---|---|---|
| 1 | Rebuild and check the frozen package as in section 2.2 (MIMIC only); write the rebuild verification report | Stop if not passed |
| 2 | Extract from eICU according to the mapping table: ICU stays, fixed inputs, 6-hour windows and filtered states (whole stay), hourly readiness, outcomes and censoring | Using `p5lib.py`; names outside frozen dictionary v1.1 raise an error; all unit tests pass |
| 3 | Data checks (before results, to confirm the data pipeline itself): all logical checks of Paper 4 plan 7.3 equal 0; numbers at each landmark and numbers censored; hourly coverage of each readiness component consistent with the data check | If a logical check is not 0 → find and correct the program before continuing |
| 4 | Simulation and direct-baseline predictions (primary population; extended population at the ICU admission landmark only) | — |
| 5 | Evaluation of sections 4–6; then the update of section 7; then the sensitivity analyses of section 8 | Fixed order: unchanged first, then updates |

All computation is done on the local machine (18 cores, 48 GB), without cloud computing. Individual-level data do not leave the local machine and are not sent to any external AI service.

---

## 11. Interpretation rules

- When the primary comparison shows no clear difference, this is written as "no clear difference", not "comparable" or "non-inferior" (this study has no non-inferiority margin).
- Calibration reference values (slope 0.8–1.2, absolute intercept ≤ 0.05) are descriptive only and are not thresholds for judging "transferable / not transferable".
- If exit overestimation disappears or clearly decreases in eICU, it can only be said to be "consistent with Paper 4's explanation of temporal drift", not to prove the cause; if it persists, the bias does not come only from temporal drift, and this is likewise reported as found.
- In eICU the readiness criteria are affected by incomplete GCS, respiratory device and seizure records (data check); results for module D3 and for "after meeting the readiness criteria" must be interpreted together with coverage.
- **Time information**: local clock time is inferred from hospital offsets (mapping table 2.2) and itself has measurement error; weekdays are unknown and averaged over 7 days. Validation of the effects of clock time and weekend in the destination module is therefore not equivalent to validation with true clock time and weekday information. S2 and S3 give the range of influence; this is stated in the discussion.
- The scope of the conclusions is given in section 0.
- The simulator generates possible paths consistent with the data, not how patients "should" proceed.

---

## 12. Reporting guidelines

TRIPOD+AI and TRIPOD-Cluster (multicentre external validation); STRESS (simulation); RECORD (routinely collected data).

## 13. Planned tables and figures

1. Study flow chart (8,279 → primary 2,911 / extended 5,586; numbers and censoring at each landmark)
2. Table 1: characteristics of the eICU primary population, extended population and MIMIC development set
3. Table 2: primary measure and primary comparison; key secondary measure
4. Figure: calibration curves at 24 / 48 / 72 hours (simulator A and the three direct baselines)
5. Figure: A − GBM difference and calibration bias by hospital (forest plot with random-effects pooling and prediction interval); influence of single hospitals (excluding one hospital at a time)
6. Figure: exit overestimation by whether the readiness criteria had been met (alongside Paper 4)
7. Figure: length-of-stay distribution (simulated against observed, with Kaplan–Meier)
8. Supplementary material: module-level results, secondary comparisons, sensitivity analyses, censoring distribution and IPCW weight diagnostics, comparison of primary and non-included hospitals, rebuild verification report, full mapping table

## Appendix A: revision record

| Version | Date | Content | eICU outcomes seen? |
|---|---|---|---|
| v0.1 | 11 Nov 2026 | First draft | No |
| v0.2 | 11 Nov 2026 | Methodological review applied (Appendix B): what is validated and scope; definition of rebuilding and multilevel checks; weighting of the primary measure and reporting by landmark; cluster bootstrap with 2,000 samples and influence of single hospitals; censoring distribution, IPCW settings and interpretation rules; event definition and tail handling of the Wasserstein distance; what is compared for time after meeting the criteria, and the competing-risk supporting result; precision of hospital-level estimates and non-estimability rules; the name "calibration bias"; out-of-fold procedure for model updating; comparison with non-included hospitals; interpretation of time information | No |
| **v1.0** | **11 Nov 2026** | **Locked** (content as v0.2), with the rule for changes after locking added | **No** |

## Appendix B: how the review of v0.1 was applied (11 November 2026)

| # | Review comment | Where applied | Handling |
|---|---|---|---|
| 1 | Distinguish rebuilding from redevelopment; add module-level and multi-landmark checks; separate verification report | 2.1, 2.2 | Accepted |
| 2 | State the weighting of the pooled Brier score; report by landmark | 4.1 | Accepted: equal weight per patient-landmark |
| 3 | Distribution of hospital sample sizes; influence of single hospitals; 2,000–5,000 bootstrap samples; explain what the weighting means | 1, 4.2 | Accepted: 2,000 samples |
| 4 | Censoring distribution; IPCW accounting for hospital differences, weight diagnostics, effective sample size; interpretation rules | 4.1, 8.3 | Accepted; hospital differences represented by a hospital-level variable, **not 36 hospital dummy variables** (few censoring events, unstable estimates) |
| 5 | Model update fully out of fold; multiclass probabilities summing to 1; handling of too few events | 7 | Accepted |
| 6 | Event definition and tail handling of the Wasserstein distance | 4.3 | Accepted |
| 7 | Time after meeting the criteria: competing-risk supporting result; state what is compared | 5.1, item 4 | Accepted |
| 8 | Precision of hospital-level estimates; rules for non-estimable slopes; separate case mix, interface completeness and model transfer; the name "calibration bias" | 6 | Accepted |
| 9 | Identifiability of time information | 11 | Accepted |
| A | The object of study is "the frozen simulator + the locked mapping rules" | 0 | Accepted |
| B | Comparison of primary and non-included hospitals; scope | 0, 6 (item 6) | Accepted |

None of these revisions changed the cohort, the primary measure or the single primary comparison; at the time of revision, no eICU outcome or prediction had been seen.
