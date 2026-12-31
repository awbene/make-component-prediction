# How robust are MAKE prediction models to the MAKE definition? — Analysis protocol

Fixed 2026-12-24, before any outcome or model result was computed.

## 1. Question
Studies define major adverse kidney events (MAKE) in many different ways (Maeda 2024, PMID 38801518: 13 observation
periods, 37 definitions of persistent dysfunction). We ask:
1. How much does the MAKE event rate change across plausible definitions (a "multiverse" of definitions)?
2. How many patients change MAKE status between definitions?
3. Does a prediction model developed for one definition still work for another (discrimination, calibration,
   patient ranking), and do its predictors change?
4. Which component drives the composite under each definition (is MAKE prediction mostly mortality prediction)?

## 2. Data and population
- MIMIC-IV v3.1 (reprodICU-harmonised ICU data + MIMIC-IV hosp module for ward/outpatient creatinine, readmissions,
  procedure codes and date of death). eICU is not used: it has no follow-up after hospital discharge.
- Population: the existing all-AKI cohort (first ICU stay with KDIGO AKI, adults, CKD G5/ESKD/dialysis/transplant,
  nephrostomy and bladder irrigation excluded; `t0_mi_aki_recovery/data/all_aki_all.parquet`, n = 42,298).
- Prediction time (landmark) LM = t0 + 24 h (t0 = first KDIGO criterion in the ICU).
  Excluded: death before LM, kidney replacement therapy (KRT) before LM. Patients discharged from the ICU before LM
  are kept; their features use ICU data up to ICU discharge.
- Temporal split: development = admission year <= 2016, test = admission year >= 2017.

## 3. Predictors (ICU data up to LM)
Age, sex, weight, baseline creatinine and eGFR (CKD-EPI 2021), baseline from pre-admission value (yes/no), hours from
ICU admission to t0, AKI criterion type, maximum KDIGO stage by LM (creatinine, urine), last creatinine and ratio to
baseline, creatinine slope, BUN, potassium, bicarbonate, lactate, haemoglobin (last value), urine output (mean ml/kg/h,
hours < 0.5 and < 0.3 ml/kg/h, anuric hours) from t0 to LM, vasopressor and inotrope hours, furosemide-equivalent dose,
cumulative fluid balance, mean and minimum MAP, pre-ICU hospital days, ICU discharge before LM. Ethnicity is not used
as a predictor. Missing values: median imputation + missing indicator (logistic regression); native handling (GBM).

## 4. Definition multiverse (all combinations, 216)
| Factor | Levels |
|---|---|
| W observation window | hospital discharge (capped at 30 d after LM, as in SMART) / 30 d / 90 d after ICU admission |
| K KRT component | any new KRT after LM within W / KRT dependence (KRT in the last 72 h before discharge alive, or any KRT record after discharge, within W) |
| T dysfunction threshold | creatinine >= 1.5 x baseline / >= 2.0 x baseline / eGFR decline >= 25 % |
| A assessment | last creatinine within W / creatinine at the end of W (last 48 h before discharge; 30 d: day 23-37; 90 d: day 60-120) |
| M missing creatinine (survivors without KRT and without an assessable value) | counted as no event / excluded (complete case) |
| B baseline creatinine | pre-admission minimum (7-365 d), else lowest admission value before t0 (reference) / first hospital value / pre-admission, else back-calculated for eGFR 75 (CKD-EPI 2021) |
Death = death within W (in-hospital death for the discharge window). Post-discharge death from MIMIC-IV date of death
(state records, complete up to 1 year). Post-discharge KRT only from readmissions to the same hospital (known
under-ascertainment; reported as a limitation).

## 5. Named definitions for modelling
- D1 MAKE30-SMART (reference): death, new KRT, creatinine >= 2 x baseline, censored at hospital discharge or 30 d
- D2 MAKE30 with creatinine >= 1.5 x baseline (otherwise as D1)
- D3 MAKE30 with eGFR decline >= 25 % (otherwise as D1)
- D4 MAKE at hospital discharge, creatinine >= 1.5 x, KRT dependence
- D5 MAKE90, creatinine >= 1.5 x at day 60-120, KRT dependence, missing = no event
- D6 MAKE90 as D5, complete case
- D7 MAKE30-SMART with back-calculated baseline
- Components (secondary): death within 30 d; new KRT within 30 d

## 6. Analyses
1. Multiverse: event rate for all 216 definitions (whole cohort); share of variance in the event rate explained by
   each factor (main-effects linear model on the rates); specification curve figure.
2. Agreement: pairwise Cohen's kappa and percentage of patients changing status between D1-D7; share of patients who
   are MAKE-positive under at least one but not all definitions.
3. Models: logistic regression (main effects, standardised, L2 with C = 1) and histogram gradient boosting
   (fixed hyperparameters: learning rate 0.05, 300 iterations, max leaf nodes 15, min samples per leaf 50, early stopping off),
   fitted on the development years for each of D1-D7 and the two components.
   Test-year cross-evaluation matrix: model developed for Di evaluated on Dj (AUROC, Brier score, calibration
   intercept and slope). Bootstrap 95% CI (1,000 patient resamples) for the diagonal and for the difference between
   own-definition and cross-definition AUROC.
   Ranking agreement: Spearman correlation of test-set predicted risks between models; overlap of the top 10 % risk group.
   Predictor stability: standardised logistic coefficients across definitions; GBM permutation importance (AUROC drop).
   "Mortality share": AUROC of the death-only model evaluated on each MAKE definition, vs the own-definition model.
4. Pre-specified interpretation: a model is called transportable across definitions if the cross-definition AUROC is
   within 0.02 of the own-definition AUROC and the calibration-in-the-large is within ±0.2 (logit scale).

## 7. Reporting
Aggregates only; no patient-level data leave this machine. Figures follow CLAUDE.md (no bar charts, colour-blind palette).
Anything added after the first test-year result is labelled post hoc.

## 8. Deviations (recorded after the analysis)
- Additional exclusion: hospital discharge before the landmark (n = 916); MAKE cannot be predicted at t0 + 24 h for them.
- Logistic regression: log transforms for skewed predictors (creatinine values and ratios, BUN, lactate) and log1p for
  doses/hours (furosemide, vasopressor, inotrope, pre-ICU days, urine output, anuric hours); balance clipped and in litres.

## 9. Part 2 — component-based ("definition-agnostic") prediction (fixed 2026-12-25, before any Part 2 result)
Idea: predict the parts of MAKE once and assemble the risk for any definition afterwards.
For each observation window W (discharge, 30 d, 90 d), the chain factorisation
  P(MAKE) = Pd + (1-Pd)·Pk + (1-Pd)(1-Pk)·Pm·Pf            (missing creatinine = no event)
  P(MAKE | evaluable) = P(MAKE) / [Pd + (1-Pd)·Pk + (1-Pd)(1-Pk)·Pm]      (complete case)
with component models fitted on the development years:
  Pd  death by the end of W                                   (all patients)
  Pk  KRT component (any / dependence) by the end of W          (alive at the end of W)
  Pm  creatinine assessable for assessment A (last / end)       (alive, no KRT)
  Pf  = P(creatinine >= threshold(baseline B, T)), from a predicted DISTRIBUTION of log(creatinine / reference
        baseline) for assessment A (patients with an assessable value). Any threshold (1.5x, 2x, eGFR decline >= 25 %
        via the CKD-EPI 2021 equivalent creatinine) and any baseline (shift on the log scale) is read off the same
        distribution.
Learners: (a) logistic regressions + linear regression of log ratio with the empirical development residual
distribution; (b) gradient boosting classifiers (same settings as Part 1) + multiclass gradient boosting over 40
quantile bins of the development log ratio (piecewise-linear CDF within bins).
Comparator: dedicated models of the same learner family fitted directly on each definition.
Primary: D1-D7 on the test years — AUROC difference (assembled minus dedicated, bootstrap 95% CI, 1,000 resamples),
calibration intercept and slope. Success criterion (pre-specified): for each of D1-D7, AUROC difference >= -0.02 and
|calibration intercept| <= 0.2.
Secondary: all 216 multiverse definitions (dedicated model per definition; distribution of the AUROC difference and of
the calibration intercept); component-wise explanation of risk (share of predicted MAKE risk from death, KRT, dysfunction).

## 10. External validation cohort — INSPIRE v1.4.2 (added 2026-12-25, before any external model result)
Data: INSPIRE (Seoul National University Hospital, Korea; surgical patients, ICU admission within 24 h after surgery;
labs up to 6 months after discharge; national all-cause death registry). Builder: 06_inspire_build.py.
Same landmark design (t0 = first KDIGO criterion in the ICU, LM = t0 + 24 h), same baselines, same 216 definitions.
Deviations forced by the data:
- t0 and AKI by the creatinine criterion only (ICU urine output recorded in < 5% of stays); urine features missing.
- No doses or infusion times for drugs, no fluid balance: vaso_h, ino_h, furo_mg, balance_ml missing (binary/count
  proxies stored separately). MAP from non-invasive MAP only.
- 3-character ICD-10: CKD G5/ESKD exclusion replaced by baseline eGFR < 15 and dialysis before admission;
  transplant/nephrostomy exclusion by ICD-10-PCS of the operations.
- KRT = dialysis/CRRT flag in ward and ICU charting; after discharge only on readmission to the same hospital.
- Creatinine winsorised by the provider at 0.41 and 5.54 mg/dl (15.8% of the cohort have at least one capped value):
  sensitivity analysis excluding these patients.
- No calendar year: the whole cohort is a test set.
The external validation therefore uses a harmonised model fitted on MIMIC-IV with the predictors available in both
data sets (planned in section 11 before it is run).

## 11. External validation — harmonised analysis plan (fixed 2026-12-25, before any external model result)
Harmonised development cohort: MIMIC-IV built exactly as in section 2, but t0 = first KDIGO **creatinine** criterion in
the ICU (urine criterion ignored), as in INSPIRE (01_build.py with T0_MODE=cr; output data/records_cr.pkl).
Patients without a creatinine-defined AKI in the ICU are excluded. Landmark t0 + 24 h, same exclusions.
Harmonised predictors (21, available in both data sets): age, female, weight, baseline_cr, baseline_egfr,
baseline_pre, t0_h, pre_icu_days, left_icu_before_lm, cr_stage_max, cr_last, cr_ratio, cr_peak_ratio, cr_slope,
bun, k, hco3, lac, hb, map_mean, map_min. Same learners, log transforms and hyperparameters as sections 6 and 9.
Models: component (assembled) model and dedicated models for all 216 definitions, for LR and GBM.
Fits:
- Internal reference: fitted on MIMIC-IV development years (<= 2016), evaluated on test years (>= 2017).
- External (primary): fitted on all MIMIC-IV years of the harmonised cohort, applied unchanged to INSPIRE
  (no recalibration, no refitting).
Primary endpoint (INSPIRE): for D1-D7, AUROC difference assembled minus dedicated (paired bootstrap 95% CI,
1,000 resamples, seed 2027) and calibration intercept / slope of the assembled model. Success criterion as section 9:
for each of D1-D7, AUROC difference >= -0.02 and |calibration intercept| <= 0.2. Because INSPIRE differs in case mix
(surgical, lower mortality), calibration-in-the-large of both models is reported and interpreted; a failure of the
intercept criterion for both assembled and dedicated models is reported as case-mix miscalibration, not as a failure
specific to the component approach.
Secondary: (a) all 216 definitions in INSPIRE (distribution of AUROC difference and intercept); (b) cross-definition
transfer of dedicated models in INSPIRE (D1-D7 x D1-D7), as in section 6; (c) AUROC and calibration of the
external models for each definition compared with the internal reference.
Sensitivity: (1) INSPIRE without patients with any provider-capped creatinine value (x_cr_capped = 1);
(2) the original (non-harmonised) models — all-AKI MIMIC-IV cohort, 33 predictors, development years — applied to
INSPIRE with the missing predictors set to missing (LR: median imputation and missing indicators; GBM: native
missing handling), to show the cost of not harmonising; (3) cardiothoracic surgery vs other surgery.

## 12. Post hoc: recalibration of the death component only (added 2026-12-25, after the section 11 results)
Rationale (post hoc, reported as such): in INSPIRE both assembled and dedicated models over-predicted MAKE
(calibration intercept -0.8 to -1.4), driven by over-predicted death (90-day death predicted 29%, observed 8%).
The component structure allows the shift to be corrected in one place.
Design: 200 random 50/50 splits of INSPIRE (seed 2027). In the recalibration half:
- Assembled model, death-only update (primary): for each window W (discharge, 30 d, 90 d), one intercept a_W from a
  logistic model of observed death with offset logit(P_death,W) (3 parameters in total). Every definition is then
  re-assembled from the updated death probability and the unchanged KRT, measurement and dysfunction components
  (complete-case definitions renormalised as before).
- Comparator: dedicated models with recalibration-in-the-large, one intercept per definition (216 parameters).
- Reference: unrecalibrated predictions.
In the evaluation half: calibration intercept, calibration slope, AUROC, Brier score for all 216 definitions.
Reported: median and 2.5th-97.5th percentile over splits for D1-D7; for all 216 definitions the proportion with
median |calibration intercept| <= 0.2. Criterion (descriptive, post hoc): death-only update achieves
|intercept| <= 0.2 for D1-D7 with AUROC difference to the recalibrated dedicated models >= -0.02.
Both learners; the external (all-years MIMIC-IV) fits of section 11. Script: 09_recalibration.py.

## 13. Post hoc (exploratory): per-component recalibration (added 2026-12-25, after the section 12 results)
Rationale: section 12 showed that the death-only update leaves miscalibration in the kidney components (dysfunction
over-predicted at discharge, under-predicted at 90 d because follow-up creatinine is measured more often in INSPIRE).
Design: same 200 splits as section 12. In the recalibration half, intercept-only logistic updates with the model
prediction as offset, fitted in the risk set of each component:
- death, per window W (3 parameters): all patients;
- KRT, per (W, K) (6): patients alive at the end of W;
- creatinine measured, per (W, K, A) (12): alive, no KRT;
- dysfunction, per (W, K, A) (12): alive, no KRT, creatinine measured; estimated for the reference threshold
  (creatinine >= 1.5x, reference baseline) and applied as the same logit shift to all thresholds and baselines.
33 parameters in total for all 216 definitions. Definitions are re-assembled as before. Comparators as in section 12
(no update; death-only; dedicated with one intercept per definition, 216 parameters). Same metrics and reporting;
descriptive criterion: |calibration intercept| <= 0.2 for D1-D7 and AUROC difference to the recalibrated dedicated
models >= -0.02. Labelled exploratory in any report. Script: 10_component_recal.py.

### Correction to section 10 (2026-12-25, found while preparing Table 1)
INSPIRE laboratory values are not winsorised but coded into about 21 representative values per test (5% quantile
bins of the whole data set, 2.5% at each end), and ages into 5-year groups. Creatinine takes only these values (mg/dl):
0.41, 0.47, 0.53, 0.58, 0.61, 0.65, 0.68, 0.71, 0.74, 0.77, 0.80, 0.84, 0.88, 0.92, 0.98, 1.05, 1.15, 1.33, 1.68,
3.03, 5.54. KDIGO staging, t0 and all creatinine-based MAKE components in INSPIRE are therefore computed from coded
values; above 1.68 mg/dl the resolution is very coarse (next value 3.03). The "capped creatinine" sensitivity analysis
covers only the two extreme codes. All INSPIRE results must be interpreted with this measurement coarsening.

## 14. Sensitivity analysis for INSPIRE value coding (added 2026-12-25, after sections 10-13)
Step 1 (11_binning.py): MIMIC-IV harmonised test years with all laboratory values and age mapped to the INSPIRE codes
(nearest code; edges = midpoints), labels and features recomputed (t0, KDIGO stage and creatinine slope not
recomputed). Models fitted on development years with original values.
Rule fixed before running: if coding changes AUROC by < 0.02 and calibration intercepts by < 0.3, the coding is
reported as a limitation and step 2 (full rebuild of the cohort with coded values and refit) is not run.
Result: label agreement kappa 0.86-0.95 (D1-D7; event rates up to 3 percentage points lower, mainly the 2x and eGFR
thresholds); AUROC change with coded labels and features -0.015 to +0.005 (both learners); calibration
intercept change -0.09 to +0.16 with coded labels and features (-0.19 to -0.02 with coded labels only). Coding explains only a small part of the INSPIRE miscalibration
(intercepts -0.8 to -1.4) and AUROC loss. Step 2 not run.

## 15. Revision analyses (added 2026-12-29, post hoc, after an external methodological review of the draft)
All analyses in this section were added after all earlier results were known. They are labelled post hoc in any report.
Note on chronology: the component model (section 9) was specified after the Part 1 cross-definition transfer results
(section 6) had been seen; it was fixed before any Part 2 model was fitted.

12_transfer_pooled.py
- (a) Transfer among D1-D7 (dedicated GBM and LR models, primary cohort): AUROC difference and calibration reported
  separately, with paired bootstrap CIs (1,000 resamples); transfer after updating the source model to the target
  definition by intercept, and by intercept + slope, estimated on 5-fold cross-fitted development predictions; summaries
  with and without D6 (complete case).
- (b) Simple comparators for the 216 definitions: (b1) the D1 dedicated model with intercept + slope updated per
  definition on cross-fitted development predictions; (b2) one pooled model with the 33 predictors plus indicator
  variables for the six design choices, trained on 12 randomly sampled definitions per development patient.
  Same test-year metrics and criterion as the component model.

13_component_checks.py
- (a) Validation of each component on its own risk set (death; KRT | alive; creatinine measured | alive without KRT;
  dysfunction | measured, at each threshold x baseline): AUROC, calibration intercept and slope; primary test years,
  harmonised test years and INSPIRE.
- (b) D1-D7 by AKI criterion (creatinine vs urine output only), maximum KDIGO stage at landmark, sex, ethnicity.
- (c) MIMIC-IV harmonised test years by ICU type (CVICU; other surgical/trauma; medical and other).
- (d) Cohort membership model (MIMIC-IV harmonised vs INSPIRE; GBM on the 21 harmonised predictors, 5-fold
  cross-validated AUROC), overall and with MIMIC CVICU stays only.
- (e) Estimand for missing follow-up creatinine: component prediction with m = 1 ("if everyone were measured")
  compared with inverse-probability-of-measurement-weighted complete-case outcomes (weights 1/m-hat from the
  measurement component, clipped at 0.02).
- (f) Bootstrap CIs (500 resamples) for AUROC, calibration intercept and slope of D1-D7, all cohorts.
- (g) Proportion missing for each predictor per cohort.

14_membership.py: membership model repeated with MIMIC-IV test-year values coded to the INSPIRE representative values
(so that the coding itself does not identify the cohort), without laboratory predictors, and univariate AUROCs.

Solver correction found during the revision: the hand-written Newton iterations for calibration slopes and logistic
updates (scripts 10, 12, 13) diverged for a few complete-case targets and rare components; all three scripts now use a
step-halving Newton solver (make_core.logistic_fit, checked against statsmodels) and were re-run. Earlier results of
scripts 03-09 used statsmodels or did not diverge and are unchanged.

10_component_recal.py (re-run, same 200 splits): additional comparators — per-component intercept + slope updating
(66 parameters), per-definition intercept updating of the component model (216), per-definition intercept + slope
updating of the dedicated models (432); per-split proportion of the 216 definitions with |intercept| <= 0.2.

paper/figures.py: figures redrawn from the result tables with plain-language labels; smoothed calibration curves.
