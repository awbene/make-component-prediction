# Component-based prediction of major adverse kidney events across definitions (MIMIC-IV, INSPIRE)

Analysis code for the manuscript "One Prediction Model for Many Definitions of a Composite Endpoint: Component-Based
Prediction of Major Adverse Kidney Events after Acute Kidney Injury".

A systematic multiverse of 216 definitions of major adverse kidney events (MAKE) is built for critically ill adults with
acute kidney injury in MIMIC-IV. Dedicated models for single definitions are compared with a component model that
predicts death, kidney replacement therapy, whether creatinine is measured and the distribution of creatinine change,
and combines them for any definition. Temporal validation in MIMIC-IV, external validation in INSPIRE, and
recalibration analyses follow the dated protocol in `make_definitions/PROTOCOL.md`.

**No data are included.** MIMIC-IV 3.1 and INSPIRE 1.4.2 are available to credentialed users from PhysioNet
(https://physionet.org) under their data use agreements. Patient-level derived data and fitted models must not be
shared. All scripts print and save aggregate results only; patient-level intermediate files are written to `data/` and
are git-ignored.

## Requirements
- Python 3.11 with the packages in `requirements.txt` (no GPU needed)
- reprodICU (https://github.com/CUB-CORR/reprodICU), commit 1dfb0c2, with the local patches in
  `patches/reprodICU_local.patch`, for the harmonised MIMIC-IV tables used by the cohort construction
- Node.js with the `docx` package (`make_definitions/paper/package.json`) for the Word documents
- For the TRIPOD+AI checklist: the official TRIPOD+AI checklist (Collins et al., BMJ 2024;385:e078378, Word version
  from https://www.tripod-statement.org) saved as `make_definitions/paper/checklists/TRIPODAI_template.docx`

Data locations are read from environment variables (defaults in brackets):
`MIMIC4_DIR` (`~/Downloads/mimic-iv-3.1`), `INSPIRE_DIR` (`~/physionet.org/files/inspire/1.4.2`),
`REPRODICU_DIR` (`~/reprodICU_output/reprodICU_mimic4`), `T0_DIR` (`t0_mi_aki_recovery/` in this repository).

## Scripts (run order in `run_make.sh`)
| Script | Content |
|---|---|
| `t0_mi_aki_recovery/00_build_reprodicu.py` | harmonised reprodICU tables for MIMIC-IV |
| `t0_mi_aki_recovery/01_build_cohort.py` | ICU AKI cohort: exclusions, KDIGO staging, AKI onset (t0), baseline creatinine (run with `POPULATION=all DATA_TAG=_all`) |
| `make_definitions/make_core.py` | shared functions: definition grid (216 combinations), named definitions D1–D7, MAKE components, robust logistic fit |
| `00_feasibility.py` | post-discharge ascertainment of MAKE components (aggregates) |
| `01_build.py` | landmark features (t0 + 24 h) and follow-up data; `T0_MODE=cr` builds the creatinine-only cohort harmonised with INSPIRE |
| `02_definitions.py` | MAKE rates and agreement across the 216 definitions, variance decomposition |
| `03_models.py` | dedicated models per definition (development years) and cross-evaluation between definitions (test years) |
| `04_components.py` | component model (21 binary and 12 distribution submodels per learner) vs dedicated models for all 216 definitions |
| `05_summary.py` | metrics, bootstrap and figure for the component model |
| `06_inspire_build.py` | INSPIRE cohort with the same landmark design |
| `07_external.py` | harmonised models (creatinine-only cohort, shared predictors) fitted in MIMIC-IV and applied to INSPIRE |
| `08_external_summary.py` | metrics of the harmonised internal reference and the INSPIRE validation |
| `09_recalibration.py` | death-only recalibration vs per-definition intercept update, 200 random 50/50 splits of INSPIRE |
| `10_component_recal.py` | per-component recalibration vs dedicated-model updating |
| `11_binning.py` | sensitivity analysis: MIMIC-IV values coded as in INSPIRE |
| `12_transfer_pooled.py` | transfer after recalibration; recalibrated-D1 and pooled-model comparators |
| `13_component_checks.py` | component validation, named-definition CIs, strata, ICU types, inverse-probability-weighted estimand, missing predictors |
| `14_membership.py` | membership model MIMIC-IV vs INSPIRE |
| `make_definitions/paper/` | `table1.py`, `collect_numbers.py` (all manuscript numbers from the results), `figures.py`, Word builders (`build_manuscript_jce.js` for the Journal of Clinical Epidemiology, `build_supplement.js` with `VARIANT=jce`), `make_tripod.py` (TRIPOD+AI checklists), `refs/` (PubMed-verified references) |

Scripts 09–10 are post hoc and exploratory (`PROTOCOL.md` sections 12–13); scripts 12–14 and the extensions of 10 were added during revision (section 15).
The cohort construction in `t0_mi_aki_recovery/` is shared with companion analyses of kidney recovery by the same group.

## Licence and citation
The code is released under the MIT License (see `LICENSE`). This licence covers the code in this repository only, not
the data: MIMIC-IV and INSPIRE remain under their PhysioNet data use agreements. Archived on Zenodo: [doi:10.5281/zenodo.25836190](https://doi.org/10.5281/zenodo.25836190).
