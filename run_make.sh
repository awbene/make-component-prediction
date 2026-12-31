#!/usr/bin/env bash
# Full pipeline. Set MIMIC4_DIR, INSPIRE_DIR and REPRODICU_DIR if the data are not in the default locations.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
NODE=${NODE:-node}

# shared cohort construction (reprodICU must be installed with patches/reprodICU_local.patch)
(cd t0_mi_aki_recovery && $PY 00_build_reprodicu.py && POPULATION=all DATA_TAG=_all $PY 01_build_cohort.py)

cd make_definitions
$PY 00_feasibility.py
$PY 01_build.py
T0_MODE=cr $PY 01_build.py
for s in 02_definitions 03_models 04_components 05_summary 06_inspire_build 07_external 08_external_summary \
         09_recalibration 10_component_recal 11_binning 12_transfer_pooled 13_component_checks 14_membership; do
  $PY -u $s.py
done

cd paper
$PY table1.py
$PY collect_numbers.py
$PY figures.py
(cd refs && $PY fetch_refs.py)
npm install
NODE_PATH=./node_modules $NODE build_manuscript_jce.js
VARIANT=jce NODE_PATH=./node_modules $NODE build_supplement.js
VARIANT=jce $PY make_tripod.py   # needs LibreOffice (soffice) and checklists/TRIPODAI_template.docx
