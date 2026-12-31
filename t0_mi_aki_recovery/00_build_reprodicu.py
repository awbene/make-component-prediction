"""
Step 0: build the reprodICU tables needed for the kidney-recovery studies (all ICU patients with AKI; AKI after MI).

MIMIC-IV v3.1 is the only source database with hourly urine output available locally, so the harmonised
dataset is built for MIMIC-IV only. Output goes to a SEPARATE folder (REPRODICU_DIR, default
~/reprodICU_output/reprodICU_mimic4/) so the reprodICU output used by the published AKI papers stays untouched.

Tables: patient_information, diagnoses, procedures, medications,
        timeseries_labs, timeseries_intakeoutput, timeseries_vitals, timeseries_extracorporeal.
Run:    REPRODICU_DIR=... python 00_build_reprodicu.py [table ...]
"""
import os
import sys
from pathlib import Path

import reprodICU.build as B
from reprodICU.config import reprodICUPaths

OUT = Path(os.environ.get("REPRODICU_DIR", Path.home() / "reprodICU_output" / "reprodICU_mimic4"))
OUT.mkdir(parents=True, exist_ok=True)
paths = reprodICUPaths()
paths.reprodICU_files_path = str(OUT) + "/"
DS = os.environ.get("REPRODICU_DATASETS", "MIMIC4").split(",")      # e.g. "eICU" for external validation

steps = sys.argv[1:] or ["patient_information", "diagnoses", "procedures", "medications", "timeseries"]
for s in steps:
    print(f"=== building {s} ===", flush=True)
    if s == "patient_information":
        B.build_patient_information(paths=paths, datasets=DS, add_availability=False)
    elif s == "diagnoses":
        B.build_diagnoses(paths=paths, datasets=DS)
    elif s == "procedures":
        B.build_procedures(paths=paths, datasets=DS)
    elif s == "medications":
        B.build_medications(paths=paths, datasets=DS)
    elif s == "timeseries":
        B.build_timeseries(paths=paths, datasets=DS, timeseries=["labs", "inout", "vitals", "extracorporeal"])
    else:
        B.build_timeseries(paths=paths, datasets=DS, timeseries=[s])
print("done", flush=True)
