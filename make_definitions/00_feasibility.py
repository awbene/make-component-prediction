"""Feasibility: post-discharge ascertainment of MAKE components in MIMIC-IV for the all-AKI cohort (aggregates only)."""
import os
import pandas as pd, polars as pl, numpy as np
from pathlib import Path
M = Path(os.environ.get("MIMIC4_DIR", Path.home() / "Downloads" / "mimic-iv-3.1"))
d = pd.read_parquet(Path(os.environ.get("T0_DIR", Path(__file__).resolve().parent.parent / "t0_mi_aki_recovery")) / "data/all_aki_all.parquet")
d["stay_id"] = d.sid.str.replace("mimic4-", "").astype(int)
icu = pd.read_csv(M / "icu/icustays.csv.gz", usecols=["subject_id", "hadm_id", "stay_id", "intime"], parse_dates=["intime"])
adm = pd.read_csv(M / "hosp/admissions.csv.gz", usecols=["subject_id", "hadm_id", "admittime", "dischtime", "deathtime"],
                  parse_dates=["admittime", "dischtime", "deathtime"])
pat = pd.read_csv(M / "hosp/patients.csv.gz", usecols=["subject_id", "dod", "anchor_year", "anchor_year_group"], parse_dates=["dod"])
c = d[["stay_id", "year", "hosp_death"]].merge(icu, on="stay_id").merge(adm[["hadm_id", "dischtime"]], on="hadm_id").merge(pat, on="subject_id")
alive = c[~c.hosp_death.astype(bool)]
print("cohort", len(c), "discharged alive", len(alive))
dd = (alive.dod - alive.dischtime.dt.normalize()).dt.days
for k in (30, 90, 365): print(f"death within {k} d of discharge (dod): {(dd <= k).mean():.3f}")
print("any dod recorded among discharged alive:", alive.dod.notna().mean().round(3))
le = (pl.scan_parquet(M / "hosp/labevents.parquet").filter((pl.col("itemid") == 50912) & pl.col("subject_id").is_in(c.subject_id.unique().tolist()))
      .select("subject_id", "hadm_id", "charttime", "valuenum").collect().to_pandas())
le["charttime"] = pd.to_datetime(le.charttime)
x = le.merge(alive[["subject_id", "dischtime", "intime"]], on="subject_id")
x["dd"] = (x.charttime - x.dischtime).dt.total_seconds() / 86400
x["dI"] = (x.charttime - x.intime).dt.total_seconds() / 86400
post = x[x.dd > 0]
for lo, hi in ((0, 30), (0, 90), (60, 120), (0, 365)):
    s = post[(post.dd > lo) & (post.dd <= hi)].subject_id.nunique()
    print(f"creatinine {lo}-{hi} d after discharge: {s / alive.subject_id.nunique():.3f} (outpatient/no hadm share {post[(post.dd>lo)&(post.dd<=hi)].hadm_id.isna().mean():.2f})")
for k in (30, 90):
    s = x[(x.dI > k - 7) & (x.dI <= k + 7)].subject_id.nunique()
    print(f"creatinine at day {k}±7 after ICU admission (any setting): {s / alive.subject_id.nunique():.3f}")
# readmissions and dialysis / ESKD codes after index discharge
ra = adm.merge(alive[["subject_id", "dischtime"]].rename(columns={"dischtime": "idx_dis"}), on="subject_id")
ra = ra[ra.admittime > ra.idx_dis]
ra["dd"] = (ra.admittime - ra.idx_dis).dt.days
for k in (30, 90): print(f"readmitted within {k} d: {ra[ra.dd <= k].subject_id.nunique() / alive.subject_id.nunique():.3f}")
pr = pd.read_csv(M / "hosp/procedures_icd.csv.gz", usecols=["hadm_id", "icd_code"], dtype={"icd_code": str})
dx = pd.read_csv(M / "hosp/diagnoses_icd.csv.gz", usecols=["hadm_id", "icd_code"], dtype={"icd_code": str})
r90 = ra[ra.dd <= 90]
dia = pr[pr.hadm_id.isin(r90.hadm_id) & pr.icd_code.str.match(r"^(3995|5498|5A1D)")].hadm_id
esk = dx[dx.hadm_id.isin(r90.hadm_id) & dx.icd_code.str.match(r"^(Z992|V4511|N186|5856)")].hadm_id
print("dialysis procedure on readmission <=90 d:", r90[r90.hadm_id.isin(dia)].subject_id.nunique() / alive.subject_id.nunique())
print("ESKD/dialysis-status code on readmission <=90 d:", r90[r90.hadm_id.isin(esk)].subject_id.nunique() / alive.subject_id.nunique())
# outpatient/ESKD history before index (exclusion candidates)
idx_dx = dx[dx.hadm_id.isin(c.hadm_id) & dx.icd_code.str.match(r"^(Z992|V4511|N186|5856)")].hadm_id.nunique()
print("index admission with ESKD/dialysis-status code:", idx_dx, "of", len(c))
print("year by anchor group check:", c.anchor_year_group.value_counts().to_dict())
