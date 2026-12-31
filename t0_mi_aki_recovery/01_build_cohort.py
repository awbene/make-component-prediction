"""
Step 1: landmark cohort of ICU patients with AKI (POPULATION=all) or with AKI and acute myocardial infarction
(POPULATION=mi), from reprodICU (MIMIC-IV v3.1; eICU-CRD 2.0 for external validation).

Time axis (hours relative to ICU admission; hour bin k covers (k, k+1]):
  t0        first KDIGO criterion in the ICU (creatinine or urine output)
  L         t0 + 48 h (landmark; LANDMARK_H env var for sensitivity analyses)
  context   t0 - 24 h to L for the time-series model; tabular features from t0-24 h to L
  outcome   (L, E], E = min(t0 + 7 d, ICU discharge)

Outcomes (columns; the model script selects one):
  y_cr7  creatinine-based recovery at a FIXED day 7 (t0 + 7 d): alive at day 7 (in-hospital death or, in MIMIC-IV,
         death after discharge), no kidney replacement therapy (KRT) after L (ICU records; MIMIC-IV also ward KRT
         procedure codes) and last creatinine in (L, t0 + 7 d] < 1.5 x baseline, using ICU and (MIMIC-IV) ward
         laboratory values. eICU has no ward laboratory values, so its creatinine is censored at ICU discharge.
  y      composite (recovery by day 7 or ICU discharge if earlier): alive at E, no KRT in the 48 h before E or after L,
         last creatinine in (L, E] < 1.5 x baseline and no urine criterion (<0.5 ml/kg/h over 6 h) in the 24 h
         before E. Variants: y_ibw (urine per ideal body weight), y_imp / y_cr7_imp (missing creatinine counted as
         recovered), uo_cov_last24 (hourly urine coverage in the 24 h before E).
Death and KRT count as non-recovery. Patients without an assessable outcome stay in the file with a missing value.

Baseline creatinine: lowest MIMIC-IV hosp value 7-365 days before hospital admission; otherwise the lowest value
from hospital admission to t0 (BASELINE_MODE=backcalc: otherwise the creatinine back-calculated for eGFR 75
ml/min/1.73 m2, CKD-EPI 2021). Only aggregate counts are printed (no patient-level data leave this machine).
Output: data/cohort.parquet (one row per patient), data/series.npz (hourly arrays for t0-alpha), results/flow.json
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

HERE = Path(__file__).resolve().parent
P = Path(os.environ.get("REPRODICU_DIR", Path.home() / "reprodICU_output" / "reprodICU_mimic4"))
MIMIC = Path(os.environ.get("MIMIC4_DIR", Path.home() / "Downloads" / "mimic-iv-3.1"))
LM = int(os.environ.get("LANDMARK_H", 48))          # landmark, hours after t0
PRE = 24                                             # context hours before t0
END = 7 * 24                                         # outcome horizon, hours after t0
H = END - LM                                         # forecast horizon for t0-alpha
SUFFIX = ("" if LM == 48 else f"_L{LM}") + os.environ.get("DATA_TAG", "")   # e.g. "_eicu"
(HERE / "data").mkdir(exist_ok=True)
(HERE / "results").mkdir(exist_ok=True)
S = 3600.0
flow = []


def step(label, n):
    flow.append({"step": label, "n": int(n)})
    print(f"{label}: {n:,}", flush=True)


ID = "Global ICU Stay ID"
T = "Time Relative to Admission (seconds)"

# ---------------------------------------------------------------- population -------------------------------------
pi = pl.read_parquet(P / "patient_information.parquet").select(
    ID, "Global Person ID", "Global Hospital Stay ID", "ICU Stay ID", "Person ID",
    pl.col("Admission Age (years)").alias("age"), pl.col("Gender").cast(pl.String).alias("sex"),
    pl.col("Admission Weight (kg)").alias("weight"), pl.col("Admission Year").alias("year"),
    pl.col("ICU Length of Stay (days)").alias("icu_los"), pl.col("Pre-ICU Length of Stay (days)").alias("pre_icu"),
    pl.col("Mortality in ICU").alias("icu_death"), pl.col("Mortality in Hospital").alias("hosp_death"),
    pl.col("Time Relative to First ICU Admission (seconds)").alias("t_first"),
    pl.col("Admission Height (cm)").alias("height"), pl.col("Ethnicity").cast(pl.String).alias("ethnicity"),
    pl.col("Care Site").cast(pl.String).alias("care_site"), pl.col("Hospital Length of Stay (days)").alias("hosp_los"),
    pl.col("Mortality After ICU Discharge (days)").alias("death_after_icu_days"))
step("ICU stays in reprodICU (" + ("eICU-CRD" if "eicu" in os.environ.get("DATA_TAG", "") else "MIMIC-IV") + ")", len(pi))

dx = pl.read_parquet(P / "diagnoses.parquet").with_columns(
    pl.col("Diagnosis ICD-9 Code").str.replace_all(r"\.", "").fill_null("").alias("i9"),
    pl.col("Diagnosis ICD-10 Code").str.replace_all(r"\.", "").fill_null("").alias("i10"),
    pl.col("Diagnosis Description").str.to_lowercase().fill_null("").alias("desc"))
hs = "Global Hospital Stay ID"


def stays_with(expr):
    return dx.filter(expr)[hs].unique().implode()


POP = os.environ.get("POPULATION", "mi")            # "mi" (acute MI) or "all" (all ICU patients)
if POP == "mi":
    pi = pi.filter(pl.col(hs).is_in(stays_with(pl.col("i9").str.starts_with("410")
                                                | pl.col("i10").str.contains(r"^I2[12]"))))
    step("ICU stays during a hospital stay with acute MI", len(pi))
else:
    step("ICU stays (all diagnoses)", len(pi))
pi = pi.filter(pl.col("age") >= 18)
step("adults (>=18 years)", len(pi))
eskd = stays_with(pl.col("i9").str.contains(r"^(5855|5856|V4511|V420)") | pl.col("i10").str.contains(r"^(N185|N186|Z992|Z940)")
                  | pl.col("desc").str.contains("end stage renal|stage 5 chronic kidney"))
pi = pi.filter(~pl.col(hs).is_in(eskd))
step("after excluding CKD G5/ESKD, chronic dialysis, kidney transplant", len(pi))
EICU = "eicu" in os.environ.get("DATA_TAG", "")
# eICU wording for chronic dialysis (excluded) and for RRT events; never matches MIMIC-IV descriptions
EICU_CHRONIC = (r"|dialysis - .*for chronic renal failure|arteriovenous shunt for renal dialysis|dialysis access surgery"
                if EICU else "")
EICU_RRT = (r"|^renal - dialysis - (hemodialysis|c v v h|c a v h|sled|peritoneal dialysis)"
            r"|treatment of hyper(kalemia|phosphatemia) - dialysis|drug removal measures - hemodialysis" if EICU else "")
pr = pl.read_parquet(P / "procedures.parquet").with_columns(
    pl.col("Procedure Description").str.to_lowercase().fill_null("").alias("desc"))
excl_pr = pr.filter(pl.col("desc").str.contains(r"nephrostom|kidney transplant|transplantation of (right|left) kidney|"
                                                 r"irrigation of other indwelling urinary|bladder irrigation"
                                                 + EICU_CHRONIC))[hs].unique()
pi = pi.filter(~pl.col(hs).is_in(excl_pr.implode()))
step("after excluding nephrostomy, kidney transplantation, bladder irrigation (procedures)", len(pi))
pi = pi.filter(pl.col("weight").is_not_null() & (pl.col("weight") >= 30) & (pl.col("weight") <= 300))
step("after excluding missing or implausible weight", len(pi))
pi = pi.filter(pl.col("icu_los").is_not_null())
step("after excluding missing ICU length of stay", len(pi))
ids = pi[ID].implode()

# ---------------------------------------------------------------- raw time series -------------------------------
lab_map = {"Creatinine": "cr", "Urea nitrogen": "bun", "Potassium": "k", "Bicarbonate": "hco3", "Lactate": "lac",
           "Hemoglobin": "hb"}
labs = (pl.scan_parquet(P / "timeseries_labs.parquet").filter(pl.col(ID).is_in(ids))
        .select(ID, pl.col(T).alias("t"),
                *[(pl.when(pl.col(c).struct.field("system").str.contains("Serum|Plasma|Blood|^Bld|Arterial|Venous")
                           | pl.col(c).struct.field("system").is_null()).then(pl.col(c).struct.field("value"))
                   if c == "Creatinine" else pl.col(c).struct.field("value")).alias(s) for c, s in lab_map.items()])
        .collect())
labs = labs.with_columns(pl.when((pl.col("cr") > 0.1) & (pl.col("cr") < 25)).then(pl.col("cr")).alias("cr"))

IOF = P / "timeseries_intakeoutput_balanced.parquet"
io_cols = pl.scan_parquet(IOF).collect_schema().names()
# per-record net balance = all intakes - all outputs. NB: reprodICU's own "Fluid balance" column is the running
# (cumulative) total per ICU stay, so it is not used here.
in_cols = [x for x in io_cols if "intake" in x.lower()]
out_cols = [x for x in io_cols if "output" in x.lower()]
net_bal = (pl.sum_horizontal(pl.lit(0.0), *[pl.col(x) for x in in_cols], ignore_nulls=True)
           - pl.sum_horizontal(pl.lit(0.0), *[pl.col(x) for x in out_cols], ignore_nulls=True))
uo_col = "Urine output" if "Urine output" in io_cols else "Fluid output urine in and out urethral catheter"
neph_col = "Fluid output urine nephrostomy"
irr_col = "Fluid intake urinary bladder irrigation"
io = (pl.scan_parquet(IOF).filter(pl.col(ID).is_in(ids))
      .select(ID, pl.col(T).alias("t"), pl.col(uo_col).alias("uo"),
              (pl.col(neph_col) if neph_col in io_cols else pl.lit(None, pl.Float64)).alias("neph"),
              (pl.col(irr_col) if irr_col in io_cols else pl.lit(None, pl.Float64)).alias("irr"),
              net_bal.alias("bal"))
      .collect())

meds = (pl.scan_parquet(P / "medications.parquet").filter(pl.col(ID).is_in(ids))
        .filter(pl.col("Drug Administration Route").is_not_null())          # ICU input events (time-stamped)
        .with_columns(pl.col("Drug Name").str.to_lowercase().alias("dn"))
        .select(ID, "dn", pl.col("Drug is Continuous Infusion").alias("cont"), pl.col("Drug Amount").alias("amt"),
                pl.col("Drug Amount Unit").alias("unit"),
                pl.col("Drug Start Relative to Admission (seconds)").alias("ts"),
                pl.col("Drug End Relative to Admission (seconds)").alias("te"))
        .collect())
meds = meds.with_columns(
    pl.when(pl.col("dn").str.contains("furosemide|lasix")).then(1.0)
    .when(pl.col("dn").str.contains("bumetanide|bumex")).then(40.0)
    .when(pl.col("dn").str.contains("torsemide")).then(2.0).otherwise(None).alias("furo_eq"),
    pl.col("dn").str.contains("norepinephrine|^epinephrine|vasopressin|dopamine|phenylephrine|angiotensin").alias("vaso"),
    pl.col("dn").str.contains("dobutamine|milrinone").alias("ino"))

rrt_desc = r"^continuous renal replacement therapy$|^hemodialysis$|^peritoneal dialysis$|ultrafiltration" + EICU_RRT
rrt = (pr.filter(pl.col(ID).is_in(ids) & pl.col("desc").str.contains(rrt_desc)
                 & pl.col("Procedure Start Relative to Admission (seconds)").is_not_null())
       .select(ID, pl.col("Procedure Start Relative to Admission (seconds)").alias("ts"),
               pl.col("Procedure End Relative to Admission (seconds)").alias("te")))
if (P / "timeseries_extracorporeal.parquet").exists():
    ec = pl.scan_parquet(P / "timeseries_extracorporeal.parquet")
    rcols = [c for c in ec.collect_schema().names() if "Renal replacement" in c or "renal replacement" in c]
    if rcols:
        e = (ec.filter(pl.col(ID).is_in(ids)).filter(pl.any_horizontal([pl.col(c).is_not_null() for c in rcols]))
             .select(ID, pl.col(T).alias("ts"), pl.col(T).alias("te")).collect())
        rrt = pl.concat([rrt, e.with_columns(pl.col("ts").cast(pl.Float64), pl.col("te").cast(pl.Float64))],
                        how="vertical_relaxed")

has_vitals = (P / "timeseries_vitals.parquet").exists()
if has_vitals:
    vc = pl.scan_parquet(P / "timeseries_vitals.parquet").collect_schema().names()
    mapc = [c for c in ["Invasive mean arterial pressure", "Non-invasive mean arterial pressure"] if c in vc]
    vit = (pl.scan_parquet(P / "timeseries_vitals.parquet").filter(pl.col(ID).is_in(ids))
           .select(ID, pl.col(T).alias("t"), pl.coalesce(mapc).alias("map")).collect())
    vit = vit.with_columns(pl.when((pl.col("map") > 20) & (pl.col("map") < 200)).then(pl.col("map")).alias("map"))

# pre-admission baseline creatinine (MIMIC-IV hosp, 7-365 days before hospital admission); not available for eICU
base_pre, hosp_cr, intime, ward_krt = {}, {}, {}, {}
BASELINE_MODE = os.environ.get("BASELINE_MODE", "default")
if os.environ.get("PREADM_BASELINE", "1") == "1":
    icu = pd.read_csv(MIMIC / "icu" / "icustays.csv.gz", usecols=["subject_id", "hadm_id", "stay_id", "intime"])
    adm = pd.read_csv(MIMIC / "hosp" / "admissions.csv.gz", usecols=["hadm_id", "admittime"])
    icu = icu.merge(adm, on="hadm_id").assign(intime=lambda d: pd.to_datetime(d.intime),
                                              admittime=lambda d: pd.to_datetime(d.admittime))
    icu = icu[icu.stay_id.astype(str).isin(pi["ICU Stay ID"].to_list())]
    le = (pl.scan_parquet(MIMIC / "hosp" / "labevents.parquet")
          .filter((pl.col("itemid") == 50912) & pl.col("subject_id").is_in(icu.subject_id.unique().tolist()))
          .select("subject_id", "charttime", "valuenum").collect().to_pandas())
    le["charttime"] = pd.to_datetime(le.charttime)
    le = le[(le.valuenum > 0.1) & (le.valuenum < 25)].merge(icu[["subject_id", "stay_id", "admittime"]], on="subject_id")
    d = (le.admittime - le.charttime).dt.total_seconds() / 86400
    pre = le[(d >= 7) & (d <= 365)].groupby("stay_id").valuenum.min()
    base_pre = {f"mimic4-{k}": v for k, v in pre.items()}
    # ward (whole hospital stay) creatinine for the fixed day-7 endpoint, hours relative to ICU admission
    adm2 = pd.read_csv(MIMIC / "hosp" / "admissions.csv.gz", usecols=["hadm_id", "dischtime"])
    icu2 = icu.merge(adm2, on="hadm_id").assign(dischtime=lambda d_: pd.to_datetime(d_.dischtime))
    lh = le.drop(columns="admittime").merge(icu2[["stay_id", "intime", "admittime", "dischtime"]], on="stay_id")
    lh = lh[(lh.charttime >= lh.admittime) & (lh.charttime <= lh.dischtime)]
    lh = lh.assign(t=(lh.charttime - lh.intime).dt.total_seconds())
    hosp_cr = {f"mimic4-{k}": (g.t.to_numpy(), g.valuenum.to_numpy()) for k, g in lh.groupby("stay_id")}
    intime = {f"mimic4-{k}": v for k, v in zip(icu2.stay_id, icu2.intime)}
    pic = pd.read_csv(MIMIC / "hosp" / "procedures_icd.csv.gz", usecols=["hadm_id", "chartdate", "icd_code"],
                      dtype={"icd_code": str})
    pic = pic[pic.hadm_id.isin(icu2.hadm_id) & pic.icd_code.str.match(r"^(3995|5498|5A1D)")]
    pic = pic.merge(icu2[["hadm_id", "stay_id"]], on="hadm_id").assign(chartdate=lambda d_: pd.to_datetime(d_.chartdate))
    ward_krt = {f"mimic4-{k}": g.chartdate.dt.normalize().to_numpy() for k, g in pic.groupby("stay_id")}

# ---------------------------------------------------------------- per-stay processing -----------------------------
def part(df):
    return {k[0]: g for k, g in df.partition_by(ID, as_dict=True).items()}


labs_d, io_d, med_d, rrt_d = part(labs), part(io), part(meds), part(rrt)
vit_d = part(vit) if has_vitals else {}


def hourly_urine(g, n_lo, n_hi, w):
    """Hourly urine volume (ml) for bins n_lo..n_hi-1; volume spread over the interval since the previous record
    (at most 6 h, gaps beyond that stay missing). 0 ml records count as anuria. Returns ml/kg/h."""
    g = g.filter(pl.col("uo").is_not_null()).sort("t")
    out = np.full(n_hi - n_lo, np.nan)
    if g.height == 0:
        return out
    t, v = g["t"].to_numpy(), np.clip(g["uo"].to_numpy(), 0, 3000)
    prev = np.r_[t[0] - S, t[:-1]]
    for ti, vi, pv in zip(t, v, prev):
        k = int(np.ceil(ti / S)) - 1
        n = int(np.clip(round((ti - pv) / S), 1, 6))
        for j in range(k - n + 1, k + 1):
            if n_lo <= j < n_hi:
                i = j - n_lo
                out[i] = (0 if np.isnan(out[i]) else out[i]) + vi / n
    return out / w


def uo_stage(u):
    """KDIGO urine stage at the end of each hourly bin (needs a complete window)."""
    n = len(u)
    st = np.zeros(n)
    for k in range(n):
        for hrs, thr, s in ((6, 0.5, 1), (12, 0.5, 2), (24, 0.3, 3)):
            if k + 1 >= hrs:
                w = u[k + 1 - hrs:k + 1]
                if not np.isnan(w).any() and w.mean() < thr:
                    st[k] = max(st[k], s)
        if k + 1 >= 12:
            w = u[k - 11:k + 1]
            if not np.isnan(w).any() and (w == 0).all():
                st[k] = 3
    return st


def cr_stages(tc, vc, base):
    """KDIGO creatinine stage at each measurement; reference = pre-admission baseline or running minimum."""
    st = np.zeros(len(vc))
    for j in range(len(vc)):
        prior = vc[:j]
        ref = base if base is not None else (prior.min() if j else vc[0])
        ref = min(ref, prior.min()) if (base is None and j) else ref
        w48 = vc[(tc >= tc[j] - 48 * S) & (tc < tc[j])]
        rise = vc[j] - w48.min() if len(w48) else 0
        r = vc[j] / ref
        s = 1 if (r >= 1.5 or rise >= 0.3) else 0
        s = 2 if r >= 2 else s
        s = 3 if (r >= 3 or (vc[j] >= 4 and s >= 1)) else s
        st[j] = s
    return st


def egfr(cr, age, female):
    k, a = (0.7, -0.241) if female else (0.9, -0.302)
    return 142 * min(cr / k, 1) ** a * max(cr / k, 1) ** -1.2 * 0.9938 ** age * (1.012 if female else 1)


def backcalc_cr(age, female, target=75.0):
    """Creatinine (mg/dl) giving eGFR = target with CKD-EPI 2021 (bisection; eGFR decreases with creatinine)."""
    lo, hi = 0.1, 10.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if egfr(mid, age, female) > target else (lo, mid)
    return (lo + hi) / 2


def ibw(height, female):
    """Devine ideal body weight (kg); None if height is missing or implausible."""
    if height is None or not (120 <= height <= 220):
        return None
    return (45.5 if female else 50.0) + 0.91 * (height - 152.4)


rows, X_ser, reasons = [], [], {}
CH = ["urine_mlkgh", "creatinine", "diuretic_mg", "vasopressor", "inotrope", "net_balance_ml", "map"]


def drop(r):
    reasons[r] = reasons.get(r, 0) + 1


pid_seen = set()
for r in pi.sort(["Global Person ID", "t_first"]).iter_rows(named=True):
    sid, w = r[ID], float(r["weight"])
    los_h = r["icu_los"] * 24
    gl = labs_d.get(sid)
    gi = io_d.get(sid)
    if gl is None or gi is None:
        drop("no creatinine or urine data"); continue
    crd = gl.filter(pl.col("cr").is_not_null()).sort("t")
    tc, vc = crd["t"].to_numpy(), crd["cr"].to_numpy()
    if len(vc) == 0:
        drop("no creatinine or urine data"); continue
    hosp_lo = -r["pre_icu"] * 24 * S if r["pre_icu"] is not None else -np.inf
    keep = tc >= hosp_lo
    tc, vc = tc[keep], vc[keep]
    if len(vc) == 0:
        drop("no creatinine or urine data"); continue
    base = base_pre.get(sid)
    if base is None and BASELINE_MODE == "backcalc":
        base = backcalc_cr(r["age"], r["sex"] == "Female")
    n_hi = int(np.ceil(los_h)) + 1
    u = hourly_urine(gi, 0, max(n_hi, 1), w)
    ust = uo_stage(u)
    cst = cr_stages(tc, vc, base)
    # t0: first criterion in the ICU (hour bin end)
    c_icu = np.where((cst >= 1) & (tc >= 0) & (tc <= los_h * S))[0]
    t0_cr = np.ceil(tc[c_icu[0]] / S) if len(c_icu) else np.inf
    u_idx = np.where(ust >= 1)[0]
    t0_uo = u_idx[0] + 1 if len(u_idx) else np.inf
    t0 = min(t0_cr, t0_uo)
    if not np.isfinite(t0):
        drop("no AKI in the ICU"); continue
    if r["Global Person ID"] in pid_seen:
        drop("not the first ICU stay with AKI of the patient"); continue
    pid_seen.add(r["Global Person ID"])
    t0 = int(t0)
    L = t0 + LM
    E = min(t0 + END, los_h)
    aki_type = "both" if (t0_cr <= t0 + LM and t0_uo <= t0 + LM) else ("creatinine" if t0_cr < t0_uo else "urine")
    # RRT
    gr = rrt_d.get(sid)
    rrt_t = np.sort(gr["ts"].to_numpy() / S) if gr is not None and gr.height else np.array([])
    rrt_te = (np.nan_to_num(gr.sort("ts")["te"].to_numpy() / S, nan=0) if gr is not None and gr.height else np.array([]))
    reached = {"died_before_L": r["icu_death"] and los_h <= L, "rrt_before_L": bool((rrt_t <= L).any()),
               "left_icu_before_L": (not r["icu_death"]) and los_h <= L}
    base_rec = base if base is not None else vc[(tc <= t0 * S)].min() if (tc <= t0 * S).any() else vc[0]
    rec = dict(sid=sid, person=r["Global Person ID"], year=r["year"], age=r["age"], female=r["sex"] == "Female",
               weight=w, t0=t0, t0_cr=t0_cr, t0_uo=t0_uo, aki_type=aki_type, baseline_cr=base_rec,
               baseline_pre_admission=base is not None, icu_death=r["icu_death"], hosp_death=r["hosp_death"],
               los_h=los_h, height=r["height"], ethnicity=r["ethnicity"], care_site=r["care_site"], **reached)
    # descriptive outcome for patients not at risk at L
    if reached["died_before_L"] or reached["rrt_before_L"] or reached["left_icu_before_L"]:
        rec["at_risk"] = False; rec["reason"] = [k for k, v in reached.items() if v][0]
        rows.append(rec); continue
    # AKI still present at L?
    lastL = np.where((tc <= L * S) & (tc > (L - 24) * S))[0]
    cr_stage_L = cst[lastL[-1]] if len(lastL) else 0
    ratio_L = vc[lastL[-1]] / base_rec if len(lastL) else np.nan
    cr_stage_L = max(cr_stage_L, 1 if ratio_L >= 1.5 else 0, 2 if ratio_L >= 2 else 0, 3 if ratio_L >= 3 else 0)
    uo_stage_L = ust[L - 1] if L - 1 < len(ust) else 0
    stage_L = max(cr_stage_L, uo_stage_L)
    if stage_L == 0:
        rec["at_risk"] = False; rec["reason"] = "recovered_before_L"
        rows.append(rec); continue
    cov = np.mean(~np.isnan(u[t0:L])) if L <= len(u) else 0
    rec.update(at_risk=True, stage_L=stage_L, cr_stage_L=cr_stage_L, uo_stage_L=uo_stage_L, urine_coverage=cov)
    # ---- outcome ----
    died = bool(r["icu_death"] and los_h <= t0 + END)
    rrt_48 = bool(((rrt_t > L) & (rrt_t <= E)).any() | ((rrt_t <= E) & (rrt_te >= E - 48)).any()) if len(rrt_t) else False
    rrt_any_after = bool((rrt_t > L).any() & (rrt_t <= E).any()) if len(rrt_t) else False
    after = np.where((tc > L * S) & (tc <= E * S))[0]
    cr_ok = (vc[after[-1]] < 1.5 * base_rec) if len(after) else np.nan
    Eh = int(np.floor(E))
    u_last = ust[max(L, Eh - 24):Eh] if Eh <= len(ust) else ust[max(L, Eh - 24):]
    uo_ok = not (u_last >= 1).any()
    if died:
        y, ycat = 0, "death"
    elif rrt_48 or rrt_any_after:
        y, ycat = 0, "rrt"
    elif len(after) == 0:
        y, ycat = np.nan, "no_creatinine_after_L"
    else:
        y = int(bool(cr_ok) and uo_ok)
        ycat = "recovered" if y else ("creatinine" if not cr_ok and uo_ok else "urine" if cr_ok else "both")
    rec.update(y=y, outcome_detail=ycat, cr_recovered=cr_ok, uo_recovered=uo_ok, E=E,
               discharged_before_day7=bool(los_h < t0 + END and not r["icu_death"]))
    # composite variants: urine coverage before E, ideal body weight, missing creatinine counted as recovered
    seg = u[max(L, Eh - 24):Eh]
    rec["uo_cov_last24"] = float(np.mean(~np.isnan(seg))) if len(seg) else 0.0
    wi = ibw(r["height"], r["sex"] == "Female")
    rec["ibw_used"] = wi is not None
    ust_i = uo_stage(u * w / wi) if wi else ust
    ul_i = ust_i[max(L, Eh - 24):Eh] if Eh <= len(ust_i) else ust_i[max(L, Eh - 24):]
    uo_ok_i = not (ul_i >= 1).any()
    rec["y_ibw"] = (y if ycat in ("death", "rrt") else np.nan if len(after) == 0 else int(bool(cr_ok) and uo_ok_i))
    rec["y_imp"] = y if y == y else int(uo_ok)
    # ---- fixed day-7 creatinine endpoint (ICU + ward creatinine, in-hospital / post-discharge death, ward KRT) ----
    day7 = t0 + END
    pre_icu = r["pre_icu"] or 0
    hosp_dis_h = ((r["hosp_los"] or 0) - pre_icu) * 24 if r["hosp_los"] is not None else np.inf
    if r["icu_death"]:
        death_h = los_h
    elif r["hosp_death"]:
        death_h = hosp_dis_h
    elif r["death_after_icu_days"] is not None and r["death_after_icu_days"] == r["death_after_icu_days"]:
        death_h = los_h + 24 * r["death_after_icu_days"]
    else:
        death_h = np.inf
    died7 = bool(death_h <= day7)
    krt7 = bool(((rrt_t > L) & (rrt_t <= day7)).any()) if len(rrt_t) else False
    if sid in ward_krt and sid in intime:
        d_icu_out = (intime[sid] + pd.Timedelta(hours=los_h)).normalize().to_datetime64()
        d_day7 = (intime[sid] + pd.Timedelta(hours=day7)).normalize().to_datetime64()
        krt7 = krt7 or bool(((ward_krt[sid] > d_icu_out) & (ward_krt[sid] <= d_day7)).any())
    ta, va = tc, vc
    if sid in hosp_cr:
        ta, va = np.r_[tc, hosp_cr[sid][0]], np.r_[vc, hosp_cr[sid][1]]
    w7 = np.where((ta > L * S) & (ta <= day7 * S))[0]
    last7 = w7[np.argmax(ta[w7])] if len(w7) else None
    cr7_ok = (va[last7] < 1.5 * base_rec) if last7 is not None else np.nan
    if died7:
        y7, c7 = 0, "death"
    elif krt7:
        y7, c7 = 0, "rrt"
    elif last7 is None:
        y7, c7 = np.nan, "no_creatinine_after_L"
    else:
        y7, c7 = int(bool(cr7_ok)), ("recovered" if cr7_ok else "creatinine")
    rec.update(y_cr7=y7, outcome7_detail=c7, y_cr7_imp=(y7 if y7 == y7 else 1),
               cr7_from_ward=bool(last7 is not None and ta[last7] > los_h * S),
               cr7_last_h_before_day7=(day7 - ta[last7] / S) if last7 is not None else np.nan,
               icu_discharge_before_day7=bool(los_h < day7 and not r["icu_death"]),
               hosp_discharge_before_day7_alive=bool(hosp_dis_h < day7 and death_h > hosp_dis_h))
    # ---- hourly context t0-24 .. L (bins), arrays for t0-alpha ----
    lo, hi = t0 - PRE, L
    ctx = np.full((len(CH), hi - lo), np.nan)
    uu = hourly_urine(gi, lo, hi, w)
    ctx[0] = uu
    for tt, vv in zip(tc, vc):
        k = int(np.ceil(tt / S)) - 1
        if lo <= k < hi:
            ctx[1, k - lo] = vv
    gm = med_d.get(sid)
    ctx[2:5] = 0
    if gm is not None:
        for m in gm.iter_rows(named=True):
            ts, te = (m["ts"] or 0) / S, (m["te"] or m["ts"] or 0) / S
            k0, k1 = int(np.floor(ts)), max(int(np.ceil(te)), int(np.floor(ts)) + 1)
            if k1 <= lo or k0 >= hi:
                continue
            if m["furo_eq"] is not None and m["amt"] is not None and m["unit"] == "mg":
                n = k1 - k0
                for k in range(max(k0, lo), min(k1, hi)):
                    ctx[2, k - lo] += m["amt"] * m["furo_eq"] / n
            if m["vaso"] and m["cont"]:
                ctx[3, max(k0, lo) - lo:min(k1, hi) - lo] = 1
            if m["ino"] and m["cont"]:
                ctx[4, max(k0, lo) - lo:min(k1, hi) - lo] = 1
    gio = gi.with_columns((pl.col("t") / S).ceil().cast(pl.Int64).alias("k") - 1)
    bal = gio.group_by("k").agg(pl.col("bal").sum().alias("b"))
    for k, b in bal.iter_rows():
        if lo <= k < hi:
            ctx[5, k - lo] = b
    if lo < 0:
        ctx[5, :-lo] = np.nan                          # no intake/output before ICU admission
    if has_vitals and sid in vit_d:
        gv = vit_d[sid].filter(pl.col("map").is_not_null()).with_columns(
            ((pl.col("t") / S).ceil().cast(pl.Int64) - 1).alias("k")).group_by("k").agg(pl.col("map").median())
        for k, v in gv.iter_rows():
            if lo <= k < hi:
                ctx[6, k - lo] = v
    # irrigation / nephrostomy in the predictor window -> exclusion
    win = gi.filter((pl.col("t") > lo * S) & (pl.col("t") <= hi * S))
    rec["irrigation_or_nephrostomy"] = bool(win["neph"].fill_null(0).sum() > 0 or win["irr"].fill_null(0).sum() > 0)
    # ---- tabular features ----
    U = ctx[0, PRE:]                                   # t0 .. L
    f = {}
    for b in range(LM // 6):
        blk = U[6 * b:6 * b + 6]
        f[f"uo_blk{b + 1}"] = np.nanmean(blk) if (~np.isnan(blk)).any() else np.nan
    for a, z in [(a_, a_ + 24) for a_ in range(0, LM, 24)]:          # consecutive 24-h windows t0..L
        seg = U[a:z]
        f[f"uo_mean_{a}_{z}"] = np.nanmean(seg) if (~np.isnan(seg)).any() else np.nan
        f[f"h_lt05_{a}_{z}"] = np.sum(seg < 0.5)
        f[f"h_lt03_{a}_{z}"] = np.sum(seg < 0.3)
        f[f"h_anuria_{a}_{z}"] = np.sum(seg < 0.01)
        run = best = 0
        for x in seg:
            run = run + 1 if x < 0.5 else 0
            best = max(best, run)
        f[f"longest_olig_{a}_{z}"] = best
    last24 = U[-24:]
    ok = ~np.isnan(last24)
    f["uo_slope_last24"] = np.polyfit(np.arange(24)[ok], last24[ok], 1)[0] if ok.sum() >= 6 else np.nan
    blocks = np.array([f[f"uo_blk{b + 1}"] for b in range(LM // 6)])
    hit = np.where(blocks > 0.5)[0]
    f["h_to_first_block_gt05"] = 6 * (hit[0] + 1) if len(hit) else LM + 6
    D = ctx[2, PRE:]
    dose_idx = np.where(D > 0)[0]
    resp = []
    for k in dose_idx:
        if k + 6 <= len(U) and D[k] > 0:
            resp.append(np.nansum(U[k:k + 6] * w) / D[k])
    f["diuretic_total_mg"] = D.sum()
    f["diuretic_response_ml_per_mg"] = np.median(resp) if resp else np.nan
    f["vasopressor_hours"] = ctx[3, PRE:].sum()
    f["inotrope_hours"] = ctx[4, PRE:].sum()
    f["cum_balance_ml"] = np.nansum(ctx[5, PRE:])
    vh = ctx[3, PRE:] > 0
    f["uo_under_vaso"] = np.nanmean(U[vh]) if vh.any() and (~np.isnan(U[vh])).any() else np.nan
    f["map_mean"] = np.nanmean(ctx[6, PRE:]) if (~np.isnan(ctx[6, PRE:])).any() else np.nan
    # labs: last value in (L-24 h, L]
    gl2 = gl.filter((pl.col("t") > (L - 24) * S) & (pl.col("t") <= L * S)).sort("t")
    for s in ["cr", "bun", "k", "hco3", "lac", "hb"]:
        v = gl2[s].drop_nulls()
        f[f"{s}_L"] = v[-1] if len(v) else np.nan
    win_c = np.where((tc > (t0 - PRE) * S) & (tc <= L * S))[0]
    f["cr_slope_per_day"] = (np.polyfit(tc[win_c] / S / 24, vc[win_c], 1)[0] if len(win_c) >= 2 else np.nan)
    f["cr_peak_ratio"] = vc[win_c].max() / base_rec if len(win_c) else np.nan
    f["cr_L_ratio"] = f["cr_L"] / base_rec if f["cr_L"] == f["cr_L"] else np.nan
    f["baseline_egfr"] = egfr(base_rec, r["age"], r["sex"] == "Female")
    rec.update(f)
    rec["series_idx"] = len(X_ser)
    X_ser.append(ctx.astype(np.float32))
    rows.append(rec)

for k, v in reasons.items():
    step(f"excluded: {k}", v)
df = pd.DataFrame(rows)
step("first ICU stay with AKI in the ICU (patients)", len(df))
for k in ["died_before_L", "rrt_before_L", "left_icu_before_L", "recovered_before_L"]:
    step(f"not at risk at landmark: {k}", (df.reason == k).sum() if "reason" in df else 0)
c = df[df.at_risk == True].copy()  # noqa: E712
step(f"at risk at the {LM}-h landmark (AKI persists, alive, no RRT, in ICU)", len(c))
c = c[c.irrigation_or_nephrostomy == False]  # noqa: E712
step("after excluding bladder irrigation / nephrostomy output in the predictor window", len(c))
c = c[c.urine_coverage >= 0.8]
step("after excluding <80% hourly urine coverage from t0 to landmark", len(c))
# outcome availability (patients without an assessable outcome stay in the file; each analysis drops its own)
step("day-7 creatinine endpoint assessable (creatinine after the landmark, death or KRT)", c.y_cr7.notna().sum())
step("composite endpoint assessable (ICU creatinine after the landmark, death or KRT)", c.y.notna().sum())
step("non-recovery by day 7, creatinine endpoint", (c.y_cr7 == 0).sum())
step("non-recovery, composite endpoint", (c.y == 0).sum())
c["split"] = np.where(c.year <= int(os.environ.get("SPLIT_YEAR", 2016)), "development", "test")
for s in ["development", "test"]:
    step(f"{s} set (all at risk)", (c.split == s).sum())

df.drop(columns=[x for x in ["series_idx"] if x in df]).to_parquet(HERE / "data" / f"all_aki{SUFFIX}.parquet")
c.to_parquet(HERE / "data" / f"cohort{SUFFIX}.parquet")
np.savez_compressed(HERE / "data" / f"series{SUFFIX}.npz", X=np.stack(X_ser), channels=np.array(CH),
                    pre=PRE, landmark=LM, horizon=H)
json.dump({"landmark_h": LM, "has_vitals": has_vitals, "flow": flow}, open(HERE / "results" / f"flow{SUFFIX}.json", "w"),
          indent=1)
print("outcome detail (composite):", c.outcome_detail.value_counts().to_dict())
print("outcome detail (day-7 creatinine):", c.outcome7_detail.value_counts().to_dict())
print("AKI type:", c.aki_type.value_counts().to_dict())
