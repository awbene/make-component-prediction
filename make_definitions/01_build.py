"""
Step 1: landmark features (t0 + 24 h) and raw MAKE component data for the MIMIC-IV all-AKI cohort.

Reuses the data loading of t0_mi_aki_recovery/01_build_cohort.py (POPULATION=all, pre-admission baseline) and the
existing cohort file (all_aki_all.parquet: t0, baseline creatinine). Adds MIMIC-IV hosp data after the ICU stay:
all creatinine values (ward + outpatient + readmissions), date of death, hospital discharge, KRT procedure codes on the
index stay after ICU discharge and on readmissions, ESKD / dialysis-status codes on readmissions.
Times are hours relative to ICU admission. Output (local only): data/records.pkl, results/flow.json
(T0_MODE=cr: t0 = first creatinine criterion only -> data/records_cr.pkl, results/flow_cr.json; PROTOCOL section 11).
"""
import json
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

HERE = Path(__file__).resolve().parent
T0DIR = Path(os.environ.get("T0_DIR", HERE.parent / "t0_mi_aki_recovery"))   # shared cohort pipeline
os.environ.update(POPULATION="all", PREADM_BASELINE="1", LANDMARK_H="48")
src = (T0DIR / "01_build_cohort.py").read_text().splitlines()
cut = next(i for i, l in enumerate(src) if l.startswith("rows, X_ser, reasons"))
g = {"__file__": str(HERE / "01_build.py"), "__name__": "build"}
exec(compile("\n".join(src[:cut]), "01_build_cohort_head", "exec"), g)
for k in ("pi", "labs_d", "io_d", "med_d", "rrt_d", "vit_d", "base_pre", "intime", "ward_krt", "hourly_urine",
          "uo_stage", "cr_stages", "egfr", "backcalc_cr", "ID", "S", "MIMIC", "has_vitals"):
    globals()[k] = g[k]

LMH = 24                                             # landmark, hours after t0
T0_MODE = os.environ.get("T0_MODE", "any")          # "any" (creatinine or urine, primary) | "cr" (creatinine only; PROTOCOL 11)
TAG = "" if T0_MODE == "any" else "_cr"
FU = 120 * 24                                        # follow-up stored up to day 120 after ICU admission
coh = pd.read_parquet(T0DIR / "data" / "all_aki_all.parquet")
flow = [{"step": "first ICU stays with AKI (all diagnoses; existing cohort)", "n": len(coh)}]

# ------------------------------------------------------------------ MIMIC-IV hosp: follow-up data -------------
icu = pd.read_csv(MIMIC / "icu/icustays.csv.gz", usecols=["subject_id", "hadm_id", "stay_id", "intime", "outtime"],
                  parse_dates=["intime", "outtime"])
icu["sid"] = "mimic4-" + icu.stay_id.astype(str)
icu = icu[icu.sid.isin(coh.sid)]
adm = pd.read_csv(MIMIC / "hosp/admissions.csv.gz",
                  usecols=["subject_id", "hadm_id", "admittime", "dischtime", "deathtime"],
                  parse_dates=["admittime", "dischtime", "deathtime"])
pat = pd.read_csv(MIMIC / "hosp/patients.csv.gz", usecols=["subject_id", "dod"], parse_dates=["dod"])
icu = icu.merge(adm, on=["subject_id", "hadm_id"]).merge(pat, on="subject_id")
subj = icu.subject_id.unique().tolist()

le = (pl.scan_parquet(MIMIC / "hosp/labevents.parquet")
      .filter((pl.col("itemid") == 50912) & pl.col("subject_id").is_in(subj))
      .select("subject_id", "charttime", "valuenum").collect().to_pandas())
le["charttime"] = pd.to_datetime(le.charttime)
le = le[(le.valuenum > 0.1) & (le.valuenum < 25)]
le_d = {k: v.sort_values("charttime") for k, v in le.groupby("subject_id")}

pr = pd.read_csv(MIMIC / "hosp/procedures_icd.csv.gz", usecols=["subject_id", "hadm_id", "chartdate", "icd_code"],
                 dtype={"icd_code": str}, parse_dates=["chartdate"])
pr = pr[pr.subject_id.isin(subj) & pr.icd_code.str.match(r"^(3995|5498|5A1D)")]
pr_d = {k: v for k, v in pr.groupby("subject_id")}
dx = pd.read_csv(MIMIC / "hosp/diagnoses_icd.csv.gz", usecols=["subject_id", "hadm_id", "icd_code"],
                 dtype={"icd_code": str})
dx = dx[dx.subject_id.isin(subj) & dx.icd_code.str.match(r"^(Z992|V4511|N186|5856)")]
adm_s = adm[adm.subject_id.isin(subj)]
eskd_adm = adm_s[adm_s.hadm_id.isin(dx.hadm_id)]
eskd_d = {k: v.admittime.to_numpy() for k, v in eskd_adm.groupby("subject_id")}


def hrs(ts, t_in):
    return (pd.to_datetime(ts) - t_in) / pd.Timedelta(hours=1)


pirow = {r[ID]: r for r in pi.iter_rows(named=True)}
icu_i = icu.set_index("sid")
recs, reasons = [], {}


def drop(x):
    reasons[x] = reasons.get(x, 0) + 1


for c in coh.itertuples(index=False):
    sid = c.sid
    r = pirow.get(sid)
    if r is None or sid not in icu_i.index:
        drop("not found in source tables"); continue
    m = icu_i.loc[sid]
    t_in = m.intime
    los_h = r["icu_los"] * 24
    if T0_MODE == "cr":
        if not np.isfinite(c.t0_cr):
            drop("no creatinine-defined AKI in the ICU (T0_MODE=cr)"); continue
        t0 = int(c.t0_cr)
    else:
        t0 = int(c.t0)
    L = t0 + LMH
    # ---- death, discharge ----
    dis_h = hrs(m.dischtime, t_in)
    if pd.notna(m.deathtime):
        death_h = hrs(m.deathtime, t_in)
    elif r["icu_death"]:
        death_h = los_h
    elif pd.notna(m.dod):
        death_h = max(hrs(m.dod + pd.Timedelta(hours=12), t_in), dis_h)   # date only -> midday, not before discharge
    else:
        death_h = np.inf
    if r["hosp_death"] and not np.isfinite(death_h):
        death_h = dis_h
    # ---- KRT ----
    gr = rrt_d.get(sid)
    if gr is not None and gr.height:
        ts_ = gr["ts"].to_numpy() / S
        te_ = np.where(np.isnan(gr["te"].to_numpy().astype(float)), ts_ * S, gr["te"].to_numpy()) / S
        krt_icu = np.c_[ts_, np.maximum(te_, ts_)]
    else:
        krt_icu = np.zeros((0, 2))
    out_date = m.outtime.normalize()
    gp = pr_d.get(m.subject_id)
    krt_post = []                                    # hours (date midday) of KRT procedure codes after ICU discharge
    if gp is not None:
        sel = gp[(gp.chartdate > out_date) & (gp.chartdate >= m.admittime.normalize())]
        krt_post += list(hrs(sel.chartdate + pd.Timedelta(hours=12), t_in))
    if m.subject_id in eskd_d:
        a = pd.to_datetime(eskd_d[m.subject_id])
        krt_post += list(hrs(a[a > m.dischtime], t_in))
    krt_post = np.sort(np.array(krt_post, float))
    if death_h <= L:
        drop("death before landmark (t0 + 24 h)"); continue
    if (krt_icu[:, 0] <= L).any() or (krt_post <= L).any():
        drop("KRT before landmark"); continue
    if dis_h <= L:
        drop("hospital discharge before landmark"); continue
    # ---- ICU data up to the landmark ----
    gl, gi = labs_d.get(sid), io_d.get(sid)
    crd = gl.filter(pl.col("cr").is_not_null()).sort("t")
    tc, vc = crd["t"].to_numpy(), crd["cr"].to_numpy()
    hosp_lo = -r["pre_icu"] * 24 * S if r["pre_icu"] is not None else -np.inf
    keep = tc >= hosp_lo
    tc, vc = tc[keep], vc[keep]
    base_pa = base_pre.get(sid)
    base_ref = float(c.baseline_cr)
    w = float(r["weight"])
    cut_h = min(L, los_h)
    cst = cr_stages(tc, vc, base_pa)
    u = hourly_urine(gi, 0, max(L, 1), w)
    ust = uo_stage(u)
    inL = tc <= cut_h * S
    f = dict(age=r["age"], female=float(r["sex"] == "Female"), weight=w, baseline_cr=base_ref,
             baseline_egfr=egfr(base_ref, r["age"], r["sex"] == "Female"), baseline_pre=float(base_pa is not None),
             t0_h=t0, aki_cr_first=1.0 if T0_MODE == "cr" else float(c.t0_cr <= c.t0_uo), pre_icu_days=r["pre_icu"] or 0.0,
             left_icu_before_lm=float(los_h < L),
             cr_stage_max=cst[inL].max() if inL.any() else 0, uo_stage_max=ust[:int(cut_h)].max() if int(cut_h) else 0)
    f["stage_max"] = max(f["cr_stage_max"], f["uo_stage_max"])
    if inL.any():
        f["cr_last"] = vc[inL][-1]
        f["cr_ratio"] = f["cr_last"] / base_ref
        f["cr_peak_ratio"] = vc[inL].max() / base_ref
        wc = inL & (tc > (t0 - 24) * S)
        f["cr_slope"] = np.polyfit(tc[wc] / S / 24, vc[wc], 1)[0] if wc.sum() >= 2 and np.ptp(tc[wc]) > 0 else np.nan
    else:
        f.update(cr_last=np.nan, cr_ratio=np.nan, cr_peak_ratio=np.nan, cr_slope=np.nan)
    gL = gl.filter(pl.col("t") <= cut_h * S).sort("t")
    for v in ("bun", "k", "hco3", "lac", "hb"):
        s = gL[v].drop_nulls()
        f[v] = s[-1] if len(s) else np.nan
    U = u[t0:int(cut_h)] if int(cut_h) > t0 else np.array([np.nan])
    ok = ~np.isnan(U)
    f["uo_mean"] = np.nanmean(U) if ok.any() else np.nan
    f["uo_h_lt05"] = float(np.sum(U[ok] < 0.5)); f["uo_h_lt03"] = float(np.sum(U[ok] < 0.3))
    f["uo_h_anuria"] = float(np.sum(U[ok] < 0.01)); f["uo_coverage"] = float(ok.mean())
    lo_h, hi_h = max(t0 - 24, 0), cut_h
    vaso = ino = furo = 0.0
    gm = med_d.get(sid)
    if gm is not None:
        for mm in gm.iter_rows(named=True):
            ts, te = (mm["ts"] or 0) / S, (mm["te"] or mm["ts"] or 0) / S
            ov = max(0.0, min(te, hi_h) - max(ts, lo_h))
            if mm["vaso"] and mm["cont"]:
                vaso += ov
            if mm["ino"] and mm["cont"]:
                ino += ov
            if mm["furo_eq"] is not None and mm["amt"] is not None and mm["unit"] == "mg" and lo_h <= ts <= hi_h:
                furo += mm["amt"] * mm["furo_eq"]
    f.update(vaso_h=vaso, ino_h=ino, furo_mg=furo)
    b = gi.filter((pl.col("t") > lo_h * S) & (pl.col("t") <= hi_h * S))["bal"].sum()
    f["balance_ml"] = float(b) if b is not None else 0.0
    if has_vitals and sid in vit_d:
        mp = vit_d[sid].filter((pl.col("t") > lo_h * S) & (pl.col("t") <= hi_h * S))["map"].drop_nulls()
        f["map_mean"] = mp.mean() if len(mp) else np.nan
        f["map_min"] = mp.quantile(0.05) if len(mp) else np.nan
    else:
        f["map_mean"] = f["map_min"] = np.nan
    # ---- creatinine after the landmark (all settings) and baselines ----
    lab = le_d.get(m.subject_id)
    if lab is not None:
        th = hrs(lab.charttime, t_in).to_numpy()
        sel = (th > L) & (th <= FU)
        cr_t, cr_v = th[sel], lab.valuenum.to_numpy()[sel]
        adm_sel = (lab.charttime >= m.admittime).to_numpy() & (lab.charttime <= m.dischtime).to_numpy()
        first_hosp = lab.valuenum.to_numpy()[adm_sel][0] if adm_sel.any() else base_ref
    else:
        cr_t, cr_v, first_hosp = np.array([]), np.array([]), base_ref
    base_bc = base_pa if base_pa is not None else backcalc_cr(r["age"], r["sex"] == "Female")
    recs.append(dict(sid=sid, year=c.year, age=r["age"], female=r["sex"] == "Female", t0=t0, L=L, los_h=los_h,
                     dis_h=dis_h, death_h=death_h, krt_icu=krt_icu, krt_post=krt_post, cr_t=cr_t, cr_v=cr_v,
                     base={"ref": base_ref, "first": float(first_hosp), "backcalc": float(base_bc)},
                     ethnicity=c.ethnicity, feat=f))

for k, v in reasons.items():
    flow.append({"step": f"excluded: {k}", "n": v})
flow.append({"step": "analysed (alive, no KRT and in hospital at t0 + 24 h)", "n": len(recs)})
dev = sum(r_["year"] <= 2016 for r_ in recs)
flow += [{"step": "development (admission year <= 2016)", "n": dev}, {"step": "test (>= 2017)", "n": len(recs) - dev}]
for s in flow:
    print(f"{s['step']}: {s['n']:,}")
(HERE / "data").mkdir(exist_ok=True)
with open(HERE / "data" / f"records{TAG}.pkl", "wb") as fh:
    pickle.dump(recs, fh)
json.dump(flow, open(HERE / "results" / f"flow{TAG}.json", "w"), indent=1)
