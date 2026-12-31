"""
Step 6: external validation cohort from INSPIRE v1.4.2 (Seoul National University Hospital, Korea; surgical patients
admitted to the ICU after an operation). Mirrors 01_build.py (MIMIC-IV) as closely as the data allow.

Time: INSPIRE times are minutes on a per-patient axis; converted to hours relative to ICU admission (icuin_time).

Harmonisation with MIMIC-IV (deviations, see PROTOCOL.md section 10):
  - AKI and t0 by the KDIGO creatinine criterion only: ICU urine output is recorded in <5% of INSPIRE ICU stays.
    Urine-output features (uo_*) and uo_stage_max are missing; aki_cr_first = 1; stage_max = cr_stage_max.
  - Diagnoses are truncated to 3 ICD-10 characters (N18 = any CKD stage). Exclusion of CKD G5/ESKD is replaced by
    baseline eGFR < 15 (CKD-EPI 2021) and chronic dialysis by any dialysis record before the index admission;
    kidney transplantation by ICD-10-PCS 0TY0/0TY1 on any operation up to the index ICU stay or diagnosis T86.1
    unavailable (3 characters) -> Z94 (any transplant status) is NOT used because it is not kidney-specific.
    Nephrostomy: ICD-10-PCS 0T93/0T94/0T9B (drainage of kidney pelvis / bladder) on operations up to the ICU stay.
  - Medications carry no dose or infusion duration: vaso_h, ino_h, furo_mg and balance_ml are missing; proxies
    x_vaso_any, x_ino_any (any i.v. administration) and x_furo_n (number of furosemide administrations) in
    (t0 - 24 h, landmark] are stored separately for sensitivity analyses.
  - Mean arterial pressure from non-invasive MAP (ward_vitals nibp_mbp; invasive MAP not provided).
  - KRT = ward_vitals crrt == 1 (haemodialysis or CRRT, any location). Records during the index hospital stay are
    treated like ICU KRT records; records after index discharge (readmissions) like post-discharge KRT codes.
  - Death: in-hospital death time, else all-cause death date (national registry; day resolution -> midday, not
    before discharge).
  - Creatinine values are winsorised by the data provider (0.41-5.54 mg/dl); flag x_cr_capped records any capped
    value up to 120 days.
  - No calendar year (dates are shifted): the whole cohort is an external test set.
Only aggregate counts are printed. Output (local only): data/records_inspire.pkl, results/flow_inspire.json
"""
import os
import json
import pickle
from pathlib import Path

import numpy as np
import polars as pl

from make_core import egfr

HERE = Path(__file__).resolve().parent
D = Path(os.environ.get("INSPIRE_DIR", Path.home() / "physionet.org/files/inspire/1.4.2"))
LMH = 24
FU = 120 * 24
CR_LO, CR_HI = 0.41, 5.54                           # provider winsorisation limits (observed min / max)
flow = []


def step(label, n):
    flow.append({"step": label, "n": int(n)})
    print(f"{label}: {n:,}", flush=True)


def backcalc_cr(age, female, target=75.0):
    lo, hi = 0.1, 10.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if egfr(mid, age, female) > target else (lo, mid)
    return (lo + hi) / 2


def cr_stages(tc, vc, base):
    """KDIGO creatinine stage at each measurement (times in hours); identical logic to the MIMIC-IV builder."""
    st = np.zeros(len(vc))
    for j in range(len(vc)):
        prior = vc[:j]
        ref = base if base is not None else (prior.min() if j else vc[0])
        ref = min(ref, prior.min()) if (base is None and j) else ref
        w48 = vc[(tc >= tc[j] - 48) & (tc < tc[j])]
        rise = vc[j] - w48.min() if len(w48) else 0
        r = vc[j] / ref
        s = 1 if (r >= 1.5 or rise >= 0.3) else 0
        s = 2 if r >= 2 else s
        s = 3 if (r >= 3 or (vc[j] >= 4 and s >= 1)) else s
        st[j] = s
    return st


# ------------------------------------------------------------------ ICU stays after surgery ----------------------
op = pl.read_csv(D / "operations.csv.gz", infer_schema_length=50000)
stays = (op.filter(pl.col("icuin_time").is_not_null())
         .sort("subject_id", "icuin_time", "opdate")
         .group_by("subject_id", "icuin_time", maintain_order=True)
         .agg(pl.col("hadm_id").first(), pl.col("icuout_time").max(), pl.col("age").first(),
              pl.col("sex").first(), pl.col("weight").first(), pl.col("height").first(),
              pl.col("admission_time").first(), pl.col("discharge_time").first(),
              pl.col("inhosp_death_time").min(), pl.col("emop").max(), pl.col("department").first(),
              pl.col("asa").max()))
step("ICU stays after surgery (INSPIRE)", stays.height)
stays = stays.filter(pl.col("age") >= 18)
step("adults (>=18 years)", stays.height)
# operations up to the end of each ICU stay: kidney transplant / nephrostomy / bladder drainage
pcs = op.select("subject_id", "opdate", pl.col("icd10_pcs").cast(pl.String).fill_null(""))
bad = pcs.filter(pl.col("icd10_pcs").str.contains(r"^0TY[01]|^0T9[34B]"))
bad_j = stays.join(bad, on="subject_id").filter(pl.col("opdate") <= pl.col("icuout_time").fill_null(pl.col("icuin_time")))
bad_keys = bad_j.select("subject_id", "icuin_time").unique()
stays = stays.join(bad_keys, on=["subject_id", "icuin_time"], how="anti")
step("after excluding kidney transplantation, nephrostomy, bladder drainage (ICD-10-PCS)", stays.height)
stays = stays.filter(pl.col("weight").is_not_null() & (pl.col("weight") >= 30) & (pl.col("weight") <= 300))
step("after excluding missing or implausible weight", stays.height)
stays = stays.filter(pl.col("icuout_time").is_not_null() & (pl.col("icuout_time") > pl.col("icuin_time")))
step("after excluding missing ICU length of stay", stays.height)

subj = stays["subject_id"].unique().implode()
lab = (pl.read_csv(D / "labs.csv.gz").filter(pl.col("subject_id").is_in(subj)
       & pl.col("item_name").is_in(["creatinine", "bun", "potassium", "hco3", "lacate", "hb"]))
       .sort("subject_id", "chart_time"))
lab_d = {k[0]: g for k, g in lab.partition_by("subject_id", as_dict=True).items()}
wv = (pl.read_csv(D / "ward_vitals.csv.gz").filter(pl.col("subject_id").is_in(subj)
      & pl.col("item_name").is_in(["crrt", "nibp_mbp", "nibp_sbp", "nibp_dbp"])).sort("subject_id", "chart_time"))
wv_d = {k[0]: g for k, g in wv.partition_by("subject_id", as_dict=True).items()}
med = (pl.read_csv(D / "medications.csv.gz").filter(pl.col("subject_id").is_in(subj))
       .with_columns(pl.col("drug_name").str.to_lowercase().alias("dn"))
       .filter(pl.col("dn").str.contains("norepinephrine|^epinephrine|vasopressin|dopamine|phenylephrine|"
                                         "dobutamine|milrinone|furosemide|torsemide|bumetanide")))
med_d = {k[0]: g for k, g in med.partition_by("subject_id", as_dict=True).items()}

acd = dict(op.filter(pl.col("allcause_death_time").is_not_null()).group_by("subject_id")
           .agg(pl.col("allcause_death_time").min()).iter_rows())

# ------------------------------------------------------------------ per stay: AKI and t0 --------------------------
reasons, recs, seen = {}, [], set()


def drop(x):
    reasons[x] = reasons.get(x, 0) + 1


n_capped_cohort = 0
for r in stays.iter_rows(named=True):
    s_id = r["subject_id"]
    tin = r["icuin_time"]
    h = lambda m: (np.asarray(m, float) - tin) / 60.0                       # minutes -> hours from ICU admission
    los_h = (r["icuout_time"] - tin) / 60.0
    adm_h, dis_h = h(r["admission_time"]), h(r["discharge_time"])
    g = lab_d.get(s_id)
    if g is None:
        drop("no creatinine"); continue
    cr = g.filter(pl.col("item_name") == "creatinine")
    t_all, v_all = h(cr["chart_time"].to_numpy()), cr["value"].to_numpy().astype(float)
    pre = v_all[(t_all <= adm_h - 7 * 24) & (t_all >= adm_h - 365 * 24)]
    base_pa = float(pre.min()) if len(pre) else None
    keep = (t_all >= adm_h) & (t_all <= dis_h)
    tc, vc = t_all[keep], v_all[keep]
    if len(vc) == 0:
        drop("no creatinine"); continue
    cst = cr_stages(tc, vc, base_pa)
    c_icu = np.where((cst >= 1) & (tc >= 0) & (tc <= los_h))[0]
    if not len(c_icu):
        drop("no AKI in the ICU (creatinine criterion)"); continue
    if s_id in seen:
        drop("not the first ICU stay with AKI of the patient"); continue
    seen.add(s_id)
    t0 = int(np.ceil(tc[c_icu[0]]))
    L = t0 + LMH
    female = r["sex"] == "F"
    base_ref = base_pa if base_pa is not None else (vc[tc <= t0].min() if (tc <= t0).any() else vc[0])
    # chronic kidney failure proxies
    w = wv_d.get(s_id)
    k_t = h(w.filter((pl.col("item_name") == "crrt") & (pl.col("value") == 1))["chart_time"].to_numpy()) \
        if w is not None else np.array([])
    if (k_t < adm_h).any():
        drop("dialysis before the index admission (chronic dialysis proxy)"); continue
    if egfr(base_ref, r["age"], female) < 15:
        drop("baseline eGFR < 15 (CKD G5 proxy)"); continue
    # ---- death ----
    if r["inhosp_death_time"] is not None:
        death_h = float(h(r["inhosp_death_time"]))
    else:
        ac = acd.get(s_id)
        death_h = max(float(h(ac + 720)), float(dis_h)) if ac is not None else np.inf
    # ---- KRT ----
    in_idx = (k_t >= adm_h) & (k_t <= dis_h)
    krt_icu = np.c_[k_t[in_idx], k_t[in_idx]] if in_idx.any() else np.zeros((0, 2))
    krt_post = np.sort(k_t[(k_t > dis_h) & (k_t <= FU)])
    if death_h <= L:
        drop("death before landmark (t0 + 24 h)"); continue
    if (k_t[(k_t >= adm_h)] <= L).any():
        drop("KRT before landmark"); continue
    if dis_h <= L:
        drop("hospital discharge before landmark"); continue
    # ---- features up to the landmark ----
    cut_h = min(L, los_h)
    inL = tc <= cut_h
    f = dict(age=r["age"], female=float(female), weight=float(r["weight"]), baseline_cr=base_ref,
             baseline_egfr=egfr(base_ref, r["age"], female), baseline_pre=float(base_pa is not None),
             t0_h=t0, aki_cr_first=1.0, pre_icu_days=max(0.0, -float(adm_h)) / 24,
             left_icu_before_lm=float(los_h < L), cr_stage_max=cst[inL].max() if inL.any() else 0,
             uo_stage_max=np.nan)
    f["stage_max"] = f["cr_stage_max"]
    f["cr_last"] = vc[inL][-1]
    f["cr_ratio"] = f["cr_last"] / base_ref
    f["cr_peak_ratio"] = vc[inL].max() / base_ref
    wc = inL & (tc > t0 - 24)
    f["cr_slope"] = np.polyfit(tc[wc] / 24, vc[wc], 1)[0] if wc.sum() >= 2 and np.ptp(tc[wc]) > 0 else np.nan
    for item, key in (("bun", "bun"), ("potassium", "k"), ("hco3", "hco3"), ("lacate", "lac"), ("hb", "hb")):
        x = g.filter(pl.col("item_name") == item)
        tx = h(x["chart_time"].to_numpy())
        sel = (tx >= adm_h) & (tx <= cut_h)
        f[key] = float(x["value"].to_numpy()[sel][-1]) if sel.any() else np.nan
    for k in ("uo_mean", "uo_h_lt05", "uo_h_lt03", "uo_h_anuria", "uo_coverage", "vaso_h", "ino_h", "furo_mg",
              "balance_ml"):
        f[k] = np.nan
    lo_h, hi_h = max(t0 - 24, 0), cut_h
    mp = np.array([])
    if w is not None:
        wt = h(w["chart_time"].to_numpy())
        win = (wt > lo_h) & (wt <= hi_h)
        it, vv = w["item_name"].to_numpy(), w["value"].to_numpy().astype(float)
        mp = vv[win & (it == "nibp_mbp")]
        if not len(mp):
            sb, db = vv[win & (it == "nibp_sbp")], vv[win & (it == "nibp_dbp")]
            mp = (sb + 2 * db) / 3 if len(sb) and len(sb) == len(db) else np.array([])
        mp = mp[(mp > 20) & (mp < 200)]
    f["map_mean"] = float(mp.mean()) if len(mp) else np.nan
    f["map_min"] = float(np.quantile(mp, 0.05)) if len(mp) else np.nan
    m = med_d.get(s_id)
    va = ia = fn = 0.0
    if m is not None:
        mt = h(m["chart_time"].to_numpy())
        mw = (mt > lo_h) & (mt <= hi_h)
        dn, rt = m["dn"].to_numpy()[mw], m["route"].to_numpy()[mw]
        iv = rt == "iv"
        va = float(np.any(iv & np.isin(dn, ["norepinephrine", "epinephrine", "vasopressin", "dopamine",
                                            "phenylephrine"])))
        ia = float(np.any(iv & np.isin(dn, ["dobutamine", "milrinone"])))
        fn = float(np.sum(np.isin(dn, ["furosemide", "torsemide", "bumetanide"])))
    f.update(x_vaso_any=va, x_ino_any=ia, x_furo_n=fn)
    # ---- creatinine after the landmark (all settings) ----
    sel = (t_all > L) & (t_all <= FU)
    cr_t, cr_v = t_all[sel], v_all[sel]
    f["x_cr_capped"] = float(np.any((v_all[(t_all >= adm_h) & (t_all <= FU)] <= CR_LO)
                                    | (v_all[(t_all >= adm_h) & (t_all <= FU)] >= CR_HI)))
    first_hosp = float(vc[0])
    base_bc = base_pa if base_pa is not None else backcalc_cr(r["age"], female)
    recs.append(dict(sid=f"inspire-{s_id}-{tin}", year=None, age=r["age"], female=female, t0=t0, L=L,
                     los_h=los_h, dis_h=float(dis_h), death_h=death_h, krt_icu=krt_icu, krt_post=krt_post,
                     cr_t=cr_t, cr_v=cr_v, base={"ref": float(base_ref), "first": first_hosp,
                                                 "backcalc": float(base_bc)},
                     ethnicity="Asian", department=r["department"], emergency=r["emop"], asa=r["asa"], feat=f))

order = ["no creatinine", "no AKI in the ICU (creatinine criterion)", "not the first ICU stay with AKI of the patient",
         "dialysis before the index admission (chronic dialysis proxy)", "baseline eGFR < 15 (CKD G5 proxy)",
         "death before landmark (t0 + 24 h)", "KRT before landmark", "hospital discharge before landmark"]
for k in order:
    if k in reasons:
        step(f"excluded: {k}", reasons[k])
step("analysed (alive, no KRT and in hospital at t0 + 24 h)", len(recs))
(HERE / "data").mkdir(exist_ok=True)
with open(HERE / "data" / "records_inspire.pkl", "wb") as fh:
    pickle.dump(recs, fh)
json.dump(flow, open(HERE / "results" / "flow_inspire.json", "w"), indent=1)
