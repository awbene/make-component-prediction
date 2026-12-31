"""
Table 1 (baseline characteristics at the landmark and outcomes) for the three cohorts and distribution histograms.
Cohorts: MIMIC-IV primary (all-AKI, creatinine or urine t0), MIMIC-IV harmonised (creatinine t0), INSPIRE.
Tests (harmonised MIMIC-IV vs INSPIRE): continuous -> Mann-Whitney U (all variables skewed or with floor effects on
visual histogram inspection, see figures/histograms_table1.png); categorical -> Pearson chi-square without continuity
correction (large samples; Lydersen et al. 2009). Standardised mean differences (SMD, harmonised MIMIC-IV vs INSPIRE;
pooled SD; for binary variables based on proportions) are added because p-values mainly reflect sample size. Outputs: results/table1.csv, figures/histograms_table1.png.
Only aggregate statistics are written.
"""
import os
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from make_core import NAMED, krt, make  # noqa: E402

COH = {"MIMIC-IV primary": "records.pkl", "MIMIC-IV harmonised": "records_cr.pkl", "INSPIRE": "records_inspire.pkl"}
D = {}
for name, f in COH.items():
    recs = pickle.load(open(ROOT / "data" / f, "rb"))
    F = pd.DataFrame([p["feat"] for p in recs])
    F["icu_los_d"] = [p["los_h"] / 24 for p in recs]
    F["hosp_los_d"] = [p["dis_h"] / 24 for p in recs]
    F["death30"] = [p["death_h"] <= 720 for p in recs]
    F["death90"] = [p["death_h"] <= 2160 for p in recs]
    F["krt30"] = [krt(p, "30d", "any") == 1 for p in recs]
    F["cr_fu30"] = [bool(((p["cr_t"] > p["dis_h"]) & (p["cr_t"] <= p["dis_h"] + 720)).any()) for p in recs]
    F["alive_dis"] = [p["death_h"] > p["dis_h"] for p in recs]
    F["cr_fu30_alive"] = F.cr_fu30.where(F.alive_dis)
    F["sid"] = [p["sid"] for p in recs]
    F["department"] = [p.get("department", "") for p in recs]
    F["emergency"] = [p.get("emergency", np.nan) for p in recs]
    F["vaso_any"] = (F["x_vaso_any"] if "x_vaso_any" in F and F["x_vaso_any"].notna().any()
                     else (F["vaso_h"] > 0).astype(float).where(F["vaso_h"].notna()))
    F["cr_d60_120"] = [bool(((p["cr_t"] >= 1440) & (p["cr_t"] <= 2880)).any()) for p in recs]
    for n, c in NAMED.items():
        F[n[:2]] = [make(p, *c) for p in recs]
    D[name] = F

CONT = [("age", "Age, years"), ("weight", "Weight, kg"), ("baseline_cr", "Baseline creatinine, mg/dl"),
        ("baseline_egfr", "Baseline eGFR, ml/min/1.73 m²"), ("pre_icu_days", "Hospital days before ICU admission"),
        ("t0_h", "AKI onset (t0), hours after ICU admission"), ("cr_last", "Creatinine at landmark, mg/dl"),
        ("cr_ratio", "Creatinine at landmark / baseline"), ("bun", "Blood urea nitrogen, mg/dl"),
        ("k", "Potassium, mmol/l"), ("hco3", "Bicarbonate, mmol/l"), ("lac", "Lactate, mmol/l"),
        ("hb", "Haemoglobin, g/dl"), ("map_mean", "Mean arterial pressure, mmHg"),
        ("icu_los_d", "ICU length of stay, days"), ("hosp_los_d", "Hospital length of stay, days")]
BIN = [("female", "Female sex"), ("baseline_pre", "Baseline creatinine from before admission"),
       ("left_icu_before_lm", "Discharged from ICU before landmark")]
OUT = [("death30", "Death within 30 days"), ("death90", "Death within 90 days"), ("krt30", "New KRT within 30 days"),
       ("cr_fu30", "Creatinine measured ≤30 days after discharge"),
       ("cr_fu30_alive", "   among patients discharged alive"), ("cr_d60_120", "Creatinine measured on day 60–120")]
NAMES = {"D1": "D1 MAKE30 (SMART: death, any new KRT, last creatinine ≥2× baseline)",
         "D2": "D2 as D1, creatinine ≥1.5×", "D3": "D3 as D1, eGFR decline ≥25%",
         "D4": "D4 MAKE at discharge (KRT dependence, end-of-window creatinine ≥1.5×)",
         "D5": "D5 MAKE90 (missing creatinine = no event)", "D6": "D6 MAKE90 complete case",
         "D7": "D7 as D1, back-calculated baseline"}

# ICU type (MIMIC-IV first care unit) and surgical department (INSPIRE)
icu = pd.read_csv(Path(os.environ.get("MIMIC4_DIR", Path.home() / "Downloads" / "mimic-iv-3.1")) / "icu/icustays.csv.gz", usecols=["stay_id", "first_careunit"])
unit = dict(zip("mimic4-" + icu.stay_id.astype(str), icu.first_careunit))
for name in ("MIMIC-IV primary", "MIMIC-IV harmonised"):
    cu = D[name].sid.map(unit).fillna("").astype(str)
    D[name]["unit"] = np.select([cu.str.contains("Cardiac Vascular"),
                                 (cu.str.contains("Surgical") | cu.str.contains("Trauma")) & ~cu.str.contains("Medical/Surgical")],
                                ["Cardiovascular ICU", "Other surgical or trauma ICU"], "Medical or mixed ICU")
dep = D["INSPIRE"].department.astype(str)
D["INSPIRE"]["unit"] = np.select([dep == "CTS", dep == "GS"], ["Cardiothoracic surgery", "General surgery"], "Other surgical department")
UNITS = ["Cardiovascular ICU", "Other surgical or trauma ICU", "Medical or mixed ICU",
         "Cardiothoracic surgery", "General surgery", "Other surgical department"]

A, B = D["MIMIC-IV harmonised"], D["INSPIRE"]


def smd(a, b, binary=False):
    a, b = pd.Series(a, dtype=float).dropna(), pd.Series(b, dtype=float).dropna()
    if binary:
        pa, pb = a.mean(), b.mean()
        sd = np.sqrt((pa * (1 - pa) + pb * (1 - pb)) / 2)
        return f"{(pa - pb) / sd:.2f}" if sd > 0 else ""
    sd = np.sqrt((a.var() + b.var()) / 2)
    return f"{(a.mean() - b.mean()) / sd:.2f}"


def pfmt(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def med(s):
    s = pd.Series(s, dtype=float).dropna()
    return f"{s.median():.1f} ({s.quantile(.25):.1f}–{s.quantile(.75):.1f})"


def npct(s):
    s = pd.Series(s).dropna().astype(float)
    return f"{int(s.sum()):,} ({100 * s.mean():.1f})"


def chi(a, b):
    a, b = pd.Series(a).dropna().astype(float), pd.Series(b).dropna().astype(float)
    t = np.array([[a.sum(), len(a) - a.sum()], [b.sum(), len(b) - b.sum()]])
    return stats.chi2_contingency(t, correction=False)[1]


rows = [dict(Characteristic="Patients, n", **{k: f"{len(v):,}" for k, v in D.items()}, p="")]
rows.append(dict(Characteristic="**Characteristics at the landmark (t0 + 24 h)**", **{k: "" for k in D}, p=""))
for c, lab in CONT[:2]:
    rows.append(dict(Characteristic=f"{lab}, median (IQR)", **{k: med(v[c]) for k, v in D.items()},
                     p=pfmt(stats.mannwhitneyu(A[c].dropna(), B[c].dropna()).pvalue), SMD=smd(A[c], B[c])))
for c, lab in BIN[:1]:
    rows.append(dict(Characteristic=f"{lab}, n (%)", **{k: npct(v[c]) for k, v in D.items()}, p=pfmt(chi(A[c], B[c])), SMD=smd(A[c], B[c], True)))
for c, lab in CONT[2:4]:
    rows.append(dict(Characteristic=f"{lab}, median (IQR)", **{k: med(v[c]) for k, v in D.items()},
                     p=pfmt(stats.mannwhitneyu(A[c].dropna(), B[c].dropna()).pvalue), SMD=smd(A[c], B[c])))
for c, lab in BIN[1:]:
    rows.append(dict(Characteristic=f"{lab}, n (%)", **{k: npct(v[c]) for k, v in D.items()}, p=pfmt(chi(A[c], B[c])), SMD=smd(A[c], B[c], True)))
# KDIGO creatinine stage at the landmark (r x c chi-square without correction)
tab = []
for s_ in (1, 2, 3):
    tab.append([int((A.cr_stage_max == s_).sum()), int((B.cr_stage_max == s_).sum())])
p_stage = stats.chi2_contingency(np.array(tab), correction=False)[1]
rows.append(dict(Characteristic="Maximum KDIGO creatinine stage by landmark, n (%)", **{k: "" for k in D}, p=pfmt(p_stage)))
for s_ in (0, 1, 2, 3):
    if all((v.cr_stage_max == s_).sum() == 0 for v in D.values()):
        continue
    rows.append(dict(Characteristic=f"   Stage {s_}" + (" (no creatinine criterion; AKI by urine output)" if s_ == 0 else ""),
                     **{k: npct(v.cr_stage_max == s_) for k, v in D.items()}, p=""))
for c, lab in CONT[4:14]:
    rows.append(dict(Characteristic=f"{lab}, median (IQR)", **{k: med(v[c]) for k, v in D.items()},
                     p=pfmt(stats.mannwhitneyu(A[c].dropna(), B[c].dropna()).pvalue), SMD=smd(A[c], B[c])))
rows.append(dict(Characteristic="ICU type (MIMIC-IV) or surgical department (INSPIRE), n (%)", **{k: "" for k in D}, p=""))
for u in UNITS:
    rows.append(dict(Characteristic=f"   {u}", **{k: (npct(v.unit == u) if (v.unit == u).any() else "–") for k, v in D.items()}, p=""))
rows.append(dict(Characteristic="Vasopressor before landmark, n (%)", **{k: npct(v.vaso_any) for k, v in D.items()},
                 p=pfmt(chi(A.vaso_any, B.vaso_any)), SMD=smd(A.vaso_any, B.vaso_any, True)))
rows.append(dict(Characteristic="Emergency surgery, n (%)", **{k: (npct(v.emergency) if v.emergency.notna().any() else "n/a")
                                                               for k, v in D.items()}, p=""))
rows.append(dict(Characteristic="**Course and outcomes**", **{k: "" for k in D}, p=""))
for c, lab in CONT[14:]:
    rows.append(dict(Characteristic=f"{lab}, median (IQR)", **{k: med(v[c]) for k, v in D.items()},
                     p=pfmt(stats.mannwhitneyu(A[c].dropna(), B[c].dropna()).pvalue), SMD=smd(A[c], B[c])))
for c, lab in OUT:
    rows.append(dict(Characteristic=f"{lab}, n (%)", **{k: npct(v[c]) for k, v in D.items()}, p=pfmt(chi(A[c], B[c])), SMD=smd(A[c], B[c], True)))
rows.append(dict(Characteristic="**MAKE, named definitions, n (%)**", **{k: "" for k in D}, p=""))
for k_, lab in NAMES.items():
    rows.append(dict(Characteristic=lab, **{k: npct(v[k_]) for k, v in D.items()}, p=pfmt(chi(A[k_], B[k_])), SMD=smd(A[k_], B[k_], True)))
t1 = pd.DataFrame(rows).fillna("")
t1.to_csv(ROOT / "results" / "table1.csv", index=False)
print(t1.to_string())
# missingness
for k, v in D.items():
    m = (v[[c for c, _ in CONT]].isna().mean() * 100).round(1)
    print(k, "missing %:", m[m > 0].to_dict())

# ---- histograms (distribution assessment) ----
plt.rcParams.update({"font.size": 12})
pal = sns.color_palette("colorblind")
clip = {"cr_last": 10, "baseline_cr": 6, "cr_ratio": 6, "bun": 200, "lac": 15, "pre_icu_days": 30, "t0_h": 200,
        "icu_los_d": 40, "hosp_los_d": 80}
fig, axes = plt.subplots(4, 4, figsize=(20, 16))
for ax, (c, lab) in zip(axes.flat, CONT):
    for i, (k, v) in enumerate(D.items()):
        x = v[c].dropna().astype(float)
        x = x.clip(upper=clip.get(c, np.inf))
        ax.hist(x, bins=40, density=True, histtype="step", lw=1.6, color=pal[i], label=f"{k} (n={len(x):,})")
    ax.set_title(lab, fontsize=12)
    ax.set_ylabel("Density")
    sns.despine(ax=ax)
axes.flat[0].legend(frameon=False, fontsize=10)
plt.tight_layout()
plt.savefig(ROOT / "figures" / "histograms_table1.png", dpi=300, bbox_inches="tight")
print("done")
