"""
Step 14 (revision, PROTOCOL.md section 15): cohort membership model, MIMIC-IV vs INSPIRE, with MIMIC-IV values coded to
the INSPIRE representative values (data/records_cr_binned_test.pkl from 11_binning.py, harmonised test years), so that
the coding itself does not identify the cohort. Also: membership without laboratory predictors, and the univariate
AUROC of each predictor (|AUROC - 0.5| + 0.5) to show which predictors separate the cohorts.
Output: results/membership.json (overwrites the uncoded version from 13_component_checks.py, kept as 'uncoded').
"""
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict

HERE = Path(__file__).resolve().parent
FEATS21 = ["age", "female", "weight", "baseline_cr", "baseline_egfr", "baseline_pre", "t0_h", "pre_icu_days",
           "left_icu_before_lm", "cr_stage_max", "cr_last", "cr_ratio", "cr_peak_ratio", "cr_slope", "bun", "k",
           "hco3", "lac", "hb", "map_mean", "map_min"]
NONLAB = ["age", "female", "weight", "baseline_pre", "t0_h", "pre_icu_days", "left_icu_before_lm", "map_mean", "map_min"]


def member_auc(XC, XI, feats):
    X = pd.concat([XC[feats], XI[feats]]).astype(float).reset_index(drop=True)
    y = np.r_[np.zeros(len(XC)), np.ones(len(XI))]
    p = cross_val_predict(HistGradientBoostingClassifier(max_iter=200, random_state=0), X, y, cv=5,
                          method="predict_proba")[:, 1]
    return roc_auc_score(y, p)


old = json.load(open(HERE / "results" / "membership.json"))
XC = pd.DataFrame([p["feat"] for p in pickle.load(open(HERE / "data" / "records_cr_binned_test.pkl", "rb"))])
XI = pd.DataFrame([p["feat"] for p in pickle.load(open(HERE / "data" / "records_inspire.pkl", "rb"))])
out = dict(uncoded=old, n_mimic_coded_test=len(XC), n_inspire=len(XI),
           auroc_coded_all21=member_auc(XC, XI, FEATS21), auroc_coded_nonlab=member_auc(XC, XI, NONLAB))
uni = {}
for f in FEATS21:
    a, b = XC[f].astype(float), XI[f].astype(float)
    ok_a, ok_b = a.dropna(), b.dropna()
    au = roc_auc_score(np.r_[np.zeros(len(ok_a)), np.ones(len(ok_b))], np.r_[ok_a, ok_b])
    uni[f] = round(max(au, 1 - au), 3)
out["univariate"] = dict(sorted(uni.items(), key=lambda kv: -kv[1]))
json.dump(out, open(HERE / "results" / "membership.json", "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "uncoded"}, indent=1))
