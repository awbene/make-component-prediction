"""
Step 12 (revision; PROTOCOL.md section 15): (a) cross-definition transfer after updating the source model for the
target definition (intercept; intercept + slope), AUROC and calibration parts reported separately; (b) simpler
comparators for all 216 definitions: the D1 model recalibrated (intercept + slope) per definition, and one pooled model
with the six design choices as inputs.
Primary MIMIC-IV cohort; development 2008-2016, test 2017-2022; updates estimated on 5-fold cross-fitted development
predictions (no test data used for updating). Outputs: results/transfer_update.csv, results/simple_comparators.csv
"""
import importlib
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ext = importlib.import_module("07_external")
from make_core import COMBOS, KEYS, LEVELS, NAMED, logistic_fit  # noqa: E402

T0 = time.time()
EPS = 1e-6
recs = pickle.load(open(HERE / "data" / "records.pkl", "rb"))
L = pickle.load(open(HERE / "data" / "ext_labels.pkl", "rb"))["mimic_all"]
Y = L["Y"]
year = np.array([p["year"] for p in recs])
dev, test = year <= 2016, year >= 2017
F = pd.DataFrame([p["feat"] for p in recs]).astype(float)
FEATS = [c for c in F.columns if not c.startswith("x_")]
DES = ext.design(F, FEATS)
NAMED_IDX = {n[:2]: COMBOS.index(c) for n, c in NAMED.items()}
rng = np.random.default_rng(2027)


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def expit(x):
    return 1 / (1 + np.exp(-x))


def fit_logit(y, lp, slope):
    """MLE of a (+ b) in logit P = a + b*lp (Newton); returns (a, b)."""
    if slope:
        b = logistic_fit(y, np.c_[np.ones_like(lp), lp], init=[0.0, 1.0])
    else:
        b = logistic_fit(y, np.ones((len(lp), 1)), off=lp)
    return (b[0], 1.0) if not slope else (b[0], b[1])


def fit_predict(learner, ci):
    """Dedicated model for definition ci: cross-fitted development predictions and test predictions."""
    y = Y[:, ci]
    ok = ~np.isnan(y)
    X = DES[learner]
    cv = np.full(len(y), np.nan)
    idx = np.where(dev & ok)[0]
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(idx, y[idx]):
        m = ext.clf(learner).fit(X.iloc[idx[tr]], y[idx[tr]].astype(int))
        cv[idx[te]] = m.predict_proba(X.iloc[idx[te]])[:, 1]
    m = ext.clf(learner).fit(X.iloc[idx], y[idx].astype(int))
    pt = m.predict_proba(X[test])[:, 1]
    return cv, pt


def metrics(y, p):
    ok = ~np.isnan(y)
    yy, pp = y[ok].astype(int), np.clip(p[ok], EPS, 1 - EPS)
    lp = logit(pp)
    a, _ = fit_logit(yy, lp, False)
    _, b = fit_logit(yy, lp, True)
    return dict(auroc=ext_auroc(yy, pp), cal_intercept=a, cal_slope=b, brier=np.mean((pp - yy) ** 2))


def ext_auroc(y, p):
    from scipy.stats import rankdata
    r = rankdata(p)
    n1 = y.sum()
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


def boot_d(y, pa, pb, B=1000):
    ok = np.where(~np.isnan(y))[0]
    out = []
    for s in rng.integers(0, 2**31, B):
        i = np.random.default_rng(s).choice(ok, len(ok))
        yy = y[i].astype(int)
        out.append(ext_auroc(yy, pa[i]) - ext_auroc(yy, pb[i]))
    return np.quantile(out, [.025, .975])


if __name__ == "__main__":
    # ---------------- (a) transfer among D1-D7 with updating ----------------
    preds = {}
    for learner in ("LR", "GBM"):
        for d, ci in NAMED_IDX.items():
            preds[(learner, d)] = fit_predict(learner, ci)
        print(f"{learner} named models fitted ({time.time() - T0:.0f} s)", flush=True)
    rows = []
    Yt = Y[test]
    for learner in ("LR", "GBM"):
        for src, cs in NAMED_IDX.items():
            cv, pt = preds[(learner, src)]
            for tgt, ct in NAMED_IDX.items():
                y_dev, y_t = Y[dev, ct], Yt[:, ct]
                okd = ~np.isnan(y_dev) & ~np.isnan(cv[dev])
                own_t = preds[(learner, tgt)][1]
                lo, hi = boot_d(y_t, pt, own_t) if src != tgt else (0.0, 0.0)
                base = dict(learner=learner, source=src, target=tgt)
                for upd in ("none", "intercept", "intercept+slope"):
                    if upd == "none":
                        p = pt
                    else:
                        a, b = fit_logit(y_dev[okd], logit(cv[dev][okd]), upd == "intercept+slope")
                        p = expit(a + b * logit(pt))
                    m = metrics(y_t, p)
                    own = metrics(y_t, own_t)
                    rows.append(dict(**base, update=upd, d_auroc=m["auroc"] - own["auroc"], d_lo=lo, d_hi=hi, **m))
    tr = pd.DataFrame(rows)
    tr.to_csv(HERE / "results" / "transfer_update.csv", index=False)
    off = tr[tr.source != tr.target].copy()
    off["auc_ok"] = off.d_auroc >= -0.02
    off["auc_ok_ci"] = off.d_lo >= -0.02
    off["cal_ok"] = off.cal_intercept.abs() <= 0.2
    off["both"] = off.auc_ok & off.cal_ok
    pd.set_option("display.width", 250)
    for excl in (False, True):
        s = off[(off.source != "D6") & (off.target != "D6")] if excl else off
        print(f"\ntransfer among named definitions{' (without D6)' if excl else ''}: n pairs per learner/update = {len(s) // 6}")
        print(s.groupby(["learner", "update"])[["auc_ok", "auc_ok_ci", "cal_ok", "both"]].sum().to_string())
        print(s.groupby(["learner", "update"]).d_auroc.agg(["median", "min"]).round(3).to_string())

    # ---------------- (b1) D1 model recalibrated per definition, all 216 ----------------
    ded = pickle.load(open(HERE / "data" / "comp_preds.pkl", "rb"))
    comp_rows = []
    for learner in ("LR", "GBM"):
        cv, pt = preds[(learner, "D1")]
        for ci in range(len(COMBOS)):
            y_dev, y_t = Y[dev, ci], Yt[:, ci]
            okd = ~np.isnan(y_dev)
            a, b = fit_logit(y_dev[okd], logit(cv[dev][okd]), True)
            p = expit(a + b * logit(pt))
            m = metrics(y_t, p)
            md = metrics(y_t, ded[(learner, "dedicated")][ci])
            ma = metrics(y_t, ded[(learner, "assembled")][ci])
            comp_rows.append(dict(learner=learner, combo=ci, **dict(zip(KEYS, COMBOS[ci])), comparator="D1 recalibrated",
                                  d_auroc=m["auroc"] - md["auroc"], **m))
            comp_rows.append(dict(learner=learner, combo=ci, **dict(zip(KEYS, COMBOS[ci])), comparator="component",
                                  d_auroc=ma["auroc"] - md["auroc"], **ma))
            comp_rows.append(dict(learner=learner, combo=ci, **dict(zip(KEYS, COMBOS[ci])), comparator="dedicated",
                                  d_auroc=0.0, **md))
        print(f"{learner} D1-recalibrated comparator done ({time.time() - T0:.0f} s)", flush=True)

    # ---------------- (b2) pooled model: definition design choices as inputs ----------------
    design_cols = []
    lev = []
    for k_, levels in LEVELS.items():
        for lv in levels[1:]:
            design_cols.append(f"{k_}={lv}")
            lev.append((KEYS.index(k_), lv))
    D_all = np.array([[1.0 if COMBOS[ci][i] == lv else 0.0 for i, lv in lev] for ci in range(len(COMBOS))])
    PER = 12                                                        # definitions sampled per development patient
    dev_idx = np.where(dev)[0]
    rows_X, rows_y = [], []
    for learner in ("LR", "GBM"):
        Xb = DES[learner].to_numpy()
        sel_i, sel_c = [], []
        r2 = np.random.default_rng(1)
        for i in dev_idx:
            cs_ = r2.choice(len(COMBOS), PER, replace=False)
            for c_ in cs_:
                if not np.isnan(Y[i, c_]):
                    sel_i.append(i); sel_c.append(c_)
        sel_i, sel_c = np.array(sel_i), np.array(sel_c)
        Xs = np.c_[Xb[sel_i], D_all[sel_c]]
        ys = Y[sel_i, sel_c].astype(int)
        m = ext.clf(learner).fit(pd.DataFrame(Xs), ys)
        Xt = Xb[test]
        for ci in range(len(COMBOS)):
            p = m.predict_proba(pd.DataFrame(np.c_[Xt, np.repeat(D_all[[ci]], len(Xt), 0)]))[:, 1]
            md = metrics(Yt[:, ci], ded[(learner, "dedicated")][ci])
            mp = metrics(Yt[:, ci], p)
            comp_rows.append(dict(learner=learner, combo=ci, **dict(zip(KEYS, COMBOS[ci])), comparator="pooled",
                                  d_auroc=mp["auroc"] - md["auroc"], **mp))
        print(f"{learner} pooled model done ({len(ys):,} rows; {time.time() - T0:.0f} s)", flush=True)
    sc = pd.DataFrame(comp_rows)
    sc.to_csv(HERE / "results" / "simple_comparators.csv", index=False)
    sc["pass"] = (sc.d_auroc >= -0.02) & (sc.cal_intercept.abs() <= 0.2)
    sc["int_ok"] = sc.cal_intercept.abs() <= 0.2
    print("\nall 216 definitions, test years (difference to the dedicated model)")
    print(sc.groupby(["learner", "comparator"]).agg(d_median=("d_auroc", "median"), d_min=("d_auroc", "min"),
                                                     d_max=("d_auroc", "max"), int_ok=("int_ok", "mean"),
                                                     slope_med=("cal_slope", "median"), npass=("pass", "sum"),
                                                     brier=("brier", "median")).round(3).to_string())
